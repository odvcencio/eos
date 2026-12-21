#!/usr/bin/env python3
"""Independent 52-layer PyTorch IEEE FP32 reference logit KL, greedy match & PPL auditor
for Muse Glimmer 1.5 30B NVFP4 against Eos CUDA (SM120Engine) and Metal 4 (MetalEngine) dumps.

Zero dependency on Eos Go code: reads config.json, model.safetensors.index.json,
tokenizer.json, and safetensors shards directly.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


MAGIC = b"EOSLGT01"


# ---------------------------------------------------------------------------
# EOSLGT01 binary format read/write
# ---------------------------------------------------------------------------

def write_eoslgt(
    path: Path,
    positions: List[int],
    logits: np.ndarray,
    kv_bits: int = 32,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pos_arr = np.asarray(positions, dtype=np.int32)
    lgt_arr = np.asarray(logits, dtype=np.float32)
    assert lgt_arr.ndim == 2 and lgt_arr.shape[0] == len(pos_arr)
    n_pos, vocab = lgt_arr.shape
    argmax = np.argmax(lgt_arr, axis=-1).astype(np.int32)
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<4I", n_pos, vocab, kv_bits, 0))
        f.write(pos_arr.tobytes())
        f.write(np.ascontiguousarray(lgt_arr).tobytes())
        f.write(argmax.tobytes())


def read_eoslgt(path: Path) -> Dict:
    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}")
        n_pos, vocab, kv_bits, _reserved = struct.unpack("<4I", f.read(16))
        pos = np.frombuffer(f.read(n_pos * 4), dtype=np.int32).copy()
        logits = np.frombuffer(f.read(n_pos * vocab * 4), dtype=np.float32).reshape(n_pos, vocab).copy()
        argmax = np.frombuffer(f.read(n_pos * 4), dtype=np.int32).copy()
    return {
        "n_pos": n_pos,
        "vocab": vocab,
        "kv_bits": kv_bits,
        "positions": pos,
        "logits": logits,
        "argmax": argmax,
    }


# ---------------------------------------------------------------------------
# Prompt suite construction
# ---------------------------------------------------------------------------

def build_prompt_suite(model_dir: Path, long_len: int = 2150) -> List[Dict]:
    from tokenizers import Tokenizer

    cfg = json.loads((model_dir / "config.json").read_text())
    bos = int(cfg["text_config"]["bos_token_id"])
    tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))

    def enc(text: str) -> List[int]:
        ids = tok.encode(text, add_special_tokens=False).ids
        if not ids or ids[0] != bos:
            ids = [bos] + ids
        return [int(x) for x in ids]

    short_specs = [
        (
            "factual",
            "The capital of France is Paris, and the capital of Japan is Tokyo. "
            "Water boils at 100 degrees Celsius at standard atmospheric pressure. "
            "The speed of light in vacuum is approximately 299,792,458 meters per second.",
        ),
        (
            "go_code",
            "package main\n\nimport \"fmt\"\n\nfunc fibonacci(n int) int {\n"
            "\tif n <= 1 {\n\t\treturn n\n\t}\n"
            "\ta, b := 0, 1\n\tfor i := 2; i <= n; i++ {\n\t\ta, b = b, a+b\n\t}\n"
            "\treturn b\n}\n\nfunc main() { fmt.Println(fibonacci(10)) }\n",
        ),
        (
            "math",
            "Let f(x) = x^3 - 3x^2 + 2x. Its derivative is f'(x) = 3x^2 - 6x + 2. "
            "Solving f'(x) = 0 gives x = 1 +/- sqrt(3)/3. "
            "The integral of f(x) from 0 to 2 equals [x^4/4 - x^3 + x^2] = 0.",
        ),
        (
            "json",
            "{\"service\": \"eos-glimmer\", \"version\": 1.5, \"layers\": 52, "
            "\"attention\": {\"heads\": 32, \"kv_heads\": 2, \"head_dim\": 128, "
            "\"sliding_window\": 2048}, \"quant\": \"nvfp4\", \"ok\": true}",
        ),
        (
            "spanish",
            "La inteligencia artificial moderna transforma la ciencia, la medicina y la ingenieria. "
            "Los modelos de lenguaje aprenden patrones estadisticos complejos a partir de grandes "
            "colecciones de texto en multiples idiomas y dominios tecnicos.",
        ),
    ]

    prompts = []
    for name, text in short_specs:
        ids = enc(text)
        # Keep short prompts compact (32..48 tokens) and audit every non-BOS position.
        if len(ids) > 48:
            ids = ids[:48]
        eval_pos = list(range(1, len(ids)))
        prompts.append({
            "name": name,
            "tokens": ids,
            "eval_positions": eval_pos,
        })

    # Long sliding-window crossing prompt (> sliding_window=2048).
    long_base = (
        "Section {i}: In distributed inference systems, KV cache management determines "
        "maximum context length and throughput. Sliding window attention bounds local memory "
        "while global NoPE layers retain long-range dependencies across the entire prompt. "
        "Recall marker alpha-{i} equals {val}. "
    )
    chunks = []
    for i in range(1, 90):
        chunks.append(long_base.format(i=i, val=(i * 37) % 997))
    long_ids = enc("".join(chunks))
    if len(long_ids) < long_len:
        # Repeat tail deterministically if tokenizer compressed more than expected
        extra = enc(" End of record. Verify checksum and continue summarizing the architecture.")
        while len(long_ids) < long_len:
            long_ids.extend(extra[1:])
    long_ids = long_ids[:long_len]
    # Audit the last 16 positions [long_len-16 .. long_len-1], strictly past sliding_window=2048.
    prompts.append({
        "name": f"long_swa_{long_len}",
        "tokens": long_ids,
        "eval_positions": list(range(long_len - 16, long_len)),
    })

    return prompts


# ---------------------------------------------------------------------------
# Exact NVFP4 (E2M1 * UE4M3 * scale2) dequantization in IEEE FP32
# ---------------------------------------------------------------------------

def make_e2m1_lut(device: torch.device) -> torch.Tensor:
    return torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=device,
    )


def make_ue4m3_lut(device: torch.device) -> torch.Tensor:
    """Exact FP8 E4M3FN decode LUT for all 256 byte patterns.
    Subnormals (e == 0): m * 2^-9.
    NaN (0x7f, 0xff): 0.0.
    Normals (1 <= e <= 15): (1 + m / 8) * 2^(e - 7).
    """
    vals = []
    for u in range(256):
        sign = -1.0 if (u & 0x80) else 1.0
        mag = u & 0x7F
        e = (mag >> 3) & 0xF
        m = mag & 0x7
        if mag == 0x7F:
            v = 0.0
        elif e == 0:
            v = sign * (m * (2.0 ** -9))
        else:
            v = sign * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        vals.append(v)
    return torch.tensor(vals, dtype=torch.float32, device=device)


class SafetensorsReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self._handles: Dict[str, any] = {}

    def _handle(self, shard_name: str):
        if shard_name not in self._handles:
            self._handles[shard_name] = safe_open(
                str(self.model_dir / shard_name), framework="pt", device="cpu"
            )
        return self._handles[shard_name]

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._handle(self.weight_map[key]).get_tensor(key)

    def get_slice(self, key: str):
        return self._handle(self.weight_map[key]).get_slice(key)

    def close(self):
        self._handles.clear()


def dequant_nvfp4_matrix(
    w_u8: torch.Tensor,
    scale_f8: torch.Tensor,
    scale2: torch.Tensor,
    e2m1_lut: torch.Tensor,
    ue4m3_lut: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Dequantize [out, in/2] packed E2M1 + [out, in/16] E4M3FN + scalar scale2 -> FP32 [out, in]."""
    w = w_u8.to(device=device, non_blocking=False)
    # Reinterpret F8_E4M3 bytes as uint8 without float conversion.
    s_u8 = scale_f8.view(torch.uint8).to(device=device, non_blocking=False)
    s2 = float(scale2.reshape(()).item())

    out_dim, half_in = w.shape
    in_dim = half_in * 2
    n_groups = in_dim // 16

    lo = (w & 0x0F).to(torch.long)
    hi = ((w >> 4) & 0x0F).to(torch.long)
    # Interleave: even = lo nibble, odd = hi nibble.
    idx = torch.stack((lo, hi), dim=-1).view(out_dim, n_groups, 16)
    vals = e2m1_lut[idx]
    scales = ue4m3_lut[s_u8.to(torch.long)].view(out_dim, n_groups, 1)
    return (vals * scales * s2).view(out_dim, in_dim)


def rms_norm(x: torch.Tensor, eps: float, weight: torch.Tensor | None = None) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight
    return y


def apply_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate-half RoPE: x shape [T, H, D], cos/sin shape [T, 1, D/2]."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x2 * cos + x1 * sin
    return torch.cat((y1, y2), dim=-1)


def gqa_attention_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sliding_window: int,
    q_chunk: int = 256,
    attn_scale: float | None = None,
) -> torch.Tensor:
    """Exact causal (+ optional sliding window) GQA attention in IEEE FP32.
    q: [T, nQ, D], k/v: [T, nKV, D]. Returns [T, nQ*D].
    """
    T, nQ, D = q.shape
    nKV = k.shape[1]
    groups = nQ // nKV
    if attn_scale is None:
        attn_scale = 1.0 / math.sqrt(D)

    out = torch.empty((T, nQ, D), dtype=torch.float32, device=q.device)
    # Process per KV head and query chunk so peak VRAM stays tiny even for T=2150.
    for h_kv in range(nKV):
        k_h = k[:, h_kv, :]  # [T, D]
        v_h = v[:, h_kv, :]  # [T, D]
        q_slice = q[:, h_kv * groups : (h_kv + 1) * groups, :]  # [T, groups, D]
        for start in range(0, T, q_chunk):
            end = min(T, start + q_chunk)
            q_c = q_slice[start:end].permute(1, 0, 2)  # [groups, Qc, D]
            # Restrict K/V columns to the earliest possible key for this chunk.
            kv_lo = 0 if sliding_window <= 0 else max(0, start - sliding_window + 1)
            kv_hi = end
            k_c = k_h[kv_lo:kv_hi]  # [Kc, D]
            v_c = v_h[kv_lo:kv_hi]  # [Kc, D]
            scores = torch.matmul(q_c, k_c.transpose(0, 1)) * attn_scale  # [groups, Qc, Kc]

            q_pos = torch.arange(start, end, device=q.device).unsqueeze(1)
            k_pos = torch.arange(kv_lo, kv_hi, device=q.device).unsqueeze(0)
            mask = k_pos > q_pos
            if sliding_window > 0:
                mask = mask | (q_pos - k_pos >= sliding_window)
            scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            ctx = torch.matmul(probs, v_c)  # [groups, Qc, D]
            out[start:end, h_kv * groups : (h_kv + 1) * groups, :] = ctx.permute(1, 0, 2)
    return out.reshape(T, nQ * D)


# ---------------------------------------------------------------------------
# Full 52-layer FP32 reference forward pass (streams 1 layer at a time to GPU)
# ---------------------------------------------------------------------------

def run_reference(
    model_dir: Path,
    prompts: List[Dict],
    ref_dir: Path,
    device_str: str = "cuda",
    swa_mode: str = "inclusive",
    qk_mode: str = "q_mul_scale",
    norm_plus_one: bool = True,
    final_norm_plus_one: bool = False,
    embed_norm: bool = True,
    kv_fp16: bool = False,
) -> None:
    # Enforce strict IEEE FP32 (no TF32).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_default_dtype(torch.float32)

    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")
    print(f"[ref] device={device} tf32_matmul={torch.backends.cuda.matmul.allow_tf32} tf32_cudnn={torch.backends.cudnn.allow_tf32}")

    cfg = json.loads((model_dir / "config.json").read_text())
    tc = cfg["text_config"]
    n_layers = int(tc["num_hidden_layers"])
    hidden = int(tc["hidden_size"])
    n_q = int(tc["num_attention_heads"])
    n_kv = int(tc["num_key_value_heads"])
    head_dim = int(tc["head_dim"])
    vocab = int(tc["vocab_size"])
    rms_eps = float(tc["rms_norm_eps"])
    post_eps = float(tc["post_norm_eps"])
    qk_scale = float(tc["qk_scale_factor"])
    out_mult = float(tc["output_multiplier"])
    softcap = float(tc["final_logit_softcapping"])
    sliding_window = int(tc["sliding_window"])
    layer_types: List[str] = list(tc["layer_types"])
    layer_rope_theta: List[float] = [float(x) for x in tc["layer_rope_theta"]]

    e2m1_lut = make_e2m1_lut(device)
    ue4m3_lut = make_ue4m3_lut(device)

    reader = SafetensorsReader(model_dir)
    t_start = time.time()

    # Verify scale bytes have zero negative sign bits (UE4M3 assumption check) on layer 0.
    s0 = reader.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight_scale").view(torch.uint8)
    neg_count = int((s0 & 0x80).ne(0).sum().item())
    nan_count = int(((s0 & 0x7F) == 0x7F).sum().item())
    print(f"[ref] layer0 q_proj scale check: shape={list(s0.shape)} neg_bytes={neg_count} nan_bytes={nan_count} min={int(s0.min())} max={int(s0.max())}")

    # Step 1: Embedding lookup (dequantize only unique token IDs) + weightless embed RMSNorm.
    uniq_ids = sorted({int(t) for p in prompts for t in p["tokens"]})
    id_to_row = {tid: i for i, tid in enumerate(uniq_ids)}
    emb_w_sl = reader.get_slice("model.language_model.embed_tokens.weight")
    emb_s_sl = reader.get_slice("model.language_model.embed_tokens.weight_scale")
    emb_s2 = reader.get_tensor("model.language_model.embed_tokens.weight_scale_2")
    emb_w_sub = torch.stack([emb_w_sl[tid] for tid in uniq_ids], dim=0)
    emb_s_sub = torch.stack([emb_s_sl[tid] for tid in uniq_ids], dim=0)
    emb_table = dequant_nvfp4_matrix(emb_w_sub, emb_s_sub, emb_s2, e2m1_lut, ue4m3_lut, device)
    if embed_norm:
        emb_table = rms_norm(emb_table, rms_eps, None)
    emb_table = emb_table.cpu()
    del emb_w_sub, emb_s_sub

    h_states: List[torch.Tensor] = []
    for p in prompts:
        rows = torch.tensor([id_to_row[int(t)] for t in p["tokens"]], dtype=torch.long)
        h_states.append(emb_table[rows].clone())
    del emb_table

    # Precompute RoPE cos/sin on GPU for max sequence length.
    max_t = max(len(p["tokens"]) for p in prompts)
    rope_cache: Dict[float, Tuple[torch.Tensor, torch.Tensor]] = {}
    for theta in sorted({th for th in layer_rope_theta if th > 0.0}):
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_t, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)  # [max_t, D/2]
        rope_cache[theta] = (torch.cos(freqs).unsqueeze(1), torch.sin(freqs).unsqueeze(1))

    def load_proj(prefix: str) -> torch.Tensor:
        return dequant_nvfp4_matrix(
            reader.get_tensor(f"{prefix}.weight"),
            reader.get_tensor(f"{prefix}.weight_scale"),
            reader.get_tensor(f"{prefix}.weight_scale_2"),
            e2m1_lut,
            ue4m3_lut,
            device,
        )

    def load_norm(key: str) -> torch.Tensor:
        t = reader.get_tensor(key).to(device=device, dtype=torch.float32)
        return (1.0 + t) if norm_plus_one else t

    # Step 2: Stream 1 layer at a time through all prompts.
    peak_mem_mib = 0.0
    for l in range(n_layers):
        tl = time.time()
        pfix = f"model.language_model.layers.{l}"
        in_norm = load_norm(f"{pfix}.input_layernorm.weight")
        post_attn_norm = load_norm(f"{pfix}.post_attention_layernorm.weight")
        pre_ffn_norm = load_norm(f"{pfix}.pre_feedforward_layernorm.weight")
        post_ffn_norm = load_norm(f"{pfix}.post_feedforward_layernorm.weight")

        wq = load_proj(f"{pfix}.self_attn.q_proj")
        wk = load_proj(f"{pfix}.self_attn.k_proj")
        wv = load_proj(f"{pfix}.self_attn.v_proj")
        wg_attn = load_proj(f"{pfix}.self_attn.gate_proj")
        wo = load_proj(f"{pfix}.self_attn.o_proj")

        is_sliding = layer_types[l] == "sliding_attention"
        sw = sliding_window if is_sliding else 0
        if is_sliding and swa_mode == "strict_diff":
            sw = sliding_window + 1
        theta = layer_rope_theta[l]

        # Run attention across all prompts while attention weights are resident on GPU.
        attn_outs: List[torch.Tensor] = []
        with torch.no_grad():
            for pi, x_cpu in enumerate(h_states):
                x = x_cpu.to(device=device, dtype=torch.float32)
                T = x.shape[0]
                xn = rms_norm(x, rms_eps, in_norm)
                q = F.linear(xn, wq).view(T, n_q, head_dim)
                k = F.linear(xn, wk).view(T, n_kv, head_dim)
                v = F.linear(xn, wv).view(T, n_kv, head_dim)
                g = F.linear(xn, wg_attn)

                q = rms_norm(q, rms_eps, None)
                k = rms_norm(k, rms_eps, None)
                if qk_mode == "both_mul_scale":
                    q = q * qk_scale
                    k = k * qk_scale
                    attn_scale = 1.0 / math.sqrt(head_dim)
                elif qk_mode == "q_mul_scale":
                    q = q * qk_scale
                    attn_scale = 1.0 / math.sqrt(head_dim)
                elif qk_mode == "attn_scale_qk":
                    attn_scale = qk_scale / math.sqrt(head_dim)
                else:
                    raise ValueError(f"unknown qk_mode {qk_mode}")

                if theta > 0.0:
                    cos, sin = rope_cache[theta]
                    q = apply_rope_half(q, cos[:T], sin[:T])
                    k = apply_rope_half(k, cos[:T], sin[:T])

                if kv_fp16:
                    k = k.to(torch.float16).to(torch.float32)
                    v = v.to(torch.float16).to(torch.float32)

                ctx = gqa_attention_fp32(q, k, v, sliding_window=sw, q_chunk=256, attn_scale=attn_scale)
                ctx = ctx * torch.sigmoid(g)
                ao = F.linear(ctx, wo)
                x = x + rms_norm(ao, post_eps, post_attn_norm)
                attn_outs.append(x.cpu())
                del x, xn, q, k, v, g, ctx, ao

        del wq, wk, wv, wg_attn, wo

        # MLP phase: load MLP projections one-by-one to keep peak VRAM < 2 GiB!
        w_gate = load_proj(f"{pfix}.mlp.gate_proj")
        gate_outs: List[torch.Tensor] = []
        norm_xs: List[torch.Tensor] = []
        with torch.no_grad():
            for x_cpu in attn_outs:
                x = x_cpu.to(device=device, dtype=torch.float32)
                xn = rms_norm(x, rms_eps, pre_ffn_norm)
                gate_outs.append(F.silu(F.linear(xn, w_gate)).cpu())
                norm_xs.append(xn.cpu())
                del x, xn
        del w_gate

        w_up = load_proj(f"{pfix}.mlp.up_proj")
        mlp_mids: List[torch.Tensor] = []
        with torch.no_grad():
            for xn_cpu, g_cpu in zip(norm_xs, gate_outs):
                xn = xn_cpu.to(device=device, dtype=torch.float32)
                up = F.linear(xn, w_up)
                mid = g_cpu.to(device=device, dtype=torch.float32) * up
                mlp_mids.append(mid.cpu())
                del xn, up, mid
        del w_up, norm_xs, gate_outs

        w_down = load_proj(f"{pfix}.mlp.down_proj")
        new_h: List[torch.Tensor] = []
        with torch.no_grad():
            for x_cpu, mid_cpu in zip(attn_outs, mlp_mids):
                mid = mid_cpu.to(device=device, dtype=torch.float32)
                mo = F.linear(mid, w_down)
                x = x_cpu.to(device=device, dtype=torch.float32)
                x = x + rms_norm(mo, post_eps, post_ffn_norm)
                new_h.append(x.cpu())
                del mid, mo, x
        del w_down, attn_outs, mlp_mids
        h_states = new_h

        if device.type == "cuda":
            peak_mem_mib = max(peak_mem_mib, torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if (l + 1) % 8 == 0 or l == 0 or l == n_layers - 1:
            print(f"[ref] layer {l:2d}/{n_layers} ({layer_types[l][:7]:7s} theta={theta:.0f}) done in {time.time() - tl:.2f}s | peak_vram={peak_mem_mib:.0f} MiB")

    # Step 3: Final norm + untied lm_head (chunked over vocab rows so VRAM < 2 GiB).
    fn_raw = reader.get_tensor("model.language_model.norm.weight").to(device=device, dtype=torch.float32)
    final_norm = (1.0 + fn_raw) if final_norm_plus_one else fn_raw
    eval_h_list: List[torch.Tensor] = []
    eval_offsets: List[Tuple[int, int]] = []
    cur = 0
    with torch.no_grad():
        for p, x_cpu in zip(prompts, h_states):
            ep = torch.tensor(p["eval_positions"], dtype=torch.long)
            x_sel = x_cpu[ep].to(device=device, dtype=torch.float32)
            x_sel = rms_norm(x_sel, rms_eps, final_norm)
            eval_h_list.append(x_sel)
            eval_offsets.append((cur, cur + len(p["eval_positions"])))
            cur += len(p["eval_positions"])
    H_eval = torch.cat(eval_h_list, dim=0)  # [N_total, hidden]
    total_eval = H_eval.shape[0]
    logits_all = np.empty((total_eval, vocab), dtype=np.float32)

    lm_w_sl = reader.get_slice("lm_head.weight")
    lm_s_sl = reader.get_slice("lm_head.weight_scale")
    lm_s2 = reader.get_tensor("lm_head.weight_scale_2")
    chunk_rows = 16384
    with torch.no_grad():
        for r0 in range(0, vocab, chunk_rows):
            r1 = min(vocab, r0 + chunk_rows)
            w_sub = lm_w_sl[r0:r1]
            s_sub = lm_s_sl[r0:r1]
            w_fp32 = dequant_nvfp4_matrix(w_sub, s_sub, lm_s2, e2m1_lut, ue4m3_lut, device)
            lg = torch.matmul(H_eval, w_fp32.transpose(0, 1))
            lg = lg * out_mult
            if softcap > 0.0:
                lg = softcap * torch.tanh(lg / softcap)
            logits_all[:, r0:r1] = lg.cpu().numpy()
            del w_sub, s_sub, w_fp32, lg

    ref_dir.mkdir(parents=True, exist_ok=True)
    for p, (a, b) in zip(prompts, eval_offsets):
        out_path = ref_dir / f"{p['name']}.bin"
        write_eoslgt(out_path, p["eval_positions"], logits_all[a:b], kv_bits=32)

    reader.close()
    del h_states, eval_h_list, H_eval
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[ref] finished 52L FP32 reference for {len(prompts)} prompts ({total_eval} positions) in {time.time() - t_start:.1f}s | peak_vram={peak_mem_mib:.0f} MiB")


# ---------------------------------------------------------------------------
# KL / Greedy / Top-5 / Cosine / Perplexity metrics
# ---------------------------------------------------------------------------

def log_softmax_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    m = np.max(x64, axis=-1, keepdims=True)
    shifted = x64 - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def compare_pair(ref: Dict, eos: Dict, tokens: List[int]) -> Dict:
    assert np.array_equal(ref["positions"], eos["positions"]), (
        f"position mismatch: ref={ref['positions']} eos={eos['positions']}"
    )
    assert ref["vocab"] == eos["vocab"], f"vocab mismatch: {ref['vocab']} vs {eos['vocab']}"
    pos = ref["positions"]
    l_ref = ref["logits"]
    l_eos = eos["logits"]

    lp_ref = log_softmax_f64(l_ref)
    lp_eos = log_softmax_f64(l_eos)
    p_ref = np.exp(lp_ref)
    p_eos = np.exp(lp_eos)

    # KL divergences per position.
    kl_fwd = np.sum(p_ref * (lp_ref - lp_eos), axis=-1)
    kl_rev = np.sum(p_eos * (lp_eos - lp_ref), axis=-1)

    top1_ref = np.argmax(l_ref, axis=-1)
    top1_eos = np.argmax(l_eos, axis=-1)
    top1_match = 100.0 * float(np.mean(top1_ref == top1_eos))

    # Top-5 overlap.
    overlaps = []
    for i in range(len(pos)):
        t5_r = set(np.argpartition(l_ref[i], -5)[-5:].tolist())
        t5_e = set(np.argpartition(l_eos[i], -5)[-5:].tolist())
        overlaps.append(len(t5_r & t5_e) / 5.0)
    top5_overlap = 100.0 * float(np.mean(overlaps))

    # Cosine similarity & max abs logit diff.
    r64 = l_ref.astype(np.float64)
    e64 = l_eos.astype(np.float64)
    dots = np.sum(r64 * e64, axis=-1)
    nr = np.linalg.norm(r64, axis=-1)
    ne = np.linalg.norm(e64, axis=-1)
    cos = dots / np.maximum(nr * ne, 1e-30)
    max_abs = float(np.max(np.abs(r64 - e64)))

    # Next-token NLL / Perplexity for audited positions with a following ground-truth token.
    nll_ref_vals = []
    nll_eos_vals = []
    for i, p_idx in enumerate(pos.tolist()):
        if p_idx + 1 < len(tokens):
            tgt = int(tokens[p_idx + 1])
            nll_ref_vals.append(-float(lp_ref[i, tgt]))
            nll_eos_vals.append(-float(lp_eos[i, tgt]))
    if nll_ref_vals:
        nll_ref = float(np.mean(nll_ref_vals))
        nll_eos = float(np.mean(nll_eos_vals))
        ppl_ref = math.exp(nll_ref)
        ppl_eos = math.exp(nll_eos)
        ppl_delta = 100.0 * (ppl_eos - ppl_ref) / max(ppl_ref, 1e-12)
    else:
        nll_ref = nll_eos = ppl_ref = ppl_eos = ppl_delta = float("nan")

    # Sanity check finite values.
    has_nan_eos = bool(np.isnan(l_eos).any() or np.isinf(l_eos).any())

    return {
        "n_pos": len(pos),
        "n_ppl_tok": len(nll_ref_vals),
        "kl_fwd_mean": float(np.mean(kl_fwd)),
        "kl_fwd_max": float(np.max(kl_fwd)),
        "kl_rev_mean": float(np.mean(kl_rev)),
        "top1_pct": top1_match,
        "top5_pct": top5_overlap,
        "cos_mean": float(np.mean(cos)),
        "cos_min": float(np.min(cos)),
        "max_abs": max_abs,
        "ppl_ref": ppl_ref,
        "ppl_eos": ppl_eos,
        "ppl_delta_pct": ppl_delta,
        "nll_ref_sum": float(np.sum(nll_ref_vals)) if nll_ref_vals else 0.0,
        "nll_eos_sum": float(np.sum(nll_eos_vals)) if nll_eos_vals else 0.0,
        "has_nonfinite_eos": has_nan_eos,
        "top1_ref_last": int(top1_ref[-1]),
        "top1_eos_last": int(top1_eos[-1]),
    }


def print_markdown_table(label: str, prompts: List[Dict], ref_dir: Path, eos_dir: Path) -> Dict:
    print(f"\n### {label}\n")
    print("| Prompt | N Pos | D_KL(ref‖eos) mean | D_KL(ref‖eos) max | D_KL(eos‖ref) mean | Top-1 | Top-5 | Cos (mean) | Max \|Δ\| | PPL_ref | PPL_eos | PPL Δ% |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    all_kl_fwd = []
    all_kl_rev = []
    all_kl_max = 0.0
    all_top1_num = 0.0
    all_top5_num = 0.0
    all_cos_num = 0.0
    all_max_abs = 0.0
    total_pos = 0
    total_ppl_tok = 0
    nll_ref_sum = 0.0
    nll_eos_sum = 0.0
    flagged = []

    for p in prompts:
        name = p["name"]
        ref_path = ref_dir / f"{name}.bin"
        eos_path = eos_dir / f"{name}.bin"
        if not eos_path.exists():
            print(f"| `{name}` | MISSING | — | — | — | — | — | — | — | — | — | — |")
            continue
        m = compare_pair(read_eoslgt(ref_path), read_eoslgt(eos_path), p["tokens"])
        total_pos += m["n_pos"]
        all_kl_fwd.append(m["kl_fwd_mean"] * m["n_pos"])
        all_kl_rev.append(m["kl_rev_mean"] * m["n_pos"])
        all_kl_max = max(all_kl_max, m["kl_fwd_max"])
        all_top1_num += (m["top1_pct"] / 100.0) * m["n_pos"]
        all_top5_num += (m["top5_pct"] / 100.0) * m["n_pos"]
        all_cos_num += m["cos_mean"] * m["n_pos"]
        all_max_abs = max(all_max_abs, m["max_abs"])
        total_ppl_tok += m["n_ppl_tok"]
        nll_ref_sum += m["nll_ref_sum"]
        nll_eos_sum += m["nll_eos_sum"]
        if m["kl_fwd_mean"] > 0.05 or m["has_nonfinite_eos"]:
            flagged.append((name, m["kl_fwd_mean"], m["kl_fwd_max"], m["top1_pct"], m["has_nonfinite_eos"]))
        print(
            f"| `{name}` | {m['n_pos']} | {m['kl_fwd_mean']:.6f} | {m['kl_fwd_max']:.6f} | "
            f"{m['kl_rev_mean']:.6f} | {m['top1_pct']:.1f}% | {m['top5_pct']:.1f}% | "
            f"{m['cos_mean']:.6f} | {m['max_abs']:.4f} | {m['ppl_ref']:.3f} | {m['ppl_eos']:.3f} | {m['ppl_delta_pct']:+.2f}% |"
        )

    if total_pos > 0:
        ov_kl_f = sum(all_kl_fwd) / total_pos
        ov_kl_r = sum(all_kl_rev) / total_pos
        ov_t1 = 100.0 * all_top1_num / total_pos
        ov_t5 = 100.0 * all_top5_num / total_pos
        ov_cos = all_cos_num / total_pos
        ov_ppl_r = math.exp(nll_ref_sum / total_ppl_tok) if total_ppl_tok else float("nan")
        ov_ppl_e = math.exp(nll_eos_sum / total_ppl_tok) if total_ppl_tok else float("nan")
        ov_ppl_d = 100.0 * (ov_ppl_e - ov_ppl_r) / max(ov_ppl_r, 1e-12) if total_ppl_tok else float("nan")
        print(
            f"| **OVERALL** | **{total_pos}** | **{ov_kl_f:.6f}** | **{all_kl_max:.6f}** | "
            f"**{ov_kl_r:.6f}** | **{ov_t1:.1f}%** | **{ov_t5:.1f}%** | "
            f"**{ov_cos:.6f}** | **{all_max_abs:.4f}** | **{ov_ppl_r:.3f}** | **{ov_ppl_e:.3f}** | **{ov_ppl_d:+.2f}%** |"
        )
    if flagged:
        print(f"\n> **FLAGGED (>0.05 KL or non-finite):** {flagged}")
    return {"label": label, "total_pos": total_pos, "flagged": flagged}


def main() -> int:
    ap = argparse.ArgumentParser(description="Muse Glimmer 1.5 52-Layer PyTorch FP32 KL Audit")
    ap.add_argument("--model", required=True, help="Path to muse-glimmer-1.5-30b-nvfp4")
    ap.add_argument("--work-dir", required=True, help="Directory for prompt suite, manifests, ref dumps, and Eos dumps")
    ap.add_argument("--long-len", type=int, default=2150, help="Length of long sliding-window crossing prompt")
    ap.add_argument("--prepare", action="store_true", help="Write prompts.json and per-backend batch manifests")
    ap.add_argument("--run-ref", action="store_true", help="Run 52-layer PyTorch IEEE FP32 reference")
    ap.add_argument("--compare", nargs="*", default=[], help="Subdirectories under work-dir to compare against ref/")
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--qk-mode", default="q_mul_scale", choices=["q_mul_scale", "both_mul_scale", "attn_scale_qk"])
    ap.add_argument("--swa-mode", default="inclusive", choices=["inclusive", "strict_diff"])
    ap.add_argument("--no-norm-plus-one", action="store_true")
    ap.add_argument("--no-final-norm-plus-one", action="store_true", help="Use raw model.language_model.norm.weight (default)")
    ap.add_argument("--final-norm-plus-one", action="store_true", help="Use (1 + model.language_model.norm.weight)")
    ap.add_argument("--no-embed-norm", action="store_true")
    ap.add_argument("--kv-fp16", action="store_true", help="Round K/V to FP16 before attention (ablation)")
    args = ap.parse_args()

    model_dir = Path(args.model)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = work_dir / "prompts.json"

    if args.prepare or not prompts_path.exists():
        prompts = build_prompt_suite(model_dir, long_len=args.long_len)
        prompts_path.write_text(json.dumps(prompts, indent=2))
        for tag in ["cuda_kv16", "cuda_kv4", "metal_kv16", "metal_kv4"]:
            sub = work_dir / tag
            sub.mkdir(parents=True, exist_ok=True)
            manifest = [
                {
                    "name": p["name"],
                    "tokens": p["tokens"],
                    "eval_positions": p["eval_positions"],
                    "out": str(sub / f"{p['name']}.bin"),
                }
                for p in prompts
            ]
            (work_dir / f"manifest_{tag}.json").write_text(json.dumps(manifest, indent=2))
        print(f"[prep] wrote {len(prompts)} prompts to {prompts_path}: " + ", ".join(f"{p['name']}({len(p['tokens'])}tok/{len(p['eval_positions'])}eval)" for p in prompts))
    else:
        prompts = json.loads(prompts_path.read_text())

    ref_dir = work_dir / "ref"
    if args.run_ref:
        run_reference(
            model_dir,
            prompts,
            ref_dir,
            device_str=args.device,
            swa_mode=args.swa_mode,
            qk_mode=args.qk_mode,
            norm_plus_one=not args.no_norm_plus_one,
            final_norm_plus_one=bool(args.final_norm_plus_one and not args.no_final_norm_plus_one),
            embed_norm=not args.no_embed_norm,
            kv_fp16=bool(args.kv_fp16),
        )

    for tag in args.compare:
        print_markdown_table(tag, prompts, ref_dir, work_dir / tag)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
