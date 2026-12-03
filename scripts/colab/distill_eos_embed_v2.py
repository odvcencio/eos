#!/usr/bin/env python3
"""Colab A100/L4 distillation trainer for Eos Embed v2 (--mode static | --mode mini | --mode qwen3).

Modes:
  static:
    Model2Vec-style SVD/token-projection initialization from the teacher's token
    embedding matrix + Zipfian SIF weighting, followed by supervised contrastive +
    MarginMSE + Matryoshka ([64, 128, 256]) fine-tuning. Exports weights + vocab
    JSON ready for Eos `StaticEmbedder`.

  mini:
    Pretrained BERT/MiniLM/Arctic/BGE/MXBAI encoder student distilled with
    MarginMSE + listwise KL teacher distillation + Matryoshka + optional
    pure-PyTorch LoRA + self-distillation anchor loss + final-20% differentiable
    TurboQuant random-rotation + q4/q5 STE noise injection on L2-normalized
    embeddings. Exports HF `safetensors` + `config.json` + `vocab.txt` directly
    ingestible by `eos import-pretrained-bert`.

  qwen3:
    Pretrained decoder-style embedding model (e.g. Qwen3-Embedding-0.6B with
    `last_token` pooling) fine-tuned with Matryoshka + TQ-QAT + pure-PyTorch
    LoRA + self-distillation anchor loss + native prompt preservation. Exports
    standard HF `model.safetensors` (without `lm_head`) + `config.json` +
    tokenizer + `config_sentence_transformers.json` + `turboquant_rotation_meta.json`.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel, AutoTokenizer

try:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    HAS_HF_HUB = True
except ImportError:
    HAS_HF_HUB = False

try:
    import pyarrow.parquet as pq

    HAS_PYARROW = True
except ImportError:
    HAS_PYARROW = False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_teacher_cache(cache_dir: Path, max_rows: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    parquet_files = sorted(cache_dir.glob("teacher_cache_shard_*.parquet"))
    jsonl_files = sorted(cache_dir.glob("teacher_cache_shard_*.jsonl"))

    if parquet_files:
        if not HAS_PYARROW:
            raise RuntimeError("pyarrow is required to read .parquet teacher cache shards")
        for p in parquet_files:
            table = pq.read_table(p)
            for rec in table.to_pylist():
                rows.append(rec)
                if max_rows > 0 and len(rows) >= max_rows:
                    return rows
    elif jsonl_files:
        for p in jsonl_files:
            with p.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
                    if max_rows > 0 and len(rows) >= max_rows:
                        return rows
    else:
        raise FileNotFoundError(f"no teacher_cache_shard_*.parquet or .jsonl found in {cache_dir}")
    return rows


class TeacherDistillDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        r = self.rows[idx]
        return {
            "query": str(r.get("query") or ""),
            "positive": str(r.get("positive") or ""),
            "negatives": [str(x) for x in (r.get("negatives") or [])],
            "dense_pos_score": float(r.get("dense_pos_score", 1.0)),
            "dense_neg_scores": [float(x) for x in (r.get("dense_neg_scores") or [])],
            "reranker_pos_logit": float(r.get("reranker_pos_logit", 1.0)),
            "reranker_neg_logits": [float(x) for x in (r.get("reranker_neg_logits") or [])],
        }


def make_ortho_rotation(dim: int, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(dim, dim, generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    diag = torch.sign(torch.diag(r))
    diag[diag == 0] = 1.0
    q = q * diag.unsqueeze(0)
    return q.to(device=device)


def hadamard_subblocks(dim: int) -> list[tuple[int, int]]:
    """Decompose dim into descending power-of-two blocks matching turboquant.hadamardBlocks."""
    blocks: list[tuple[int, int]] = []
    offset = 0
    remaining = dim
    while remaining > 0:
        p = 1
        while (p << 1) <= remaining:
            p <<= 1
        blocks.append((offset, p))
        offset += p
        remaining -= p
    return blocks


def resolve_tq_block_dims(spec: str, total_dim: int) -> list[int] | None:
    """Resolve --tq-block-dims into band widths summing to total_dim (or None for dense QR)."""
    norm = (spec or "").strip().lower()
    if norm in ("", "none", "dense"):
        return None
    raw_parts = [int(x.strip()) for x in norm.split(",") if x.strip()]
    if not raw_parts or any(b <= 0 for b in raw_parts):
        raise ValueError(f"invalid --tq-block-dims {spec!r}")
    bands: list[int] = []
    running = 0
    for b in raw_parts:
        if running + b <= total_dim:
            bands.append(b)
            running += b
        else:
            break
    if running < total_dim:
        for _, p in hadamard_subblocks(total_dim - running):
            bands.append(p)
    if sum(bands) != total_dim:
        raise ValueError(f"resolved block dims {bands} do not sum to {total_dim}")
    return bands


def resolve_tq_band_bits(spec: str, num_bands: int, default_bits: int) -> list[int]:
    norm = (spec or "").strip()
    if not norm:
        return [default_bits] * num_bands
    bits = [int(x.strip()) for x in norm.split(",") if x.strip()]
    if any(b not in (2, 3, 4, 5) for b in bits):
        raise ValueError(f"--tq-band-bits entries must be in {{2,3,4,5}}, got {bits}")
    if len(bits) < num_bands:
        bits.extend([bits[-1]] * (num_bands - len(bits)))
    return bits[:num_bands]


def _fwht_pow2(x: torch.Tensor) -> torch.Tensor:
    """Exact normalized Fast Walsh-Hadamard Transform along the last power-of-two dimension."""
    dim = x.shape[-1]
    if dim == 1:
        return x
    if dim & (dim - 1) != 0:
        raise ValueError(f"FWHT block size must be power of two, got {dim}")
    stages = dim.bit_length() - 1
    out = x
    for s in range(stages):
        step = 1 << s
        h = out.reshape(*out.shape[:-1], dim >> (s + 1), 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        out = torch.stack([a + b, a - b], dim=-2).reshape(*out.shape[:-1], dim)
    return out * (1.0 / math.sqrt(float(dim)))


def _fwht_blocks(x: torch.Tensor, subblocks: list[tuple[int, int]]) -> torch.Tensor:
    if len(subblocks) == 1 and subblocks[0] == (0, x.shape[-1]):
        return _fwht_pow2(x)
    parts = [_fwht_pow2(x[..., off : off + sz]) for off, sz in subblocks]
    return torch.cat(parts, dim=-1)


class BlockFWHTRotation:
    """Block-diagonal multi-round randomized FWHT matching turboquant MatryoshkaIPQuantizer."""

    def __init__(
        self,
        block_dims: list[int],
        seed: int,
        rounds: int = 3,
        device: torch.device | str = "cpu",
    ) -> None:
        if rounds < 1:
            raise ValueError(f"FWHT rounds must be >= 1, got {rounds}")
        self.block_dims = list(block_dims)
        self.total_dim = sum(self.block_dims)
        self.seed = int(seed)
        self.rounds = int(rounds)
        self.bands: list[dict[str, Any]] = []
        offset = 0
        for band_idx, bdim in enumerate(self.block_dims):
            band_seed = (int(seed) ^ ((band_idx + 1) * 0x9E3779B97F4A7C15)) & 0x7FFFFFFFFFFFFFFF
            gen = torch.Generator(device="cpu").manual_seed(band_seed)
            round_specs = []
            for _ in range(rounds):
                perm = torch.randperm(bdim, generator=gen, dtype=torch.long)
                inv_perm = torch.empty_like(perm)
                inv_perm[perm] = torch.arange(bdim, dtype=torch.long)
                s1 = torch.where(
                    torch.randint(0, 2, (bdim,), generator=gen) == 0,
                    torch.tensor(-1.0, dtype=torch.float32),
                    torch.tensor(1.0, dtype=torch.float32),
                )
                s2 = torch.where(
                    torch.randint(0, 2, (bdim,), generator=gen) == 0,
                    torch.tensor(-1.0, dtype=torch.float32),
                    torch.tensor(1.0, dtype=torch.float32),
                )
                round_specs.append(
                    {
                        "perm": perm.to(device=device),
                        "inv_perm": inv_perm.to(device=device),
                        "signs1": s1.to(device=device),
                        "signs2": s2.to(device=device),
                    }
                )
            self.bands.append(
                {
                    "offset": offset,
                    "dim": bdim,
                    "subblocks": hadamard_subblocks(bdim),
                    "rounds": round_specs,
                }
            )
            offset += bdim

    def forward_band(self, band_x: torch.Tensor, band_idx: int) -> torch.Tensor:
        spec = self.bands[band_idx]
        subblocks = spec["subblocks"]
        out = band_x
        for rd in spec["rounds"]:
            work = out[..., rd["perm"]] * rd["signs1"]
            work = _fwht_blocks(work, subblocks)
            out = (work * rd["signs2"])[..., rd["inv_perm"]]
        return out

    def inverse_band(self, band_z: torch.Tensor, band_idx: int) -> torch.Tensor:
        spec = self.bands[band_idx]
        subblocks = spec["subblocks"]
        out = band_z
        for rd in reversed(spec["rounds"]):
            work = out[..., rd["perm"]] * rd["signs2"]
            work = _fwht_blocks(work, subblocks)
            out = (work * rd["signs1"])[..., rd["inv_perm"]]
        return out


def turboquant_ste_noise(
    vecs: torch.Tensor,
    rotation: torch.Tensor | BlockFWHTRotation,
    bits: int = 4,
    band_bits: list[int] | None = None,
) -> torch.Tensor:
    """Apply block-diagonal FWHT (or dense QR) rotation + differentiable STE quantization."""
    if bits not in (2, 3, 4, 5):
        raise ValueError(f"TurboQuant STE bits must be in {{2,3,4,5}}, got {bits}")

    if isinstance(rotation, BlockFWHTRotation):
        num_bands = len(rotation.bands)
        eff_bits = band_bits if band_bits is not None else [bits] * num_bands
        reconstructed_bands: list[torch.Tensor] = []
        for idx, band_spec in enumerate(rotation.bands):
            off = band_spec["offset"]
            bdim = band_spec["dim"]
            b_width = eff_bits[idx]
            sub = vecs[..., off : off + bdim]
            band_norm = sub.norm(p=2, dim=-1, keepdim=True)
            unit_sub = sub / band_norm.clamp_min(1e-12)
            z_rot = rotation.forward_band(unit_sub, idx)
            bound = 3.5 / math.sqrt(float(bdim))
            levels = float((1 << b_width) - 1)
            step = (2.0 * bound) / levels
            z_clamped = torch.clamp(z_rot, -bound, bound)
            z_q = torch.round((z_clamped + bound) / step) * step - bound
            z_ste = z_rot + (z_q - z_rot).detach()
            recon_unit = rotation.inverse_band(z_ste, idx)
            reconstructed_bands.append(recon_unit * band_norm)
        reconstructed = torch.cat(reconstructed_bands, dim=-1)
        return F.normalize(reconstructed, p=2, dim=-1)

    dim = vecs.shape[-1]
    rot = rotation[:dim, :dim]
    z_rot = vecs @ rot
    # After Haar rotation on unit-norm vectors, coordinates have std ~ 1/sqrt(dim).
    # Clip to [-c, c] with c = 3.5 / sqrt(dim) and apply uniform mid-tread STE.
    bound = 3.5 / math.sqrt(float(dim))
    levels = float((1 << bits) - 1)
    step = (2.0 * bound) / levels
    z_clamped = torch.clamp(z_rot, -bound, bound)
    z_q = torch.round((z_clamped + bound) / step) * step - bound
    z_ste = z_rot + (z_q - z_rot).detach()
    reconstructed = z_ste @ rot.T
    return F.normalize(reconstructed, p=2, dim=-1)


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup followed by cosine decay down to min_lr_ratio."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, int(round(total_steps * max(0.0, float(warmup_ratio)))))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = min(1.0, float(max(0, step - warmup_steps)) / float(decay_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def compute_distill_losses(
    q_emb: torch.Tensor,
    p_emb: torch.Tensor,
    n_emb: torch.Tensor,  # [B, K, D]
    teacher_pos: torch.Tensor,  # [B]
    teacher_negs: torch.Tensor,  # [B, K]
    mrl_dims: list[int],
    temperature: float,
    margin_weight: float,
    kl_weight: float,
    isotropy_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    bsz, k_negs, dim = n_emb.shape
    total_loss = q_emb.new_zeros(())
    stats = {"infonce": 0.0, "margin_mse": 0.0, "kl_listwise": 0.0}

    valid_dims = [d for d in mrl_dims if d <= dim]
    if not valid_dims:
        valid_dims = [dim]

    t_scores = torch.cat([teacher_pos.unsqueeze(1), teacher_negs], dim=1)  # [B, 1+K]
    # Reranker logits span roughly [-10, +10]; map to [0, 1] probability margins to match cosine similarity scale
    # and soften teacher listwise distribution at temperature=2.0 without vanishing T^2 scaling.
    t_pos_prob = torch.sigmoid(teacher_pos)
    t_neg_prob = torch.sigmoid(teacher_negs)
    t_margins = t_pos_prob.unsqueeze(1) - t_neg_prob  # [B, K]
    t_probs = F.softmax(t_scores / 2.0, dim=-1)

    for d in valid_dims:
        qd = F.normalize(q_emb[:, :d], p=2, dim=-1)
        pd = F.normalize(p_emb[:, :d], p=2, dim=-1)
        nd = F.normalize(n_emb[:, :, :d], p=2, dim=-1)

        # In-batch positives + hard negatives for InfoNCE.
        inbatch_logits = (qd @ pd.T) / max(temperature, 1e-4)  # [B, B]
        hard_logits = (qd.unsqueeze(1) * nd).sum(dim=-1) / max(temperature, 1e-4)  # [B, K]
        all_logits = torch.cat([inbatch_logits, hard_logits], dim=1)
        labels = torch.arange(bsz, device=qd.device)
        loss_nce = F.cross_entropy(all_logits, labels)

        pos_sim = (qd * pd).sum(dim=-1)  # [B]
        neg_sim = (qd.unsqueeze(1) * nd).sum(dim=-1)  # [B, K]
        s_margins = pos_sim.unsqueeze(1) - neg_sim
        loss_margin = F.mse_loss(s_margins, t_margins)

        s_scores = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        s_log_probs = F.log_softmax(s_scores / max(temperature, 1e-4), dim=-1)
        loss_kl = F.kl_div(s_log_probs, t_probs, reduction="batchmean")

        dim_loss = loss_nce + margin_weight * loss_margin + kl_weight * loss_kl
        if isotropy_weight > 0.0:
            all_d = torch.cat([qd, pd], dim=0)
            dim_loss = dim_loss + isotropy_weight * all_d.mean(dim=0).pow(2).sum()

        weight = 1.0 / len(valid_dims)
        total_loss = total_loss + weight * dim_loss
        stats["infonce"] += weight * float(loss_nce.detach())
        stats["margin_mse"] += weight * float(loss_margin.detach())
        stats["kl_listwise"] += weight * float(loss_kl.detach())

    return total_loss, stats


class StaticEmbedderStudent(nn.Module):
    """Bag-of-tokens static embedder with Zipfian SIF weights + SVD projection."""

    def __init__(self, init_embeddings: torch.Tensor, init_token_weights: torch.Tensor) -> None:
        super().__init__()
        self.embeddings = nn.Embedding.from_pretrained(init_embeddings.float(), freeze=False)
        self.token_weights = nn.Parameter(init_token_weights.float())

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        emb = self.embeddings(input_ids)  # [B, L, D]
        w = F.softplus(self.token_weights[input_ids]) * attention_mask.float()
        denom = w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        pooled = (emb * w.unsqueeze(-1)).sum(dim=1) / denom
        return F.normalize(pooled, p=2, dim=-1)


def build_model2vec_svd_init(
    teacher_model_id: str,
    output_dim: int,
    sif_a: float = 1e-3,
    device: torch.device | str = "cpu",
    batch_size: int = 512,
) -> tuple[Any, torch.Tensor, torch.Tensor]:
    print(f"[static] loading teacher model from {teacher_model_id} for Model2Vec SVD init...", file=sys.stderr)
    tok = AutoTokenizer.from_pretrained(teacher_model_id)
    teacher = AutoModel.from_pretrained(teacher_model_id, torch_dtype=torch.float32).to(device).eval()

    vocab_size = int(len(tok))
    teacher_dim = int(getattr(teacher.config, "hidden_size", 0) or teacher.get_input_embeddings().weight.shape[1])
    cls_id = getattr(tok, "cls_token_id", None)
    sep_id = getattr(tok, "sep_token_id", None)
    use_wrap = cls_id is not None and sep_id is not None
    dev = torch.device(device)
    amp_ok = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if (amp_ok and torch.cuda.get_device_capability(dev)[0] >= 8) else (torch.float16 if amp_ok else torch.float32)

    try:
        rows_out: list[torch.Tensor] = []
        with torch.no_grad():
            for start in range(0, vocab_size, batch_size):
                end = min(vocab_size, start + batch_size)
                ids = torch.arange(start, end, dtype=torch.long, device=dev)
                if use_wrap:
                    cls_col = torch.full((end - start, 1), int(cls_id), dtype=torch.long, device=dev)
                    sep_col = torch.full((end - start, 1), int(sep_id), dtype=torch.long, device=dev)
                    input_ids = torch.cat([cls_col, ids.unsqueeze(1), sep_col], dim=1)
                else:
                    input_ids = ids.unsqueeze(1)
                attn_mask = torch.ones_like(input_ids)
                with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_ok):
                    out = teacher(input_ids=input_ids, attention_mask=attn_mask)
                pooled = out.last_hidden_state.float().mean(dim=1).cpu()
                rows_out.append(pooled)
        emb_weight = torch.cat(rows_out, dim=0)
        print(f"[static] encoded {vocab_size} tokens through {teacher_model_id} (shape={tuple(emb_weight.shape)})", file=sys.stderr)
    except Exception as exc:
        print(f"[static warn] full teacher Model2Vec pass failed ({exc}); falling back to input embeddings", file=sys.stderr)
        with torch.no_grad():
            emb_weight = teacher.get_input_embeddings().weight.detach().float().cpu().clone()
    finally:
        del teacher
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    vocab_size, teacher_dim = emb_weight.shape
    emb_centered = emb_weight - emb_weight.mean(dim=0, keepdim=True)
    # Truncated SVD via torch.pca_lowrank for fast Colab execution.
    q_rank = min(output_dim, teacher_dim, vocab_size - 1)
    _, _, v = torch.pca_lowrank(emb_centered, q=q_rank, center=False, niter=4)
    projected = emb_centered @ v[:, :q_rank]
    if q_rank < output_dim:
        pad = torch.zeros(vocab_size, output_dim - q_rank, dtype=projected.dtype)
        projected = torch.cat([projected, pad], dim=1)
    projected = F.normalize(projected, p=2, dim=-1)

    # Zipfian SIF prior across token ranks (approximated by vocab index).
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float32)
    probs = ranks.pow(-1.0)
    probs = probs / probs.sum()
    sif_weights = sif_a / (sif_a + probs)
    # Convert to softplus pre-activation.
    init_w = torch.log(torch.expm1(sif_weights.clamp_min(1e-3)))
    return tok, projected, init_w


def run_static_mode(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_teacher_cache(args.teacher_cache, max_rows=args.max_rows)
    dataset = TeacherDistillDataset(rows)

    tokenizer, init_emb, init_w = build_model2vec_svd_init(
        args.teacher_model, output_dim=args.static_dim, device=device
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "[PAD]"

    student = StaticEmbedderStudent(init_emb, init_w).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)

    mrl_dims = [64, 128, 256]

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        queries = [b["query"] for b in batch]
        positives = [b["positive"] for b in batch]
        k = min(len(b["negatives"]) for b in batch)
        negs = [n for b in batch for n in b["negatives"][:k]]
        q_tok = tokenizer(queries, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        p_tok = tokenizer(positives, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        n_tok = tokenizer(negs, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        t_pos = torch.tensor([b["reranker_pos_logit"] for b in batch], dtype=torch.float32)
        t_negs = torch.tensor([b["reranker_neg_logits"][:k] for b in batch], dtype=torch.float32)
        return {
            "q_tok": q_tok,
            "p_tok": p_tok,
            "n_tok": n_tok,
            "k": k,
            "t_pos": t_pos,
            "t_negs": t_negs,
        }

    static_dim = int(args.static_dim)
    block_dims = resolve_tq_block_dims(args.tq_block_dims, static_dim)
    band_bits: list[int] | None = None
    if block_dims is not None:
        band_bits = resolve_tq_band_bits(args.tq_band_bits, len(block_dims), args.tq_bits)
        mrl_dims = []
        acc_dim = 0
        for b in block_dims:
            acc_dim += b
            mrl_dims.append(acc_dim)
        tq_rot: torch.Tensor | BlockFWHTRotation = BlockFWHTRotation(
            block_dims=block_dims,
            seed=args.tq_seed,
            rounds=args.tq_fwht_rounds,
            device=device,
        )
    else:
        mrl_dims = [d for d in (64, 128, 256) if d <= static_dim]
        if static_dim not in mrl_dims:
            mrl_dims.append(static_dim)
        tq_rot = make_ortho_rotation(static_dim, seed=args.tq_seed, device=device)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    total_steps = max(1, len(loader) * args.epochs)
    qat_start_step = int(0.80 * total_steps)
    scheduler = build_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_ratio=args.warmup_ratio)

    ckpt_path = args.output_dir / "checkpoint_static.pt"
    start_epoch = 0
    global_step = 0
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        student.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt.get("global_step", start_epoch * len(loader)))
        print(f"[static resume] epoch={start_epoch} global_step={global_step}", file=sys.stderr)

    student.train()
    for epoch in range(start_epoch, args.epochs):
        total_loss = 0.0
        for step, batch in enumerate(loader):
            optimizer.zero_grad(set_to_none=True)
            q_emb = student(
                batch["q_tok"]["input_ids"].to(device),
                batch["q_tok"]["attention_mask"].to(device),
            )
            p_emb = student(
                batch["p_tok"]["input_ids"].to(device),
                batch["p_tok"]["attention_mask"].to(device),
            )
            n_flat = student(
                batch["n_tok"]["input_ids"].to(device),
                batch["n_tok"]["attention_mask"].to(device),
            )

            in_tq_qat = (not args.no_static_qat) and (global_step >= qat_start_step)
            if in_tq_qat:
                q_emb = turboquant_ste_noise(q_emb, tq_rot, bits=args.tq_bits, band_bits=band_bits)
                p_emb = turboquant_ste_noise(p_emb, tq_rot, bits=args.tq_bits, band_bits=band_bits)
                n_flat = turboquant_ste_noise(n_flat, tq_rot, bits=args.tq_bits, band_bits=band_bits)

            n_emb = n_flat.view(q_emb.shape[0], batch["k"], -1)

            loss, stats = compute_distill_losses(
                q_emb,
                p_emb,
                n_emb,
                batch["t_pos"].to(device),
                batch["t_negs"].to(device),
                mrl_dims=mrl_dims,
                temperature=args.temperature,
                margin_weight=args.margin_weight,
                kl_weight=args.kl_weight,
                isotropy_weight=args.isotropy_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            total_loss += float(loss.detach())
            if (step + 1) % 25 == 0:
                print(
                    f"[static epoch {epoch+1}/{args.epochs} step {step+1} tq_qat={in_tq_qat}] "
                    f"loss={loss.item():.4f} nce={stats['infonce']:.4f} mse={stats['margin_mse']:.4f}",
                    file=sys.stderr,
                )

        torch.save(
            {
                "epoch": epoch,
                "global_step": global_step,
                "model": student.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            ckpt_path,
        )
        print(f"[static] epoch {epoch+1} avg_loss={total_loss/max(1, len(loader)):.4f}", file=sys.stderr)

    # Export Eos StaticEmbedder artifacts.
    export_dir = args.output_dir / "static_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        weights = student.embeddings.weight.detach().cpu().contiguous()
        sif_w = F.softplus(student.token_weights.detach().cpu()).contiguous()

    st_path = export_dir / "eos_static_embedder.safetensors"
    save_safetensors(
        {"token_embeddings.weight": weights, "token_weights": sif_w},
        str(st_path),
    )

    vocab = tokenizer.get_vocab()
    vocab_path = export_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    weights_meta_path = export_dir / "eos_static_embedder_weights.json"
    weights_meta_path.write_text(
        json.dumps(
            {
                "schema": "eos.static_embedder.v1",
                "vocab_size": int(weights.shape[0]),
                "embedding_dim": int(weights.shape[1]),
                "matryoshka_dims": mrl_dims,
                "pooling": "sif_weighted_mean",
                "normalization": "l2",
                "turboquant_qat": {
                    "enabled": not args.no_static_qat,
                    "turboquant_qat_bits": int(args.tq_bits),
                    "turboquant_rotation_seed": int(args.tq_seed),
                    "turboquant_rotation_mode": "block_fwht" if block_dims else "dense_qr",
                    "turboquant_block_dims": block_dims or [],
                    "turboquant_band_bits": band_bits or [],
                    "turboquant_fwht_rounds": int(args.tq_fwht_rounds) if block_dims else 0,
                    "final_fraction_qat": 0.20,
                },
                "safetensors_file": st_path.name,
                "safetensors_sha256": sha256_file(st_path),
                "vocab_file": vocab_path.name,
                "vocab_sha256": sha256_file(vocab_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    tokenizer.save_pretrained(str(export_dir))
    print(f"[static] exported Eos StaticEmbedder bundle -> {export_dir}", file=sys.stderr)


def mean_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden)
    summed = (last_hidden * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1e-6)
    return F.normalize(summed / counts, p=2, dim=-1)


def last_token_pool(last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Gather the last unmasked token for either left or right padding."""
    positions = torch.arange(attention_mask.size(1), device=attention_mask.device)
    last_index = positions.masked_fill(attention_mask == 0, -1).amax(dim=1)
    rows = torch.arange(last_hidden.size(0), device=last_hidden.device)
    pooled = last_hidden[rows, last_index.clamp_min(0)]
    return pooled.masked_fill(last_index.unsqueeze(1) < 0, 0)


def resolve_prompts(
    model_id: str,
    auto_prompts: bool,
    query_prefix: str | None,
    document_prefix: str | None,
) -> dict[str, str]:
    native = {}
    if auto_prompts or query_prefix is not None or document_prefix is not None:
        filename = "config_sentence_transformers.json"
        model_dir = Path(model_id)
        path = None
        if model_dir.is_dir():
            candidate = model_dir / filename
            if candidate.is_file():
                path = candidate
        elif HAS_HF_HUB:
            try:
                path = Path(hf_hub_download(repo_id=model_id, filename=filename))
            except EntryNotFoundError:
                pass
        if path is not None:
            native = json.loads(path.read_text(encoding="utf-8")).get("prompts") or {}

    prompts = {}
    for role, override, aliases in (
        ("query", query_prefix, ("query", "retrieval.query")),
        ("document", document_prefix, ("document", "passage", "corpus", "retrieval.passage")),
    ):
        if override is None:
            override = next(
                (native[key] for key in aliases if isinstance(native.get(key), str)), ""
            )
        prompts[role] = override
    return prompts


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(base.weight.new_empty((rank, base.in_features)))
        self.lora_b = nn.Parameter(base.weight.new_zeros((base.out_features, rank)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.enabled = True
        self.merged = False

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        output = self.base(inputs)
        if self.enabled and not self.merged:
            output = output + self.scale * F.linear(F.linear(inputs, self.lora_a), self.lora_b)
        return output

    @torch.no_grad()
    def merge(self) -> nn.Linear:
        if not self.merged:
            dtype = torch.promote_types(self.base.weight.dtype, torch.float32)
            delta = self.lora_b.to(dtype) @ self.lora_a.to(dtype)
            self.base.weight.add_(delta.mul_(self.scale))
            self.merged = True
        return self.base


def inject_lora(
    model: nn.Module, rank: int, alpha: float, targets: list[str]
) -> dict[str, LoRALinear]:
    matches = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear)
        and any(name == target or name.endswith("." + target) for target in targets)
    ]
    if not matches:
        raise ValueError(f"--lora-targets matched no linear layers: {targets}")

    model.requires_grad_(False)
    adapters = {}
    for name, base in matches:
        parent, _, child = name.rpartition(".")
        adapter = LoRALinear(base, rank, alpha)
        setattr(model.get_submodule(parent), child, adapter)
        adapters[name] = adapter
    return adapters


def encode_embeddings(
    model: nn.Module, inputs: dict[str, torch.Tensor], pooling: str
) -> torch.Tensor:
    hidden = model(**inputs).last_hidden_state
    if pooling == "masked_mean":
        return mean_pool(hidden.float(), inputs["attention_mask"])
    if pooling == "last_token":
        pooled = last_token_pool(hidden, inputs["attention_mask"])
    else:
        pooled = hidden[:, 0]
    return F.normalize(pooled.float(), p=2, dim=-1)


@torch.no_grad()
def encode_anchor(
    model: nn.Module,
    token_batches: list[dict[str, torch.Tensor]],
    pooling: str,
    adapters: dict[str, LoRALinear],
) -> torch.Tensor:
    was_training = model.training
    enabled = [adapter.enabled for adapter in adapters.values()]
    try:
        model.eval()
        for adapter in adapters.values():
            adapter.enabled = False
        return torch.cat([encode_embeddings(model, batch, pooling) for batch in token_batches])
    finally:
        for adapter, was_enabled in zip(adapters.values(), enabled):
            adapter.enabled = was_enabled
        model.train(was_training)


def save_eos_bert_model(model: nn.Module, export_dir: Path) -> None:
    """Write weights and config for the Eos BERT importer."""
    cfg = model.config
    cfg_dict = {
        "architectures": ["BertModel"],
        "model_type": "bert",
        "vocab_size": int(cfg.vocab_size),
        "hidden_size": int(cfg.hidden_size),
        "num_hidden_layers": int(cfg.num_hidden_layers),
        "num_attention_heads": int(cfg.num_attention_heads),
        "intermediate_size": int(cfg.intermediate_size),
        "hidden_act": str(getattr(cfg, "hidden_act", "gelu") or "gelu"),
        "hidden_dropout_prob": float(getattr(cfg, "hidden_dropout_prob", 0.1)),
        "attention_probs_dropout_prob": float(getattr(cfg, "attention_probs_dropout_prob", 0.1)),
        "max_position_embeddings": int(cfg.max_position_embeddings),
        "type_vocab_size": int(getattr(cfg, "type_vocab_size", 2) or 2),
        "layer_norm_eps": float(getattr(cfg, "layer_norm_eps", 1e-12)),
        "position_embedding_type": "absolute",
        "pad_token_id": int(getattr(cfg, "pad_token_id", 0) or 0),
    }
    (export_dir / "config.json").write_text(
        json.dumps(cfg_dict, indent=2) + "\n", encoding="utf-8"
    )

    # Strip any leading "bert." prefix so tensor names match Eos BERT importer exactly.
    state = {}
    for name, tensor in model.state_dict().items():
        clean_name = name[5:] if name.startswith("bert.") else name
        if clean_name == "embeddings.position_ids":
            continue
        state[clean_name] = tensor.detach().cpu().float().contiguous()

    save_safetensors(state, str(export_dir / "model.safetensors"))


def export_transformer_snapshot(
    model: nn.Module,
    tokenizer: Any,
    export_dir: Path,
    pooling: str,
    max_length: int,
    tq_bits: int,
    tq_seed: int,
    tq_block_dims: list[int] | None = None,
    tq_band_bits: list[int] | None = None,
    tq_fwht_rounds: int = 3,
    mrl_dims: list[int] | None = None,
    *,
    export_format: str,
    prompts: dict[str, str],
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    if export_format == "hf_decoder":
        model.base_model.save_pretrained(export_dir, safe_serialization=True)
        modules = [
            {"idx": ix, "name": str(ix), "path": path, "type": f"sentence_transformers.models.{kind}"}
            for ix, (path, kind) in enumerate(
                (("", "Transformer"), ("1_Pooling", "Pooling"), ("2_Normalize", "Normalize"))
            )
        ]
        (export_dir / "modules.json").write_text(
            json.dumps(modules, indent=2) + "\n", encoding="utf-8"
        )
    else:
        save_eos_bert_model(model, export_dir)

    st_path = export_dir / "model.safetensors"
    tokenizer.save_pretrained(str(export_dir))
    if export_format == "hf_bert" and not (export_dir / "vocab.txt").exists():
        vocab = tokenizer.get_vocab()
        ordered = [tok for tok, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        (export_dir / "vocab.txt").write_text("\n".join(ordered) + "\n", encoding="utf-8")

    # SentenceTransformers pooling and sequence length metadata.
    pool_dir = export_dir / "1_Pooling"
    pool_dir.mkdir(parents=True, exist_ok=True)
    pool_config = {
        "word_embedding_dimension": int(model.config.hidden_size),
        "pooling_mode_cls_token": pooling == "cls",
        "pooling_mode_mean_tokens": pooling == "masked_mean",
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
    }
    if pooling == "last_token":
        pool_config["pooling_mode_lasttoken"] = True
    (pool_dir / "config.json").write_text(
        json.dumps(pool_config, indent=2) + "\n", encoding="utf-8"
    )
    (export_dir / "sentence_bert_config.json").write_text(
        json.dumps({"max_seq_length": int(max_length)}, indent=2) + "\n",
        encoding="utf-8",
    )
    (export_dir / "config_sentence_transformers.json").write_text(
        json.dumps({"prompts": prompts}, indent=2) + "\n",
        encoding="utf-8",
    )
    (export_dir / "turboquant_rotation_meta.json").write_text(
        json.dumps(
            {
                "turboquant_qat_bits": int(tq_bits),
                "turboquant_rotation_seed": int(tq_seed),
                "turboquant_rotation_mode": "block_fwht" if tq_block_dims else "dense_qr",
                "turboquant_block_dims": tq_block_dims or [],
                "turboquant_band_bits": tq_band_bits or [],
                "turboquant_fwht_rounds": int(tq_fwht_rounds) if tq_block_dims else 0,
                "matryoshka_dims": mrl_dims or [],
                "final_fraction_qat": 0.20,
                "safetensors_sha256": sha256_file(st_path),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_mini_mode(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_teacher_cache(args.teacher_cache, max_rows=args.max_rows)
    dataset = TeacherDistillDataset(rows)

    tokenizer = AutoTokenizer.from_pretrained(args.student_model)
    config = AutoConfig.from_pretrained(args.student_model)
    is_qwen3 = config.model_type == "qwen3"
    if is_qwen3 or args.export_format == "hf_decoder":
        config.use_cache = False
    if args.num_layers > 0 and args.num_layers < config.num_hidden_layers:
        config.num_hidden_layers = args.num_layers
    model = AutoModel.from_pretrained(args.student_model, config=config)
    prompts = resolve_prompts(
        args.student_model, args.auto_prompts, args.query_prefix, args.document_prefix
    )
    if args.lora_r > 0:
        model.float()
    model.to(device)

    adapters: dict[str, LoRALinear] = {}
    if args.lora_r > 0:
        target_spec = args.lora_targets
        if target_spec is None:
            target_spec = (
                "q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"
                if is_qwen3
                else "query,key,value,dense"
            )
        targets = [name.strip() for name in target_spec.split(",") if name.strip()]
        adapters = inject_lora(model, args.lora_r, args.lora_alpha, targets)

    anchor_model = None
    if args.anchor_weight > 0:
        anchor_model = model if adapters else copy.deepcopy(model).requires_grad_(False).eval()

    if is_qwen3 or (args.gradient_checkpointing and adapters):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    elif args.gradient_checkpointing:
        model.gradient_checkpointing_enable()

    hidden_dim = int(model.config.hidden_size)
    block_dims = resolve_tq_block_dims(args.tq_block_dims, hidden_dim)
    band_bits: list[int] | None = None
    if block_dims is not None:
        band_bits = resolve_tq_band_bits(args.tq_band_bits, len(block_dims), args.tq_bits)
        mrl_dims = []
        acc_dim = 0
        for b in block_dims:
            acc_dim += b
            mrl_dims.append(acc_dim)
        tq_rot: torch.Tensor | BlockFWHTRotation = BlockFWHTRotation(
            block_dims=block_dims,
            seed=args.tq_seed,
            rounds=args.tq_fwht_rounds,
            device=device,
        )
    else:
        mrl_dims = [d for d in (64, 128, 256, 384) if d <= hidden_dim]
        if hidden_dim not in mrl_dims:
            mrl_dims.append(hidden_dim)
        tq_rot = make_ortho_rotation(hidden_dim, seed=args.tq_seed, device=device)

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        queries = [prompts["query"] + b["query"] for b in batch]
        positives = [prompts["document"] + b["positive"] for b in batch]
        k = min(len(b["negatives"]) for b in batch)
        negs = [prompts["document"] + n for b in batch for n in b["negatives"][:k]]
        q_tok = tokenizer(queries, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        p_tok = tokenizer(positives, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        n_tok = tokenizer(negs, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
        t_pos = torch.tensor([b["reranker_pos_logit"] for b in batch], dtype=torch.float32)
        t_negs = torch.tensor([b["reranker_neg_logits"][:k] for b in batch], dtype=torch.float32)
        return {
            "q_tok": q_tok,
            "p_tok": p_tok,
            "n_tok": n_tok,
            "k": k,
            "t_pos": t_pos,
            "t_negs": t_negs,
        }

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    total_steps = max(1, len(loader) * args.epochs)
    qat_start_step = int(0.80 * total_steps)
    scheduler = build_warmup_cosine_scheduler(optimizer, total_steps=total_steps, warmup_ratio=args.warmup_ratio)

    ckpt_path = args.output_dir / f"checkpoint_{args.mode}.pt"
    start_epoch = 0
    start_step = 0
    global_step = 0

    def save_checkpoint(ep: int, step_in_ep: int, done_ep: bool) -> None:
        tmp_path = ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "epoch": ep,
                "step_in_epoch": step_in_ep,
                "done_epoch": done_ep,
                "global_step": global_step,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            tmp_path,
        )
        tmp_path.replace(ckpt_path)

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if ckpt.get("done_epoch", True):
            start_epoch = int(ckpt["epoch"]) + 1
            start_step = 0
        else:
            start_epoch = int(ckpt["epoch"])
            start_step = int(ckpt.get("step_in_epoch", 0))
        global_step = int(ckpt.get("global_step", start_epoch * len(loader) + start_step))
        del ckpt
        print(
            f"[{args.mode} resume] epoch={start_epoch} step_in_epoch={start_step} global_step={global_step}",
            file=sys.stderr,
        )

    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8)
        else (torch.float16 if use_amp else torch.float32)
    )
    use_scaler = use_amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    for epoch in range(start_epoch, args.epochs):
        total_loss = 0.0
        for step, batch in enumerate(loader):
            if epoch == start_epoch and step < start_step:
                continue
            optimizer.zero_grad(set_to_none=True)
            token_batches = [
                {key: batch[group][key].to(device) for key in ("input_ids", "attention_mask")}
                for group in ("q_tok", "p_tok", "n_tok")
            ]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                base_full = None
                if anchor_model is not None:
                    base_full = encode_anchor(anchor_model, token_batches, args.pooling, adapters)
                q_emb, p_emb, n_flat = [
                    encode_embeddings(model, inputs, args.pooling) for inputs in token_batches
                ]

            anchor_loss = None
            if base_full is not None:
                student_full = torch.cat((q_emb, p_emb, n_flat))
                anchor_loss = (1 - F.cosine_similarity(student_full, base_full)).mean()

            # Final 20%: differentiable TurboQuant block-FWHT (or dense) rotation + STE noise injection.
            in_tq_qat = global_step >= qat_start_step
            if in_tq_qat:
                q_emb = turboquant_ste_noise(q_emb, tq_rot, bits=args.tq_bits, band_bits=band_bits)
                p_emb = turboquant_ste_noise(p_emb, tq_rot, bits=args.tq_bits, band_bits=band_bits)
                n_flat = turboquant_ste_noise(n_flat, tq_rot, bits=args.tq_bits, band_bits=band_bits)

            n_emb = n_flat.view(q_emb.shape[0], batch["k"], -1)
            loss, stats = compute_distill_losses(
                q_emb,
                p_emb,
                n_emb,
                batch["t_pos"].to(device),
                batch["t_negs"].to(device),
                mrl_dims=mrl_dims,
                temperature=args.temperature,
                margin_weight=args.margin_weight,
                kl_weight=args.kl_weight,
                isotropy_weight=args.isotropy_weight,
            )
            if anchor_loss is not None:
                loss = loss + args.anchor_weight * anchor_loss
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
            scheduler.step()

            global_step += 1
            total_loss += float(loss.detach())
            if (step + 1) % 25 == 0:
                anchor_log = f" anchor={anchor_loss.item():.4f}" if anchor_loss is not None else ""
                print(
                    f"[{args.mode} epoch {epoch+1}/{args.epochs} step {step+1} tq_qat={in_tq_qat}] "
                    f"loss={loss.item():.4f} nce={stats['infonce']:.4f} kl={stats['kl_listwise']:.4f}"
                    f"{anchor_log}",
                    file=sys.stderr,
                )
            if args.save_every_steps > 0 and (step + 1) % args.save_every_steps == 0:
                save_checkpoint(epoch, step + 1, done_ep=False)
                print(
                    f"[{args.mode} checkpoint] saved epoch={epoch+1} step={step+1} global_step={global_step}",
                    file=sys.stderr,
                )

        save_checkpoint(epoch, len(loader), done_ep=True)
        print(f"[{args.mode}] epoch {epoch+1} avg_loss={total_loss/max(1, len(loader)):.4f}", file=sys.stderr)

    for name, adapter in adapters.items():
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, adapter.merge())

    export_dir = args.output_dir / f"{args.export_format}_export"
    export_transformer_snapshot(
        model,
        tokenizer,
        export_dir,
        pooling=args.pooling,
        max_length=args.max_length,
        tq_bits=args.tq_bits,
        tq_seed=args.tq_seed,
        tq_block_dims=block_dims,
        tq_band_bits=band_bits,
        tq_fwht_rounds=args.tq_fwht_rounds,
        mrl_dims=mrl_dims,
        export_format=args.export_format,
        prompts=prompts,
    )
    export_label = "Eos-ready HF BERT" if args.export_format == "hf_bert" else "HF decoder"
    print(f"[{args.mode}] exported {export_label} snapshot -> {export_dir}", file=sys.stderr)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("static", "mini", "qwen3"), required=True)
    parser.add_argument("--teacher-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--teacher-model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument(
        "--student-model",
        help="Warm-start HF model ID or directory. Defaults to Arctic-XS for mini and Qwen3-Embedding-0.6B for qwen3.",
    )
    parser.add_argument(
        "--num-layers", type=int,
        help="Layer cap. Defaults to 6 in legacy mini mode and full depth for LoRA or decoder export. Use 0 for full depth.",
    )
    parser.add_argument("--static-dim", type=int, default=256)
    parser.add_argument(
        "--pooling", choices=("masked_mean", "cls", "last_token"),
        help="Defaults to masked_mean for mini and last_token for qwen3.",
    )
    parser.add_argument(
        "--export-format", choices=("hf_bert", "hf_decoder"),
        help="Defaults to hf_bert for mini and hf_decoder for qwen3.",
    )
    parser.add_argument("--query-prefix", help="Override the warm-start query prefix.")
    parser.add_argument("--document-prefix", help="Override the warm-start document prefix.")
    parser.add_argument("--auto-prompts", action="store_true", help="Use prompts from the warm-start HF model.")
    parser.add_argument("--lora-r", type=int, default=0, help="Train only LoRA adapters at this rank. Zero disables LoRA.")
    parser.add_argument("--lora-alpha", type=float, default=16.0, help="Scale the LoRA update by alpha divided by rank.")
    parser.add_argument("--lora-targets", help="Comma-separated linear layer names or suffixes. Defaults depend on the model.")
    parser.add_argument("--anchor-weight", type=float, default=0.0, help="Weight of the frozen warm-start embedding loss.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--margin-weight", type=float, default=0.5)
    parser.add_argument("--kl-weight", type=float, default=0.5)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--isotropy-weight", type=float, default=0.0)
    parser.add_argument("--tq-bits", type=int, choices=(2, 3, 4, 5), default=4)
    parser.add_argument(
        "--tq-block-dims",
        default="64,64,128,128",
        help="Comma-separated power-of-two Matryoshka FWHT band widths matching MatryoshkaIPQuantizer (or 'dense' for legacy QR).",
    )
    parser.add_argument(
        "--tq-band-bits",
        default="",
        help="Optional per-band STE bit widths (e.g. '4,4,2,2'); defaults to uniform --tq-bits.",
    )
    parser.add_argument("--tq-fwht-rounds", type=int, default=3)
    parser.add_argument("--tq-seed", type=int, default=1337)
    parser.add_argument("--no-static-qat", action="store_true", help="Disable final-20%% Block-FWHT STE noise injection in --mode static.")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every-steps", type=int, default=500, help="Atomic mid-epoch checkpoint interval in steps (0 disables).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.lora_r < 0:
        parser.error("--lora-r must be non-negative")
    qwen3 = args.mode == "qwen3"
    if args.student_model is None:
        args.student_model = "Qwen/Qwen3-Embedding-0.6B" if qwen3 else "Snowflake/snowflake-arctic-embed-xs"
    if args.pooling is None:
        args.pooling = "last_token" if qwen3 else "masked_mean"
    if args.export_format is None:
        args.export_format = "hf_decoder" if qwen3 else "hf_bert"
    if args.num_layers is None:
        full_depth = qwen3 or args.lora_r > 0 or args.export_format == "hf_decoder"
        args.num_layers = 0 if full_depth else 6
    return args


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "static":
        run_static_mode(args)
    else:
        run_mini_mode(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
