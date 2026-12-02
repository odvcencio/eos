#!/usr/bin/env python3
"""Colab A100/L4 trainer for Eos Coder LMs (Qwen2.5-Coder-0.5B / Qwen3-0.6B / SmolLM2-360M).

Consumes `eos-code-corpus` JSONL shards (`repo-pack`, `ast-fim`, `git-edits`)
and trains with:
  - PyTorch bfloat16 + FlashAttention-2 (with SDPA fallback)
  - Gradient checkpointing
  - Chunked Cross-Entropy (or Liger fused linear CE when --use-liger is enabled)
  - Optional group-128 q4 weight QAT (STE)
  - Optional simulated TurboQuant q4 KV-cache noise (STE orthogonal rotation + q4)
  - Resumable Drive/local checkpoints
  - HF safetensors + tokenizer.json export directly ingestible by `eos import-lm`
"""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

try:
    from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

    HAS_LIGER = True
except ImportError:
    HAS_LIGER = False


SPECIAL_CORPUS_TOKENS = [
    "<|file|>",
    "<|repo_ctx|>",
    "<|fim_prefix|>",
    "<|fim_suffix|>",
    "<|fim_middle|>",
    "<|before|>",
    "<|task|>",
    "<|edit|>",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_corpus_records(paths: list[Path], max_records: int = 0) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for path in paths:
        files = sorted(path.glob("*.jsonl")) if path.is_dir() else [path]
        for fpath in files:
            with fpath.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = str(obj.get("text") or "").strip()
                    if not text:
                        continue
                    prompt = ""
                    if "<|fim_middle|>" in text:
                        prompt = text.split("<|fim_middle|>", 1)[0] + "<|fim_middle|>"
                    elif "<|edit|>" in text:
                        prompt = text.split("<|edit|>", 1)[0] + "<|edit|>"
                    records.append({"text": text, "prompt": prompt})
                    if max_records > 0 and len(records) >= max_records:
                        return records
    return records


class PackedCodeDataset(Dataset):
    """Packs tokenized corpus records into fixed-length causal LM training blocks."""

    def __init__(
        self,
        records: list[dict[str, str]],
        tokenizer: Any,
        seq_len: int,
        mask_prompt: bool,
    ) -> None:
        self.seq_len = seq_len
        self.input_blocks: list[torch.Tensor] = []
        self.label_blocks: list[torch.Tensor] = []

        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        buf_ids: list[int] = []
        buf_labels: list[int] = []

        for rec in records:
            ids = tokenizer.encode(rec["text"], add_special_tokens=False)
            ids.append(eos_id)
            labels = list(ids)
            if mask_prompt and rec["prompt"]:
                prompt_ids = tokenizer.encode(rec["prompt"], add_special_tokens=False)
                mask_n = min(len(prompt_ids), len(labels))
                for i in range(mask_n):
                    labels[i] = -100
            buf_ids.extend(ids)
            buf_labels.extend(labels)

            while len(buf_ids) >= seq_len:
                self.input_blocks.append(torch.tensor(buf_ids[:seq_len], dtype=torch.long))
                self.label_blocks.append(torch.tensor(buf_labels[:seq_len], dtype=torch.long))
                buf_ids = buf_ids[seq_len:]
                buf_labels = buf_labels[seq_len:]

        # Keep trailing partial block if reasonably sized (> 64 tokens) by padding.
        if len(buf_ids) >= 64:
            pad_len = seq_len - len(buf_ids)
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
            self.input_blocks.append(
                torch.tensor(buf_ids + [pad_id] * pad_len, dtype=torch.long)
            )
            self.label_blocks.append(
                torch.tensor(buf_labels + [-100] * pad_len, dtype=torch.long)
            )

    def __len__(self) -> int:
        return len(self.input_blocks)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_blocks[idx], self.label_blocks[idx]


def fake_quant_group128_q4_ste(weight: torch.Tensor, group_size: int = 128) -> torch.Tensor:
    """Symmetric group-128 4-bit STE fake-quantization for linear weights."""
    orig_shape = weight.shape
    flat = weight.reshape(-1)
    rem = flat.numel() % group_size
    if rem != 0:
        flat_padded = F.pad(flat, (0, group_size - rem))
    else:
        flat_padded = flat
    groups = flat_padded.view(-1, group_size)
    max_abs = groups.abs().amax(dim=1, keepdim=True).clamp_min(1e-6)
    scale = max_abs / 7.0
    q = torch.clamp(torch.round(groups / scale), -7.0, 7.0) * scale
    deq = q.reshape(-1)[: flat.numel()].reshape(orig_shape)
    return weight + (deq - weight).detach()


class Group128Q4LinearWrapper(nn.Module):
    """Wraps nn.Linear with group-128 q4 STE weight fake-quantization during forward."""

    def __init__(self, linear: nn.Linear, group_size: int = 128) -> None:
        super().__init__()
        self.linear = linear
        self.group_size = group_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_q = fake_quant_group128_q4_ste(self.linear.weight, self.group_size)
        return F.linear(x, w_q, self.linear.bias)


def apply_group128_q4_weight_qat(model: nn.Module, group_size: int = 128) -> int:
    replaced = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if name.endswith("lm_head"):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, attr, Group128Q4LinearWrapper(module, group_size=group_size))
        replaced += 1
    return replaced


def make_ortho_matrix(dim: int, seed: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mat = torch.randn(dim, dim, generator=gen, dtype=torch.float32)
    q, r = torch.linalg.qr(mat)
    diag = torch.sign(torch.diag(r))
    diag[diag == 0] = 1.0
    return (q * diag.unsqueeze(0)).to(device=device, dtype=dtype)


def apply_turboquant_kv_noise_hooks(
    model: nn.Module, head_dim: int, seed: int = 2026
) -> list[Any]:
    """Attach STE TurboQuant q4 noise hooks on attention k_proj and v_proj outputs."""
    rot_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
    handles: list[Any] = []

    def kv_hook(_mod: nn.Module, _inp: Any, out: torch.Tensor) -> torch.Tensor:
        if not torch.is_grad_enabled() or out.shape[-1] % head_dim != 0:
            return out
        key = (out.device, out.dtype)
        rot = rot_cache.get(key)
        if rot is None:
            rot = make_ortho_matrix(head_dim, seed=seed, device=out.device, dtype=out.dtype)
            rot_cache[key] = rot
        orig_shape = out.shape
        heads = out.view(-1, head_dim)
        norms = heads.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        unit = heads / norms
        z_rot = unit @ rot
        bound = 3.5 / math.sqrt(float(head_dim))
        step = (2.0 * bound) / 15.0  # 4-bit (16 levels -> 15 intervals)
        z_clamped = torch.clamp(z_rot, -bound, bound)
        z_q = torch.round((z_clamped + bound) / step) * step - bound
        z_ste = z_rot + (z_q - z_rot).detach()
        recon = (z_ste @ rot.T) * norms
        return recon.view(orig_shape)

    for name, module in model.named_modules():
        if name.endswith(("k_proj", "v_proj")):
            handles.append(module.register_forward_hook(kv_hook))
    return handles


def chunked_linear_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Computes shifted causal LM cross-entropy in token chunks to bound peak VRAM."""
    shift_hidden = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.shape[-1])
    shift_labels = labels[:, 1:].contiguous().view(-1)

    valid_mask = shift_labels != -100
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return hidden_states.new_zeros((), dtype=torch.float32)

    total_loss = hidden_states.new_zeros((), dtype=torch.float32)
    n_tokens = shift_hidden.shape[0]
    for start in range(0, n_tokens, chunk_tokens):
        end = min(start + chunk_tokens, n_tokens)
        h_chunk = shift_hidden[start:end]
        l_chunk = shift_labels[start:end]
        if (l_chunk != -100).sum().item() == 0:
            continue
        logits = F.linear(h_chunk, lm_head_weight).float()
        loss_sum = F.cross_entropy(logits, l_chunk, ignore_index=-100, reduction="sum")
        total_loss = total_loss + loss_sum

    return total_loss / float(valid_count)


def load_base_model(model_id: str, use_flash_attn: bool) -> Any:
    kwargs: dict[str, Any] = {"torch_dtype": torch.bfloat16}
    if use_flash_attn:
        kwargs["attn_implementation"] = "flash_attention_2"
    try:
        return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    except Exception as exc:
        if use_flash_attn:
            print(
                f"[warn] FlashAttention-2 unavailable ({exc}); falling back to SDPA",
                file=sys.stderr,
            )
            kwargs["attn_implementation"] = "sdpa"
            return AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-model",
        default="Qwen/Qwen2.5-Coder-0.5B",
        help="Base HF causal LM (Qwen/Qwen2.5-Coder-0.5B, Qwen/Qwen3-0.6B, HuggingFaceTB/SmolLM2-360M).",
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        nargs="+",
        required=True,
        help="JSONL files or directories from `eos-code-corpus` (repo-pack, ast-fim, git-edits).",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("midtrain", "sft"), default="midtrain")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--chunk-tokens", type=int, default=512)
    parser.add_argument("--save-every-steps", type=int, default=250)
    parser.add_argument("--mask-prompt", action="store_true")
    parser.add_argument("--use-liger", action="store_true")
    parser.add_argument("--no-flash-attn", action="store_true")
    parser.add_argument("--weight-qat-q4", action="store_true", help="Enable group-128 q4 weight QAT.")
    parser.add_argument("--kv-qat-tq4", action="store_true", help="Enable simulated TurboQuant q4 KV noise.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    added_tokens = tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_CORPUS_TOKENS})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = load_corpus_records(args.corpus, max_records=args.max_records)
    if not records:
        raise SystemExit("no records loaded from --corpus")
    mask_prompt = args.mask_prompt or (args.stage == "sft")
    dataset = PackedCodeDataset(
        records, tokenizer=tokenizer, seq_len=args.seq_len, mask_prompt=mask_prompt
    )
    if len(dataset) == 0:
        raise SystemExit("no packed sequences produced; reduce --seq-len or provide more corpus data")

    model = load_base_model(args.base_model, use_flash_attn=(device.type == "cuda" and not args.no_flash_attn))
    if added_tokens > 0:
        model.resize_token_embeddings(len(tokenizer))
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.to(device)

    if args.weight_qat_q4:
        wrapped = apply_group128_q4_weight_qat(model, group_size=128)
        print(f"[qat] wrapped {wrapped} Linear modules with group-128 q4 STE", file=sys.stderr)

    kv_hooks: list[Any] = []
    if args.kv_qat_tq4:
        head_dim = getattr(
            model.config,
            "head_dim",
            model.config.hidden_size // model.config.num_attention_heads,
        )
        kv_hooks = apply_turboquant_kv_noise_hooks(model, head_dim=head_dim, seed=args.seed)
        print(f"[kv-qat] attached {len(kv_hooks)} TurboQuant q4 KV hooks (head_dim={head_dim})", file=sys.stderr)

    liger_ce = None
    if args.use_liger and HAS_LIGER:
        liger_ce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
        print("[ce] using LigerFusedLinearCrossEntropyLoss", file=sys.stderr)

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=False)
    total_opt_steps = max(1, (len(loader) * args.epochs + args.grad_accum - 1) // args.grad_accum)
    warmup_steps = int(total_opt_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    ckpt_path = args.output_dir / "checkpoint_latest.pt"
    start_epoch = 0
    global_step = 0
    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        print(f"[resume] epoch={start_epoch} global_step={global_step}", file=sys.stderr)

    backbone = model.model if hasattr(model, "model") else model.base_model
    lm_head_weight = model.get_output_embeddings().weight
    use_bf16 = device.type == "cuda"

    def save_checkpoint(ep: int, step_id: int) -> None:
        torch.save(
            {
                "epoch": ep,
                "global_step": step_id,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            ckpt_path,
        )

    model.train()
    for epoch in range(start_epoch, args.epochs):
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, (input_ids, labels) in enumerate(loader):
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = backbone(input_ids=input_ids, use_cache=False)
                hidden = outputs.last_hidden_state
                if liger_ce is not None:
                    shift_h = hidden[:, :-1, :].contiguous().view(-1, hidden.shape[-1])
                    shift_l = labels[:, 1:].contiguous().view(-1)
                    loss = liger_ce(lm_head_weight, shift_h, shift_l)
                else:
                    loss = chunked_linear_cross_entropy(
                        hidden, lm_head_weight, labels, chunk_tokens=args.chunk_tokens
                    )
                scaled_loss = loss / float(args.grad_accum)

            scaled_loss.backward()
            running_loss += float(loss.detach())

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % 10 == 0:
                    avg = running_loss / float(args.grad_accum)
                    running_loss = 0.0
                    print(
                        f"[epoch {epoch+1}/{args.epochs} step {global_step}/{total_opt_steps}] "
                        f"loss={avg:.4f} lr={scheduler.get_last_lr()[0]:.2e}",
                        file=sys.stderr,
                    )
                if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    save_checkpoint(epoch, global_step)

        save_checkpoint(epoch, global_step)

    for h in kv_hooks:
        h.remove()

    # Unwrap QAT wrappers before saving clean HF safetensors for `eos import-lm`.
    if args.weight_qat_q4:
        for name, module in list(model.named_modules()):
            if isinstance(module, Group128Q4LinearWrapper):
                parent_name, _, attr = name.rpartition(".")
                parent = model.get_submodule(parent_name) if parent_name else model
                setattr(parent, attr, module.linear)

    export_dir = args.output_dir / "hf_lm_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(export_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(export_dir))

    st_files = sorted(export_dir.glob("*.safetensors"))
    manifest = {
        "schema": "eos.colab.coder_lm_export.v1",
        "base_model": args.base_model,
        "stage": args.stage,
        "seq_len": args.seq_len,
        "weight_qat_q4": bool(args.weight_qat_q4),
        "kv_qat_tq4": bool(args.kv_qat_tq4),
        "packed_blocks": len(dataset),
        "global_steps": global_step,
        "safetensors_sha256": {p.name: sha256_file(p) for p in st_files},
        "tokenizer_sha256": sha256_file(export_dir / "tokenizer.json")
        if (export_dir / "tokenizer.json").exists()
        else None,
    }
    (export_dir / "eos_import_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[export] saved HF safetensors + tokenizer.json -> {export_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
