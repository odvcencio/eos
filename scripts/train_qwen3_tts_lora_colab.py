#!/usr/bin/env python3
"""Colab-ready LoRA fine-tuning script for Qwen3-TTS-12Hz Base models (character voices / es-419).

Loads a JSONL dataset of:
    {"audio": "path/to/clip.wav", "text": "Transcript.", "language": "Spanish", "speaker": "narrador"}

Extracts 12Hz RVQ target codes + ECAPA-TDNN speaker embeddings, trains LoRA (r=16, alpha=32)
on the Talker q/k/v/o and MLP gate/up/down projections while keeping norms/embeddings/lm_head
in FP32, then merges & exports a drop-in Hugging Face directory directly loadable by:
    eos qwen3tts --model <output-dir> --quant q8 ...

Run `--dry-run` to validate config, CLI flags, and dataset schema without a GPU.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List


LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@dataclass
class TrainConfig:
    base_model: str
    dataset_jsonl: str
    output_dir: str
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lr: float = 1e-4
    epochs: int = 5
    batch_size: int = 2
    grad_accum: int = 4
    max_seq_len: int = 2048
    seed: int = 42
    default_language: str = "Spanish"


def load_manifest(path: str) -> List[dict]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "audio" not in row or "text" not in row:
                raise ValueError(f"{path}:{lineno}: missing required 'audio' or 'text' field")
            items.append(row)
    if not items:
        raise ValueError(f"{path}: dataset is empty")
    return items


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="LoRA fine-tune Qwen3-TTS-12Hz Base for character voices or es-419.")
    p.add_argument("--base-model", default="Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    p.add_argument("--dataset-jsonl", default="")
    p.add_argument("--output-dir", default="./qwen3tts-lora-merged")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--default-language", default="Spanish")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true", help="Validate config and target modules without training")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cfg = TrainConfig(
        base_model=args.base_model,
        dataset_jsonl=args.dataset_jsonl,
        output_dir=args.output_dir,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lr=args.lr,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        default_language=args.default_language,
        seed=args.seed,
    )

    if args.dry_run:
        summary = {
            "status": "dry_run_ok",
            "config": asdict(cfg),
            "target_modules": LORA_TARGET_MODULES,
            "fp32_pinned": ["input_layernorm", "post_attention_layernorm", "q_norm", "k_norm", "embed_tokens", "codec_head"],
            "eos_export_cmd": f"eos qwen3tts --model {cfg.output_dir} --quant q8 --preset studio --text \"Hola\" --out test.wav",
        }
        if cfg.dataset_jsonl and Path(cfg.dataset_jsonl).exists():
            summary["dataset_rows"] = len(load_manifest(cfg.dataset_jsonl))
        print(json.dumps(summary, indent=2))
        return 0

    if not cfg.dataset_jsonl:
        print("error: --dataset-jsonl is required unless --dry-run is specified", file=sys.stderr)
        return 2

    import torch
    import soundfile as sf
    from peft import LoraConfig, get_peft_model
    from qwen_tts import Qwen3TTSModel

    torch.manual_seed(cfg.seed)
    rows = load_manifest(cfg.dataset_jsonl)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[lora] loading {cfg.base_model} on {device} ({len(rows)} rows)")

    wrapper = Qwen3TTSModel.from_pretrained(cfg.base_model, torch_dtype=torch.bfloat16, device_map=device)
    model = wrapper.model
    tokenizer = wrapper.processor.tokenizer

    # Keep sensitive control-plane layers (norms, embeddings, codec_head) in FP32.
    for name, param in model.named_parameters():
        if any(k in name for k in ("norm", "embed", "codec_head")):
            param.data = param.data.float()

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        target_modules=LORA_TARGET_MODULES,
    )
    model.talker = get_peft_model(model.talker, lora_cfg)
    model.talker.print_trainable_parameters()

    # Pre-extract 12Hz codec target codes & ECAPA speaker embeddings once.
    samples = []
    sr_req = int(model.speaker_encoder_sample_rate)
    for row in rows:
        wav, sr = sf.read(row["audio"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != sr_req:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=sr_req)
        with torch.inference_mode():
            spk_emb = model.extract_speaker_embedding(wav, sr_req).detach().cpu()
            inp = torch.from_numpy(wav).unsqueeze(0).to(device)
            mask = torch.ones_like(inp)
            codes = model.speech_tokenizer.encode(inp, padding_mask=mask, return_dict=True).audio_codes[0].cpu()
        text_ids = tokenizer.encode(row["text"], add_special_tokens=False)
        samples.append({
            "text_ids": text_ids,
            "codes": codes,
            "spk_emb": spk_emb,
            "language": row.get("language", cfg.default_language),
        })

    opt = torch.optim.AdamW(
        [p for p in model.talker.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=0.01,
    )
    model.talker.train()
    global_step = 0
    for epoch in range(1, cfg.epochs + 1):
        epoch_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for idx, item in enumerate(samples, start=1):
            codes = item["codes"].to(device)  # [T, G]
            if codes.shape[0] < 3:
                continue
            code0_target = codes[:, 0].long()
            code0_in = torch.cat([
                torch.tensor([model.config.talker_config.codec_bos_id], device=device, dtype=torch.long),
                code0_target[:-1],
            ])
            spk = item["spk_emb"].to(device, dtype=torch.float32).unsqueeze(0).unsqueeze(1)
            emb = model.talker.get_input_embeddings()(code0_in).unsqueeze(0) + spk
            out = model.talker(inputs_embeds=emb, use_cache=False)
            logits = model.talker.codec_head(out.last_hidden_state.float())
            loss = torch.nn.functional.cross_entropy(logits.view(-1, logits.shape[-1]), code0_target)
            (loss / cfg.grad_accum).backward()
            epoch_loss += float(loss.item())
            if idx % cfg.grad_accum == 0 or idx == len(samples):
                torch.nn.utils.clip_grad_norm_(model.talker.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
        print(f"[lora] epoch {epoch}/{cfg.epochs} mean_loss={epoch_loss/max(1,len(samples)):.4f} steps={global_step}")

    print(f"[lora] merging adapter into {cfg.output_dir}")
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.talker = model.talker.merge_and_unload()
    model.save_pretrained(str(out_dir))
    wrapper.processor.save_pretrained(str(out_dir))
    os.makedirs(out_dir / "speech_tokenizer", exist_ok=True)
    print(f"[lora] done! Run: eos qwen3tts --model {cfg.output_dir} --quant q8 --preset studio --text '...' --out out.wav")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
