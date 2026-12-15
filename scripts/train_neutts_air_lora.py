#!/usr/bin/env python3
"""Encode paired speech, train Air LoRA, and export a PEFT adapter for Eos."""

import argparse
import json
from pathlib import Path
import random
import time

from prepare_neutts_air import compile_voice_pack, encode_reference_pcm, prepare_reference_audio, sha256


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def setup_torch(args):
    import torch

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    if args.device == "cuda":
        torch.cuda.set_per_process_memory_fraction(args.cuda_fraction)
    return torch


def prepare(args):
    from transformers import AutoFeatureExtractor, AutoModel, AutoTokenizer

    torch = setup_torch(args)
    spec = json.loads(args.manifest.read_text(encoding="utf-8"))
    reference, samples, audition = spec["reference"], spec["samples"], spec["audition"]
    ids = {s["id"] for s in samples + audition}
    if len(ids) != len(samples) + len(audition) or not audition:
        raise ValueError("training, validation and audition IDs must be distinct")
    if {s["split"] for s in samples} != {"train", "validation"}:
        raise ValueError("provide distinct train and validation samples")
    if {s["origin"] for s in samples} - {"recorded", "synthetic"}:
        raise ValueError("label each sample recorded or synthetic")
    tokenizer = AutoTokenizer.from_pretrained(args.air, local_files_only=True)
    tokenizer_hash = sha256(args.air / "tokenizer.json")
    vocab = tokenizer.get_vocab()
    extractor = AutoFeatureExtractor.from_pretrained(args.encoder, local_files_only=True)
    encoder = AutoModel.from_pretrained(args.encoder, local_files_only=True, dtype=torch.float32).to(args.device).eval()
    if extractor.sampling_rate != 16000 or encoder.config.model_type != "neucodec":
        raise ValueError("expected the NeuCodec encoder with 16 kHz input")

    def encode(row):
        path = args.manifest.parent / row["wav"]
        pcm, audio = prepare_reference_audio(path)
        codes = encode_reference_pcm(encoder, extractor, pcm)
        print(f"Encoded {path.name}  {len(codes)} speech frames", flush=True)
        return codes, {"wav_sha256": sha256(path), **audio}

    ref_codes, ref_info = encode(reference)
    lines = [{k: row[k] for k in ("id", "text", "delivery_text") if k in row} for row in samples + audition]
    pack = compile_voice_pack(tokenizer, tokenizer_hash, spec["voice"], reference["text"], ref_codes, lines)
    by_id = {line["id"]: line for line in pack["lines"]}
    examples = []
    for row in samples:
        codes, audio = encode(row)
        prompt = by_id[row["id"]]["prompt_tokens"]
        target = [vocab[f"<|speech_{code}|>"] for code in codes] + [vocab["<|SPEECH_GENERATION_END|>"]]
        if len(prompt) + len(target) > 2048:
            raise ValueError(f"prompt and target exceed Air context for {row['id']}")
        examples.append({**row, "prompt": prompt, "target": target, **audio})
    pack["lines"] = [by_id[row["id"]] for row in audition]
    args.out.mkdir()
    write_json(args.out / "voice.json", pack)
    write_json(args.out / "examples.json", {
        "tokenizer_sha256": tokenizer_hash, "reference": {**reference, **ref_info}, "examples": examples,
    })


def supervised_loss(head, hidden, targets, chunk_size, *, backward=False):
    """Compute mean full-vocabulary NLL, optionally backpropagating through a frozen head."""
    import torch
    from torch.nn.functional import cross_entropy

    count = targets.numel()
    if chunk_size == 0 or count <= chunk_size:
        loss = cross_entropy(head(hidden).float(), targets)
        if backward:
            loss.backward()
        return loss.detach()

    # Each position still competes against every token, including non-speech
    # tokens. Release its logits before projecting the next group. Backpropagate
    # through the shared decoder graph once, using the assembled hidden gradient.
    if backward:
        grad = torch.empty_like(hidden)
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, count, chunk_size):
        span = slice(start, start + chunk_size)
        part = hidden[span].detach().requires_grad_(backward)
        nll = cross_entropy(head(part).float(), targets[span], reduction="sum")
        total += nll.detach()
        if backward:
            grad[span] = torch.autograd.grad(nll / count, part)[0]
    if backward:
        hidden.backward(grad)
    return total / count


def train(args):
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    torch = setup_torch(args)
    nn, f = torch.nn, torch.nn.functional
    data = json.loads(args.examples.read_text(encoding="utf-8"))
    if data["tokenizer_sha256"] != sha256(args.air / "tokenizer.json"):
        raise ValueError("encoded examples use a different tokenizer")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    use_bf16 = args.base_dtype == "bfloat16" or (
        args.base_dtype == "auto" and args.device == "cuda" and torch.cuda.is_bf16_supported()
    )
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.air, local_files_only=True, dtype=dtype).to(args.device)
    if model.config.model_type != "qwen2":
        raise ValueError("NeuTTS Air requires a Qwen2 base")
    model.requires_grad_(False)
    model.eval()
    model.config.use_cache = False
    scale = args.alpha / args.rank
    depth = len(model.model.layers)
    if args.last_layers < 0 or args.last_layers > depth:
        raise ValueError(f"last-layers must be between 0 and {depth}")
    first_layer = depth - args.last_layers if args.last_layers else 0

    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            self.a = nn.Parameter(torch.empty(args.rank, base.in_features, dtype=torch.float32, device=args.device))
            self.b = nn.Parameter(torch.zeros(base.out_features, args.rank, dtype=torch.float32, device=args.device))
            nn.init.kaiming_uniform_(self.a, a=5**0.5)

        def forward(self, x):
            return self.base(x) + (scale * f.linear(f.linear(x.float(), self.a), self.b)).to(x.dtype)

    rows = data["examples"]
    train_rows = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "validation"]
    recorded = [row for row in validation if row["origin"] == "recorded"]
    if not train_rows or not recorded:
        raise ValueError("need training samples and held-out recorded validation")
    tensors = {}
    for row in rows:
        sequence = row["prompt"] + row["target"]
        if not row["prompt"] or not row["target"] or len(sequence) > 2048:
            raise ValueError(f"invalid supervised sequence {row['id']}")
        tensors[row["id"]] = (
            torch.tensor([sequence[:-1]], dtype=torch.long, device=args.device),
            len(row["prompt"]) - 1,
            torch.tensor(row["target"], dtype=torch.long, device=args.device),
        )

    started = time.monotonic()
    prefix = {}
    if first_layer:
        if len(set(model.config.layer_types[first_layer:])) != 1:
            raise ValueError("cached prefix training requires the same attention type in each adapted layer")

        class PrefixReady(Exception):
            pass

        def capture(_, inputs, kwargs):
            # Preserve the model's causal mask and rotary state at the split.
            prefix[key] = (inputs[0], kwargs)
            raise PrefixReady

        handle = model.model.layers[first_layer].register_forward_pre_hook(capture, with_kwargs=True)
        try:
            with torch.no_grad():
                for key, (ids, _, _) in tensors.items():
                    try:
                        model.model(input_ids=ids, use_cache=False)
                    except PrefixReady:
                        print(f"Cached {first_layer} frozen layers for {key}", flush=True)
        finally:
            handle.remove()
        if prefix.keys() != tensors.keys():
            raise RuntimeError("could not capture the decoder state for every example")
        # The prefix is complete. Release its weights before converting the small tail for CPU work.
        model.model.layers = model.model.layers[first_layer:]
        model.model.embed_tokens = nn.Identity()
        if args.device == "cpu":
            model.model.layers.float()
            model.model.norm.float()
            model.lm_head.float()
            for key, (hidden, kwargs) in prefix.items():
                mask = kwargs["attention_mask"]
                if mask is not None and mask.is_floating_point():
                    kwargs["attention_mask"] = mask.float()
                kwargs["position_embeddings"] = tuple(t.float() for t in kwargs["position_embeddings"])
                prefix[key] = (hidden.float(), kwargs)

    adapters = {}
    modules = ("q_proj", "v_proj")
    for idx, layer in enumerate(model.model.layers, first_layer):
        for module in modules:
            lora = LoRALinear(getattr(layer.self_attn, module))
            setattr(layer.self_attn, module, lora)
            adapters[f"base_model.model.model.layers.{idx}.self_attn.{module}"] = lora
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)

    def loss(row, *, backward=False):
        ids, start, targets = tensors[row["id"]]
        if prefix:
            hidden, kwargs = prefix[row["id"]]
            for layer in model.model.layers:
                hidden = layer(hidden, **kwargs)
            hidden = model.model.norm(hidden)
        else:
            hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        return supervised_loss(model.lm_head, hidden[0, start:], targets, args.loss_chunk_size, backward=backward)

    @torch.inference_mode()
    def evaluate(step):
        losses = {row["id"]: float(loss(row)) for row in rows}
        scores = {split: sum(losses[row["id"]] for row in group) / len(group) for split, group in (
            ("train_nll", train_rows), ("validation_nll", validation), ("recorded_validation_nll", recorded),
        )}
        result = {"step": step, **scores, "examples": losses}
        print(f"Step {step}  train {scores['train_nll']:.4f}  held-out recording {scores['recorded_validation_nll']:.4f}", flush=True)
        return result

    history = [evaluate(0)]
    best, best_step, state = float("inf"), 0, {}
    for step in range(1, args.steps + 1):
        if (step - 1) % len(train_rows) == 0:
            rng.shuffle(train_rows)
        optimizer.zero_grad(set_to_none=True)
        loss(train_rows[(step - 1) % len(train_rows)], backward=True)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            raise RuntimeError(f"non-finite LoRA gradient at step {step}")
        optimizer.step()
        if step % args.eval_every == 0 or step == args.steps:
            check = evaluate(step)
            history.append(check)
            if check["recorded_validation_nll"] < best:
                best, best_step = check["recorded_validation_nll"], step
                state = {f"{name}.{part}.weight": parameter.detach().to("cpu", copy=True).contiguous()
                         for name, layer in adapters.items() for part, parameter in (
                             ("lora_A", layer.a), ("lora_B", layer.b),
                         )}

    args.out.mkdir()
    adapter = args.out / "adapter"
    adapter.mkdir()
    save_file(state, adapter / "adapter_model.safetensors")
    write_json(adapter / "adapter_config.json", {
        "base_model_name_or_path": "neuphonic/neutts-air", "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "r": args.rank, "lora_alpha": args.alpha, "target_modules": list(modules), "bias": "none", "lora_dropout": 0.0,
        **({"layers_to_transform": list(range(first_layer, depth)), "layers_pattern": "layers"} if first_layer else {}),
    })
    write_json(args.out / "training.json", {
        "device": torch.cuda.get_device_name() if args.device == "cuda" else "cpu", "base_dtype": str(dtype),
        "base_tokenizer_sha256": data["tokenizer_sha256"], "examples_sha256": sha256(args.examples),
        "trainable_parameters": sum(p.numel() for p in params), "rank": args.rank, "alpha": args.alpha,
        "loss_chunk_size": args.loss_chunk_size,
        "adapted_layers": list(range(first_layer, depth)), "tail_dtype": str(model.lm_head.weight.dtype),
        "seed": args.seed, "learning_rate": args.lr, "chosen_step": best_step, "steps": args.steps,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
        "training_seconds": time.monotonic() - started, "checkpoints": history,
    })


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    stages = cli.add_subparsers(dest="stage", required=True)
    for stage in (stages.add_parser("prepare"), stages.add_parser("train")):
        stage.add_argument("--air", required=True, type=Path)
        stage.add_argument("--out", required=True, type=Path)
        stage.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        stage.add_argument("--threads", type=int, default=4)
        stage.add_argument("--cuda-fraction", type=float, default=0.45)
    prep, fit = stages.choices["prepare"], stages.choices["train"]
    prep.add_argument("--encoder", required=True, type=Path)
    prep.add_argument("--manifest", required=True, type=Path)
    fit.add_argument("--examples", required=True, type=Path)
    fit.add_argument("--rank", type=int, default=4)
    fit.add_argument("--last-layers", type=int, default=0, help="adapt only the last N layers and cache the frozen prefix")
    fit.add_argument("--loss-chunk-size", type=int, default=0,
                     help="project this many target positions at a time to limit logit memory (0 uses the full sequence)")
    fit.add_argument("--base-dtype", choices=("auto", "bfloat16", "float32"), default="auto")
    fit.add_argument("--alpha", type=int, default=8)
    fit.add_argument("--lr", type=float, default=1.5e-4)
    fit.add_argument("--steps", type=int, default=32)
    fit.add_argument("--eval-every", type=int, default=8)
    fit.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if args.out.exists() or not 0 < args.cuda_fraction <= 1 or args.threads < 1:
        cli.error("use a new output directory, positive thread count and CUDA memory fraction in (0, 1]")
    if args.stage == "prepare":
        prepare(args)
    else:
        if args.loss_chunk_size < 0:
            fit.error("loss chunk size must be non-negative")
        if min(args.rank, args.alpha, args.steps, args.eval_every, args.lr) <= 0:
            fit.error("rank, alpha, steps, evaluation interval and learning rate must be positive")
        train(args)


if __name__ == "__main__":
    main()
