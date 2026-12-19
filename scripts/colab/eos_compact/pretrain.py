"""Causal pretraining on one Colab GPU. Runs in the same directory as prepare.py."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from lm import LlamaModel

SEED = 7302
CTX = 512
BATCH = 64
# Sum to 64. Sample shuffled blocks without replacement within each domain.
MIX = {
    "simple": 6,
    "wiki": 8,
    "edu": 17,
    "cosmo": 16,
    "stories": 6,
    "goo": 6,
    "nq": 1,
    "talk": 3,
    "squad": 1,
}
COOL = {
    "simple": 4,
    "wiki": 5,
    "edu": 10,
    "cosmo": 11,
    "stories": 4,
    "goo": 14,
    "nq": 3,
    "talk": 8,
    "squad": 5,
}


# Fresh shards plus a small rehearsal sample. Each row still has 64 blocks.
EXTEND = {
    "edu1": 14,
    "edu2": 14,
    "cosmo1": 8,
    "cosmo2": 8,
    "wiki1": 5,
    "wiki2": 5,
    "stories1": 3,
    "goo1": 3,
    "simple": 2,
    "squad": 1,
    "talk": 1,
}
EXTEND_COOL = {
    "edu1": 12,
    "edu2": 12,
    "cosmo1": 6,
    "cosmo2": 6,
    "wiki1": 6,
    "wiki2": 6,
    "stories1": 3,
    "goo1": 6,
    "simple": 3,
    "squad": 3,
    "talk": 1,
}


class Blocks:
    """Store fixed length chunks and draw deterministic adjacent token pairs."""

    def __init__(self, path, seed, device="cuda"):
        # CUDA indexing supports signed shorts. Keep the original uint16 bits
        # until after gathering, then widen only the sampled windows.
        data = np.memmap(path, mode="c", dtype="<i2")
        self.words = torch.from_numpy(data).to(device)
        self.count = (len(data) - 1) // CTX
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.pos = self.count
        self.order = None

    def get(self, n):
        if n > self.count:
            raise ValueError("insufficient training blocks")
        if self.pos + n > self.count:
            self.order = torch.randperm(self.count, device=self.words.device, generator=self.rng)
            self.pos = 0
        block = self.order[self.pos : self.pos + n]
        self.pos += n
        windows = self.words.unfold(0, CTX + 1, CTX)
        return windows.index_select(0, block).int().bitwise_and_(0xFFFF)

    def state(self):
        return {"order": self.order, "pos": self.pos, "rng": self.rng.get_state()}

    def resume(self, state):
        self.order = state["order"].to(self.words.device)
        self.pos = state["pos"]
        self.rng.set_state(state["rng"].cpu())


def lr_at(step, total, peak):
    warm = max(1, min(800, total // 20))
    if step < warm:
        return peak * (step + 1) / warm
    # Constant for the first quarter, cosine to 6 percent.
    frac = max(0, (step + 1 - total * 0.25) / (total * 0.75))
    return peak * (0.06 + 0.94 * 0.5 * (1 + math.cos(math.pi * frac)))


def causal_loss(model, batch):
    with torch.autocast("cuda", torch.bfloat16):
        logits = model(batch[:, :-1].contiguous())
        return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].long().flatten())


class _ChunkedHead(torch.autograd.Function):
    """Compute first-order gradients while each full-vocabulary chunk is live."""

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_tokens):
        # Cast the head once. Accumulate its partial gradients in parameter
        # precision, then let autograd add the tied embedding gradient.
        head = weight.to(hidden.dtype).detach().requires_grad_()
        dh = torch.empty_like(hidden)
        dw = torch.zeros_like(weight)
        loss = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, targets.numel(), chunk_tokens):
            rows = slice(start, start + chunk_tokens)
            part = hidden[rows].detach().requires_grad_()
            with torch.enable_grad():
                ce = F.cross_entropy(F.linear(part, head), targets[rows], reduction="sum")
                scaled = ce / targets.numel()
            dx, grad = torch.autograd.grad(scaled, (part, head))
            dh[rows].copy_(dx)
            dw.add_(grad)
            loss.add_(scaled.detach())
        ctx.save_for_backward(dh, dw)
        return loss

    @staticmethod
    def backward(ctx, scale):
        dh, dw = ctx.saved_tensors
        return dh * scale, dw * scale, None, None


def chunked_loss(model, batch, chunk_tokens):
    """Mean next-token loss with bounded logit storage, including validation."""
    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")
    with torch.autocast("cuda", torch.bfloat16, enabled=batch.is_cuda):
        hidden = model(batch[:, :-1].contiguous(), hidden_only=True).flatten(0, 1)
        targets = batch[:, 1:].long().flatten()
        if torch.is_grad_enabled():
            return _ChunkedHead.apply(hidden, model.lm_head.weight, targets, chunk_tokens)
        return sum(
            F.cross_entropy(model.lm_head(h), y, reduction="sum")
            for h, y in zip(hidden.split(chunk_tokens), targets.split(chunk_tokens))
        ) / targets.numel()


def training_loss(model, chunk_tokens, eager):
    if chunk_tokens < 0:
        raise ValueError("loss chunk size must be nonnegative")
    if chunk_tokens:
        # Keep the chunk loop eager so the compiler cannot unroll it or
        # extend the lifetime of the logits. Compile the transformer as usual.
        decoder = model if eager else torch.compile(model, dynamic=False)
        return lambda batch: chunked_loss(decoder, batch, chunk_tokens)
    loss_fn = causal_loss if eager else torch.compile(causal_loss, dynamic=False)
    return lambda batch: loss_fn(model, batch)


@torch.inference_mode()
def validate(model, domains=MIX, chunk_tokens=0):
    from prepare import OUT

    model.eval()
    metrics = {}
    loss_fn = training_loss(model, chunk_tokens, eager=True)
    for name in domains:
        data = np.fromfile(OUT / f"{name}.val", dtype="<u2", count=64 * (CTX + 1))
        blocks = len(data) // (CTX + 1)
        x = torch.from_numpy(data[: blocks * (CTX + 1)].astype(np.int32)).cuda()
        metrics[name] = round(loss_fn(x.view(blocks, -1)).item(), 5)
    model.train()
    return metrics


def train(args):
    from prepare import OUT

    if args.loss_chunk_tokens < 0:
        raise ValueError("loss chunk size must be nonnegative")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a Colab GPU with bf16 support.")
    main, cool = (EXTEND, EXTEND_COOL) if args.extend else (MIX, COOL)
    assert main.keys() == cool.keys() and sum(main.values()) == sum(cool.values()) == BATCH
    dest = Path(args.out or ("extended" if args.extend else "pretrained"))
    run = dest.parent if dest.name == "pretrained" and not args.extend else dest / "training"
    run.mkdir(exist_ok=True, parents=True)
    resume = run / "resume.pt"
    if resume.exists() and not args.resume:
        raise FileExistsError(f"{resume} exists, use --resume or a new --out")
    torch.manual_seed(SEED)
    # The original public manifest was staged without a final line break.
    # Preserve exact tokenizer and shard metadata bytes for resume.
    training_id = hashlib.sha256(
        (OUT / "tokenizer.json").read_bytes()
        + (OUT / "sizes.json").read_bytes()
        + Path("lm_data.json").read_bytes().rstrip(b"\r\n")
    ).hexdigest()
    parent_id = training_id
    if args.extend:
        more = (OUT / "additional.json").read_bytes()
        if (
            json.loads(more)["tokenizer"]
            != hashlib.sha256((OUT / "tokenizer.json").read_bytes()).hexdigest()
        ):
            raise ValueError("new text used a different tokenizer")
        training_id = hashlib.sha256(
            parent_id.encode() + more + Path("additional.json").read_bytes()
        ).hexdigest()
    data = {name: Blocks(OUT / f"{name}.bin", SEED + i) for i, name in enumerate(main)}
    model = LlamaModel().cuda().train()
    print("parameters", sum(p.numel() for p in model.parameters()), "data", training_id)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 0.1},
            {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=True,
    )
    start = prior_tokens = 0
    if args.extend and not args.resume:
        parent = torch.load(args.parent, map_location="cpu", weights_only=True)
        if parent["step"] != parent["steps"] or parent["data"] != parent_id:
            raise ValueError("need a completed first-stage checkpoint for this corpus and tokenizer")
        model.load_state_dict(parent["model"])
        opt.load_state_dict(parent["opt"])
        prior_tokens = parent["step"] * BATCH * CTX
        del parent
    if args.resume:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["data"] != training_id or saved["steps"] != args.steps or saved["lr"] != args.lr:
            raise ValueError("checkpoint data or schedule mismatch")
        if saved.get("loss_chunk_tokens", 0) != args.loss_chunk_tokens:
            raise ValueError("checkpoint loss chunk size mismatch")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        for name, state in saved["sampler"].items():
            data[name].resume(state)
        start = saved["step"]
        prior_tokens = saved.get("prior_tokens", 0)
        del saved
    if start == args.steps:
        # The process may have stopped between the last atomic save and export.
        model.export(dest, OUT / "tokenizer.json")
        print("restored completed checkpoint", start)
        return
    # Fixed batch and context permit one compiled graph. --eager also works.
    loss_fn = training_loss(model, args.loss_chunk_tokens, args.eager)
    trace = run / "pretrain.jsonl"
    domains = tuple(dict.fromkeys([*MIX, *main]))
    if start == 0:
        initial = validate(model, domains, args.loss_chunk_tokens)
        trace.write_text(json.dumps({"step": 0, "validation": initial}) + "\n")
    t0 = time.monotonic()
    last = start
    running = torch.zeros((), device="cuda")
    for step in range(start, args.steps):
        mix = main if step < args.steps * 0.82 else cool
        batch = torch.cat([data[name].get(n) for name, n in mix.items()])
        lr = lr_at(step, args.steps, args.lr)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += loss.detach()
        done = step + 1
        save = done % 2500 == 0 or done == args.steps
        if done in (1, 10, 50, 100) or done % 250 == 0 or save:
            avg = running.item() / (done - last)
            if not math.isfinite(avg) or not math.isfinite(norm.item()):
                raise FloatingPointError(f"failed step {done}")
            record = {
                "step": done,
                "tokens": prior_tokens + done * BATCH * CTX,
                "train_loss": round(avg, 5),
                "lr": round(lr, 8),
                "grad_norm": round(norm.item(), 4),
                "loss_chunk_tokens": args.loss_chunk_tokens,
                "tokens_s": round((done - last) * BATCH * CTX / (time.monotonic() - t0)),
                "peak_mib": int(torch.cuda.max_memory_allocated() / 2**20),
            }
            if save:
                record["validation"] = validate(model, domains, args.loss_chunk_tokens)
                target = run / "checkpoint.partial"
                torch.save(
                    {
                        "step": done,
                        "steps": args.steps,
                        "lr": args.lr,
                        "loss_chunk_tokens": args.loss_chunk_tokens,
                        "prior_tokens": prior_tokens,
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "data": training_id,
                        "sampler": {k: v.state() for k, v in data.items()},
                    },
                    target,
                )
                target.replace(resume)
                model.export(dest, OUT / "tokenizer.json")
            print(json.dumps(record))
            with trace.open("a") as log:
                print(json.dumps(record), file=log)
            running.zero_()
            last, t0 = done, time.monotonic()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--lr", type=float, default=0.0016)
    parser.add_argument("--out")
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--parent", type=Path, default=Path("resume.pt"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument(
        "--loss-chunk-tokens", type=int, default=0,
        help="Compute full-vocabulary loss in chunks of N tokens (0 uses the original loss).",
    )
    train(parser.parse_args())
