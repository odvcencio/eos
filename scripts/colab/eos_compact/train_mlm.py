"""Train the encoder on masked words. No causal model or needle dependency."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F

from encoder import D, LIMIT, VOCAB, Encoder, init, norm
from prepare_mlm import ROOT, DEST

SEED, MASKS, BATCH = 904, 48, 128


def mask_batch(raw, continuation, generator=None):
    # Group pieces by the preceding word start. A fixed prediction budget can
    # split the last selected word. Exclude all special and unknown tokens.
    ids = F.pad(raw, (1, 1), value=3)
    ids[:, 0] = 2
    b, n = ids.shape
    word = (~continuation[ids]).long().cumsum(1) - 1

    def noise(shape):
        return torch.rand(shape, device=ids.device, generator=generator)

    scores = noise((b, n)).gather(1, word).masked_fill(ids < 5, -1.0)
    values, selected = scores.topk(MASKS, dim=1, sorted=False)
    original = ids.gather(1, selected)
    targets = original.long().masked_fill(values < 0, -100)
    draw = noise(selected.shape)
    other = torch.randint(5, VOCAB, selected.shape, device=ids.device, dtype=ids.dtype, generator=generator)
    replacements = torch.where(draw < 0.8, 4, torch.where(draw < 0.9, other, original))
    ids.scatter_(1, selected, torch.where(values < 0, original, replacements))
    return ids, selected, targets


class MaskedEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.head = nn.Sequential(nn.Linear(D, D), nn.GELU(), norm())
        self.head.apply(init)
        self.bias = nn.Parameter(torch.zeros(VOCAB))

    def forward(self, ids, selected, targets):
        with torch.autocast("cuda", torch.bfloat16):
            h = self.encoder.hidden(ids)
            chosen = h.gather(1, selected.unsqueeze(-1).expand(-1, -1, D))
            logits = F.linear(self.head(chosen), self.encoder.word.weight, self.bias)
            return F.cross_entropy(logits.flatten(0, 1), targets.flatten())


def data(split):
    src = np.memmap(DEST / f"{split}.bin", mode="c", dtype="<u2")
    n = len(src) // (LIMIT - 2)
    return torch.as_tensor(src[: n * (LIMIT - 2)].reshape(n, -1), dtype=torch.int32, device="cuda")


@torch.inference_mode()
def validate(model, dev, continuation):
    model.eval()
    rng = torch.Generator(device="cuda").manual_seed(172)
    # Draw from the entire validation stream, not just its first domain.
    ids = torch.randperm(len(dev), generator=rng, device="cuda")[: BATCH * 12]
    losses = [model(*mask_batch(dev[idx], continuation, rng)) for idx in ids.split(BATCH)]
    model.train()
    return round(torch.stack(losses).mean().item(), 5)


def schedule(step, n, peak):
    t = step / n
    return (
        peak
        * min(1.0, step / max(1, min(n // 20, 1000)))
        * (0.08 + 0.92 * 0.5 * (1 + math.cos(math.pi * max(0.0, (t - 0.20) / 0.80))))
    )


def train(args):
    torch.manual_seed(SEED)
    vocab = (ROOT / "vocab.txt").read_text().splitlines()
    assert len(vocab) == VOCAB
    continuation = torch.tensor([s.startswith("##") for s in vocab], device="cuda")
    model = MaskedEncoder().cuda()
    # Use only our own supervised static encoder as the lexical initialization.
    if not args.random_init:
        start = load_file(ROOT / "margins-256.safetensors")["w"].cuda()
        with torch.no_grad():
            model.encoder.word.weight[5:].copy_(0.32 * F.normalize(start[5:].float()))
            model.encoder.position.weight.mul_(0.5)
            model.encoder.segment.weight.mul_(0.25)
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 0.05},
            {"params": [p for p in model.parameters() if p.ndim == 1], "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.98),
        fused=True,
    )
    words, dev = data("train"), data("dev")
    if len(words) < BATCH or not len(dev):
        raise ValueError("not enough text")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = sum(p.numel() for p in model.encoder.parameters())
    signature = hashlib.sha256((DEST / "sizes.json").read_bytes()).hexdigest()
    meta = {"data": signature, "steps": args.steps, "lr": args.lr, "random_init": args.random_init}
    print("encoder parameters", params, "blocks", len(words), len(dev), meta)
    step, pos, order = 0, len(words), None
    if args.resume:
        state = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise ValueError("training data or schedule changed")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step, pos, order = state["step"], state["pos"], state["order"].cuda()
        torch.cuda.set_rng_state(state["rng"])
        del state
    forward = model if args.eager else torch.compile(model, dynamic=False)
    t0 = time.monotonic()
    running = []
    with (out / "history.jsonl").open("a" if args.resume else "w") as log:
        for i in range(step + 1, args.steps + 1):
            if pos + BATCH > len(words):
                order = torch.randperm(len(words), device="cuda")
                pos = 0
            batch = words[order[pos : pos + BATCH]]
            pos += BATCH
            rate = schedule(i, args.steps, args.lr)
            opt.param_groups[0]["lr"] = rate
            opt.zero_grad(set_to_none=True)
            loss = forward(*mask_batch(batch, continuation))
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running.append(loss.detach())
            if i in (1, 50) or i % 250 == 0 or i == args.steps:
                avg = torch.stack(running).mean().item()
                if not math.isfinite(avg):
                    raise FloatingPointError(i)
                rec = {
                    "step": i,
                    "tokens": i * BATCH * LIMIT,
                    "train": round(avg, 5),
                    "lr": round(rate, 8),
                    "grad": round(grad.item(), 5),
                    "tokens_s": round(len(running) * BATCH * LIMIT / (time.monotonic() - t0)),
                    "peak_mib": int(torch.cuda.max_memory_allocated() / 2**20),
                }
                if i % 2500 == 0 or i == args.steps:
                    rec["dev"] = validate(model, dev, continuation)
                    torch.save(
                        {
                            "meta": meta,
                            "step": i,
                            "pos": pos,
                            "order": order,
                            "model": model.state_dict(),
                            "opt": opt.state_dict(),
                            "rng": torch.cuda.get_rng_state(),
                        },
                        out / "partial.pt",
                    )
                    (out / "partial.pt").replace(out / "resume.pt")
                    save_file(model.encoder.state_dict(), out / "encoder.safetensors")
                print(json.dumps(rec), file=log, flush=True)
                print(rec)
                running.clear()
                t0 = time.monotonic()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="masked")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=0.0009)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--random-init", action="store_true")
    train(ap.parse_args())
