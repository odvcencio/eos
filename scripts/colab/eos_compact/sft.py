"""Response-only supervised fine-tuning of the standalone small causal LM."""

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path
import random
import time

import torch

from prepare import OUT
from qa_common import answer_loss, buckets, generate, load_base, q4, read_cases
from tasks import SEED, render


@contextmanager
def q4_weights(model, enabled):
    """Run the forward and backward pass with rounded weights, then update FP32 masters."""
    if not enabled:
        yield
        return
    # parameters() yields the tied embedding/head once. Keep the original
    # Parameter objects so optimizer state and the tie survive the swap.
    saved = []
    try:
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim == 2:
                    saved.append((p, p.detach().clone()))
                    p.copy_(q4(p.bfloat16().float()))
        yield
    finally:
        with torch.no_grad():
            for p, master in saved:
                p.copy_(master)


@torch.inference_mode()
def validate(model, validation):
    model.eval()
    value = {}
    for name, batches in validation.items():
        loss, tokens = 0.0, 0
        for x, y in batches.values():
            n = int(y.ne(-100).sum())
            tokens += n
            loss += answer_loss(model, x, y).item() * n
        value[name] = round(loss / tokens, 5)
    model.train()
    return value


def schedule(groups, tokens, rng):
    batches = []
    for length, (x, y) in groups.items():
        size = max(1, tokens // length)
        order = torch.randperm(len(x), device=x.device)
        batches.extend((length, ids) for ids in order.split(size))
    rng.shuffle(batches)
    return batches


def train(args):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    model, tok = load_base(args.base)
    if not (0 <= args.qat_fraction <= 1) or args.tokens < 512 or args.epochs < 1:
        raise ValueError("invalid schedule")
    sft = read_cases(args.train_file)
    print("instruction sources", Counter(x["kind"] for x in sft))
    dev = [r for r in read_cases("dev") if not r["tags"]]
    if args.extra_dev:
        dev.extend(read_cases(args.extra_dev))
    validation = {
        k: buckets([ex for ex in dev if ex["kind"] == k], tok, (64, 128, 256, 512))
        for k in sorted({ex["kind"] for ex in dev})
    }
    groups = buckets(sft, tok, (64, 128, 256, 512))
    print("length buckets", {k: len(pair[0]) for k, pair in groups.items()})
    del sft
    optimizer = torch.optim.AdamW(model.parameters(), fused=True, weight_decay=0.03, betas=(0.9, 0.95))
    total = sum(math.ceil(len(b[0]) / (args.tokens // k)) for k, b in groups.items()) * args.epochs
    idx, best = 0, math.inf
    out = Path(args.out)
    with q4_weights(model, args.qat_fraction > 0):
        history = [
            {
                "epoch": 0,
                "dev": validate(model, validation),
                "data": args.train_file,
                "qat_fraction": args.qat_fraction,
            }
        ]
    print(history[0])
    questions = ["Why is the sky blue?", "What is a bicycle?", "What is the capital of France?"]
    for epoch in range(1, args.epochs + 1):
        losses = []
        t0 = time.monotonic()
        for length, sample in schedule(groups, args.tokens, rng):
            x, y = (v[sample] for v in groups[length])
            idx += 1
            t = idx / total
            lr = args.lr * min(1.0, t / 0.05) * (0.08 + 0.92 * 0.5 * (1 + math.cos(t * math.pi)))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with q4_weights(model, t > 1.0 - args.qat_fraction):
                loss = answer_loss(model, x, y)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(loss.detach())
            if idx % 400 == 0:
                print(
                    epoch,
                    idx,
                    total,
                    round(torch.stack(losses[-400:]).mean().item(), 4),
                    int(time.monotonic() - t0),
                )
        with q4_weights(model, args.qat_fraction > 0):
            dev_loss = validate(model, validation)
        dev_mean = sum(dev_loss.values()) / len(dev_loss)
        stats = {
            "epoch": epoch,
            "train": torch.stack(losses).mean().item(),
            "dev": dev_loss,
            "seconds": round(time.monotonic() - t0, 1),
        }
        if not math.isfinite(dev_mean) or not math.isfinite(stats["train"]):
            raise ValueError("non-finite SFT loss")
        if dev_mean < best:
            best = dev_mean
            model.export(out, OUT / "tokenizer.json")
            stats["saved"] = True
        print(stats)
        history.append(stats)
        (out / "sft.json").write_text(json.dumps(history, indent=2))
        prompts = [render({"question": q, "context": ""}) for q in questions]
        print(list(zip(questions, generate(model, tok, prompts, max_new=32))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="pretrained")
    ap.add_argument("--out", default="instruction")
    ap.add_argument("--train-file", default="instructions")
    ap.add_argument("--extra-dev", help="additional held-out development rows for model selection")
    ap.add_argument("--qat-fraction", type=float, default=0.0)
    ap.add_argument("--lr", type=float, default=0.00019)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=16384)
    train(ap.parse_args())
