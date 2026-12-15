"""Train a retrieval-only BERT with graded negatives and optional vector teachers."""

import argparse
import math
from pathlib import Path
import time

from safetensors.torch import save_file
import torch
from torch import nn
import torch.nn.functional as F

from distill_vectors import load_targets
from encoder import D, restore
from prepare_retrieval import LENGTHS, OUT, SEED
from train_retrieval import blocks, retrieval_loss, score, vector_metrics, write_json

ROOT = OUT / "32768"


def framing(ids):
    """Use the same [CLS] text [SEP] padding as the exported tokenizer."""
    n = ids.shape[1]
    out = F.pad(ids, (1, -(n + 2) % 8 + 1))
    out[:, 0] = 2
    out.scatter_(1, ids.ne(0).sum(1, keepdim=True) + 1, 3)
    return out


def plan(groups, batch, rng):
    # Keep the fraction of rows with a mined negative fixed. This avoids
    # encoding empty negatives and keeps GPU tensor shapes static.
    def shuffled(mask):
        v = mask.nonzero().flatten()
        return v[torch.randperm(len(v), device=v.device, generator=rng)]

    hard = shuffled(groups[:, 2] != 0)
    other = shuffled(groups[:, 2] == 0)
    k = round(batch * len(hard) / len(groups))
    if not 0 < k < batch:
        raise ValueError("both pairs and triples required")
    count = min(len(hard) // k, len(other) // (batch - k))
    if count < 1:
        raise ValueError("need a full batch")
    order = torch.cat(
        [hard[: count * k].view(count, k), other[: count * (batch - k)].view(count, batch - k)], 1
    )
    return order, k


def features(net, rows, nneg, bits):
    q, p, n = rows.split(LENGTHS, 1)
    docs = torch.cat((p, n[:nneg]), 0)
    with torch.autocast("cuda", torch.bfloat16):
        query = net(framing(q), bits)
        encoded = net(framing(docs), bits)
    pos, neg = encoded.split([len(p), nneg], 0)
    return query, pos, F.pad(neg, (0, 0, 0, len(q) - nneg))


def knowledge(student, teacher, groups, projection):
    """Match similarity distributions and a training-only projection."""
    b = len(groups)
    target = teacher.float()
    qid, pid, nid = groups.T
    collisions = (qid[:, None] == qid) | (pid[:, None] == pid)
    collisions.fill_diagonal_(False)
    pair_valid = (nid != 0) & (pid != nid) & (qid != nid)

    def logits(parts):
        q, p, n = parts
        inbatch = (q @ p.T).masked_fill(collisions, -1.0e3)
        hard = (q * n).sum(-1).masked_fill(~pair_valid, -1.0e3)
        return torch.cat([inbatch, hard[:, None]], 1)

    gold = F.softmax(logits(target.unbind(1)) / 0.055, dim=1)
    dist = F.kl_div(F.log_softmax(logits(student) / 0.055, dim=1), gold, reduction="batchmean")
    pred = F.normalize(projection(torch.stack(student, 1)), dim=-1)
    valid = torch.ones((b, 3), device=qid.device, dtype=torch.bool)
    valid[:, 2] = pair_valid
    alignment = ((1.0 - (pred * target).sum(-1)) * valid).sum() / valid.sum()
    return 0.30 * dist + 1.35 * alignment


@torch.inference_mode()
def validate(net, dev, bits):
    net.eval()
    rows, groups, margins = dev
    vectors = []
    for part in rows.split(256):
        vectors.append(features(net, part, len(part), bits))
    z = [torch.cat(parts) for parts in zip(*vectors)]
    out = {}
    for width in (128, 256):
        prefix = [F.normalize(v[:, :width]) for v in z]
        out[width] = vector_metrics(*prefix, groups, margins)
    net.train()
    return out


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Run this training job on Colab")
    if (
        not 0 <= args.qat_fraction <= 1
        or min(args.epochs, args.warm_epochs) < 0
        or args.epochs + args.warm_epochs == 0
    ):
        raise ValueError("invalid training schedule")
    torch.manual_seed(SEED)
    gen = torch.Generator(device="cuda").manual_seed(SEED + 4)
    torch.set_float32_matmul_precision("high")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    net = restore(Path(args.model)).train()
    print("parameters", sum(p.numel() for p in net.parameters()))
    dev = blocks(ROOT, "dev")
    data = blocks(ROOT, "train")
    cache = load_targets(args.full_cache) if args.warm_epochs else None
    projection = nn.Linear(D, 512, bias=False, device="cuda")
    opt = torch.optim.AdamW(
        [
            {"params": net.parameters(), "lr": args.lr, "weight_decay": 0.015},
            {"params": projection.parameters(), "lr": args.lr * 5, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.98),
        fused=True,
    )
    run = features if args.eager else torch.compile(features, dynamic=False)
    report = {"settings": vars(args), "history": []}
    best = -math.inf
    for warm, epochs in [(True, args.warm_epochs), (False, args.epochs)]:
        if not epochs:
            continue
        phase = "vector" if warm else "retrieval"
        for epoch in range(1, epochs + 1):
            subset = data[1][: len(cache)] if warm else data[1]
            order, nneg = plan(subset, args.batch, gen)
            if args.pilot:
                order = order[: args.pilot]
            n = len(order)
            print(phase, epoch, n, "mined per batch", nneg)
            sums = []
            t0 = time.monotonic()
            for i, idx in enumerate(order):
                t = (i + 1 + (epoch - 1) * n) / (epochs * n)
                peak = args.lr * (1.15 if warm else 1.0)
                lr = peak * min(1.0, t / 0.065) * (0.12 + 0.88 * 0.5 * (1 + math.cos(math.pi * t)))
                opt.param_groups[0]["lr"] = lr
                opt.param_groups[1]["lr"] = 5 * lr
                bits = 4 if (not warm or args.epochs == 0) and t > 1.0 - args.qat_fraction else 0
                rows, groups, margins = (v[idx] for v in data)
                opt.zero_grad(set_to_none=True)
                vec = run(net, rows, nneg, bits)
                loss = retrieval_loss(
                    vec, groups, margins, True, tau=0.035, widths=(128, 256), weights=(0.20, 0.80)
                )
                if warm:
                    loss = args.supervised * loss + knowledge(vec, cache[idx], groups, projection)
                    if args.full_cache:
                        # Preserve teacher relationships among non-paired documents.
                        q, p = vec[:2]
                        tq, tp = cache[idx, :2].float().unbind(1)
                        a, b = groups[:, :2].T
                        skip = (a[:, None] == a) | (b[:, None] == b)
                        logits = (q @ p.T / 0.06).masked_fill(skip, -1e4)
                        ref = (tq @ tp.T / 0.06).masked_fill(skip, -1e4)
                        loss = loss + 0.45 * F.kl_div(
                            F.log_softmax(logits, dim=1), F.softmax(ref, dim=1), reduction="batchmean"
                        )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sums.append(loss.detach())
                if i in (0, 49) or (i + 1) % 500 == 0:
                    mean = torch.stack(sums[-500:]).mean().item()
                    if not math.isfinite(mean):
                        raise FloatingPointError(phase)
                    print(
                        phase,
                        epoch,
                        i + 1,
                        round(mean, 5),
                        bits,
                        "pairs/sec",
                        round((i + 1) * args.batch / (time.monotonic() - t0)),
                        "peak_mib",
                        int(torch.cuda.max_memory_allocated() / 2**20),
                    )
            avg = torch.stack(sums).mean().item()
            if not math.isfinite(avg):
                raise FloatingPointError("nonfinite loss")
            measured = validate(net, dev, 4)
            record = {
                "phase": phase,
                "epoch": epoch,
                "loss": avg,
                "pairs": n * args.batch,
                "dev_q4": measured,
                "seconds": round(time.monotonic() - t0, 2),
            }
            objective = 0.8 * score(measured[256]) + 0.2 * score(measured[128])
            if objective > best:
                best = objective
                save_file(net.state_dict(), out / "encoder.safetensors")
                net.export(out / "hf", ROOT / "vocab.txt")
                record["saved"] = True
            print(record)
            report["history"].append(record)
            write_json(out / "scores.json", report)
        if warm:
            del cache
    selected = restore(out / "encoder.safetensors")
    report["dev_fp"] = validate(selected, dev, 0)
    report["dev_q8"] = validate(selected, dev, 8)
    write_json(out / "scores.json", report)
    print("finished", out, report["dev_fp"], report["dev_q8"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="masked/encoder.safetensors")
    ap.add_argument("--out", default="context")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--warm-epochs", type=int, default=2)
    ap.add_argument("--full-cache", action="store_true")
    ap.add_argument("--supervised", type=float, default=0.75)
    ap.add_argument("--batch", type=int, default=320)
    ap.add_argument("--lr", type=float, default=0.00021)
    ap.add_argument("--qat-fraction", type=float, default=0.32)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--pilot", type=int, default=0)
    train(ap.parse_args())
