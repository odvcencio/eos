"""Teacher-checked negatives and constrained row calibration on Colab."""

import argparse
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from portable import decode_planes
from word_prepare import OUT, reference

SEED = 1337


def initial():
    enc = reference()
    return (
        torch.as_tensor(decode_planes(enc.codes), device="cuda"),
        torch.as_tensor(enc.weights, device="cuda", dtype=torch.float32),
    )


def triples(source):
    with np.load(OUT / (source + ".npz")) as raw:
        return {
            k: torch.as_tensor(
                v.astype(np.int32) if k in ("q", "p", "n") else v, device="cuda"
            )
            for k, v in raw.items()
        }


def batch(data, idx):
    return {k: v.index_select(0, idx) for k, v in data.items()}


def bags(rows, table):
    return tuple(
        F.normalize(F.embedding_bag(rows[k], table, mode="sum", padding_idx=0))
        for k in ("q", "p", "n")
    )


def objective(rows, vectors, old):
    q, p, n = vectors
    groups = rows["groups"]
    # Only the passage on the diagonal is used as the positive. Other
    # copies of the same answer are never labeled as in-batch negatives.
    choices = torch.cat([p, n])
    keys = torch.cat([groups[:, 1], groups[:, 2]])
    labels = torch.arange(len(q), device=q.device)
    copies = keys[None, :] == groups[:, 1, None]
    copies[labels, labels] = False
    logits = (q @ choices.T) * 28
    nce = F.cross_entropy(logits.masked_fill(copies, -torch.inf), labels)
    gap = (q * (p - n)).sum(1)
    want = (rows["margin"] * 0.009).clamp(0.035, 0.10)
    pair = F.softplus((want - gap) * 18).mean()
    shift = (
        sum((a - b).square().sum(1).mean() for a, b in zip(old, vectors, strict=True))
        / 3
    )
    return nce + 0.55 * pair + 1.6 * shift


@torch.no_grad()
def validation(vectors, groups=None):
    q, p, n = vectors
    margin = (q * (p - n)).sum(1)
    pref = (margin > 1e-6).float() + 0.5 * (margin.abs() <= 1e-6).float()
    out = dict(accuracy=pref.mean().item(), gap=margin.mean().item())
    if groups is None:
        return out
    doc = torch.cat([p, n])
    ids, inverse = torch.cat([groups[:, 1], groups[:, 2]]).unique(return_inverse=True)
    first = torch.full_like(ids, len(doc)).scatter_reduce_(
        0, inverse, torch.arange(len(doc), device=q.device), reduce="amin"
    )
    unique = doc[first]
    rank = torch.arange(1, 11, device=q.device)
    rr = []
    for v, positive in zip(q.split(512), groups[:, 1].split(512), strict=True):
        hit = ids[(v @ unique.T).topk(10).indices] == positive[:, None]
        rr.append((hit.float() / rank).sum(1))
    out.update(mrr10=torch.cat(rr).mean().item(), documents=len(unique))
    return out


@torch.no_grad()
def dev_scores(dev, nli, table):
    return {
        "marco": validation(bags(dev, table), dev["groups"]),
        "nli": validation(bags(nli, table)),
    }


def grade(metrics):
    return (
        metrics["marco"]["mrr10"]
        + 0.35 * metrics["marco"]["accuracy"]
        + 0.25 * metrics["nli"]["accuracy"]
    )


def write_json(dest, data):
    (OUT / dest).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def fit(source, epochs=2, batch_size=640):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    torch.set_float32_matmul_precision("highest")
    t0 = time.monotonic()
    signs, weights = initial()
    base = signs * weights[:, None]
    log_gain = torch.zeros_like(weights, requires_grad=True)
    opt = torch.optim.Adam([log_gain], lr=0.018, betas=(0.9, 0.99))
    dev, nli = triples("dev"), triples("nli_dev")
    sources = ["hard", "nli", "quora"] if source == "mixed" else [source]
    train = [triples(s) for s in sources]
    report = dict(
        source=source,
        train={k: len(t["q"]) for k, t in zip(sources, train, strict=True)},
        n_dev=len(dev["q"]),
        n_nli_dev=len(nli["q"]),
        seed=SEED,
        batch=batch_size,
        history=[],
    )
    report["baseline"] = dev_scores(dev, nli, base)
    print(source, "base", report["baseline"], flush=True)
    total = sum(len(t["q"]) // batch_size for t in train) * epochs
    best = -math.inf
    step = 0
    for epoch in range(epochs):
        order = []
        for j, t in enumerate(train):
            ids = torch.randperm(len(t["q"]), device="cuda")
            order.extend(
                (j, idx) for idx in ids.split(batch_size) if len(idx) == batch_size
            )
        rng.shuffle(order)
        for i, (j, idx) in enumerate(order, 1):
            rows = batch(train[j], idx)
            with torch.no_grad():
                old = bags(rows, base)
            opt.param_groups[0]["lr"] = (
                0.002 + 0.016 * (1 + math.cos(math.pi * step / total)) / 2
            )
            gain = log_gain.clamp(-1.0, 1.0)
            scales = (weights * gain.exp()).half().float()
            vectors = bags(rows, signs * scales[:, None])
            loss = objective(rows, vectors, old) + 0.025 * gain.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([log_gain], 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            if i not in (len(order) // 2, len(order)):
                continue
            with torch.no_grad():
                w = (weights * log_gain.clamp(-1.0, 1.0).exp()).half().float()
                metrics = dev_scores(dev, nli, signs * w[:, None])
                record = dict(
                    step=step,
                    epoch=epoch + i / len(order),
                    seconds=round(time.monotonic() - t0, 1),
                    rms_gain=log_gain.square().mean().sqrt().item(),
                    grade=grade(metrics),
                    **metrics,
                )
                report["history"].append(record)
                print(
                    source,
                    step,
                    round(record["grade"], 5),
                    round(record["seconds"], 1),
                    metrics,
                    flush=True,
                )
                if record["grade"] > best:
                    best = record["grade"]
                    report["best"] = record
                    np.save(
                        OUT / (source + "-scales.npy"), w.cpu().numpy().astype("<f2")
                    )
                write_json(source + "-training.json", report)
    del train


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="+", choices=("control", "hard", "mixed"))
    for src in parser.parse_args().sources:
        fit(src)
