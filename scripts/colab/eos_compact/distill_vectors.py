"""Teach complete passage geometry to the retrieval table. No teacher weights are copied."""

import argparse
import json
import math
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from train_retrieval import (
    LENGTHS,
    OUT,
    SEED,
    SMALL,
    WIDTHS,
    blocks,
    encode_parts,
    export,
    fake_q4,
    gather,
    initial,
    pooled,
    retrieval_loss,
    score,
    validate,
    write_json,
)


def project_targets(vectors, *, device="cuda", fit_size=65536, width=512, batch=8192, host=False):
    """Fit only on training rows. Keep both original caches mapped on the CPU.

    With host storage the accelerator holds only the PCA fit and the current batch.
    """
    count = len(vectors[0])
    if count < fit_size or any(v.shape[:2] != (count, 3) for v in vectors):
        raise ValueError("incompatible teacher caches")

    def part(v, i, j):
        return torch.from_numpy(np.array(v[i:j], copy=True)).to(device)

    means = []
    for v in vectors:
        m = part(v, 0, fit_size)[:, :2].float().mean(0)
        means.append(torch.stack([m[0], m[1], m[1]]))

    def centered(i, j):
        output = []
        active = None
        for v, mean in zip(vectors, means):
            data = part(v, i, j)
            mask = data.abs().sum(2) != 0
            if not mask[:, :2].all() or (active is not None and not torch.equal(active, mask)):
                raise ValueError("empty source or inconsistent negative")
            active = mask
            # Preserve the original cache precision before PCA.
            z = F.normalize(data.float() - mean, dim=-1)
            output.append((z * mask[:, :, None]).half().float())
        return torch.cat(output, dim=-1)

    if host:
        # Exactly the same interleaved (query, positive) rows as the dense fit.
        dim = sum(v.shape[-1] for v in vectors)
        fitting = torch.empty((fit_size, 2, dim), dtype=torch.float32, device=device)
        for i in range(0, fit_size, batch):
            fitting[i : i + batch] = centered(i, min(i + batch, fit_size))[:, :2]
        full = fitting.flatten(0, 1)
        del fitting
    else:
        full = centered(0, fit_size)[:, :2].flatten(0, 1)
    eigen, basis = torch.linalg.eigh(full.T @ full / len(full))
    basis = basis.flip(1)[:, :width] * eigen.flip(0)[:width].clamp_min(1e-7).pow(-0.2)
    del full
    result = torch.empty((count, 3, width), device="cpu" if host else device, dtype=torch.float16)
    for i in range(0, count, batch):
        result[i : i + batch].copy_(F.normalize(centered(i, i + batch) @ basis, dim=-1).half())
    return result


def load_targets(full_cache=False, host=False):
    from cache_vectors import read_cache

    folder = OUT / "full" if full_cache else OUT
    vectors = [read_cache(folder, key) for key in ("minilm", "bge")]
    if full_cache and len(vectors[0]) != json.loads((OUT / "train.json").read_text())["length"]:
        raise ValueError("incomplete training targets")
    return project_targets(vectors, host=host)


def rotate(matrix, scalar, data, targets, widths=WIDTHS):
    # Procrustes alignment within each prefix block preserves all three
    # original cosine similarities at initialization (before quantization).
    v = torch.stack(encode_parts(data[:32768], matrix * scalar[:, None]), 1)
    a = F.normalize(v[:, :2].flatten(0, 1))
    b = targets[:32768, :2].float().flatten(0, 1)
    start = 0
    for end in widths:
        u, _, vh = torch.linalg.svd(a[:, start:end].T @ b[:, start:end])
        matrix[:, start:end] = matrix[:, start:end] @ (u @ vh)
        start = end


def geometry_loss(vecs, targets):
    q, p, _ = [F.normalize(v) for v in vecs]
    target = targets.float()
    wt = target.abs().sum(2) != 0
    align_target = (
        target
        if vecs[0].size(1) == target.size(2)
        else F.normalize(target[:, :, : vecs[0].size(1)], dim=-1)
    )
    cosine_loss = 1.0 - (F.normalize(torch.stack(vecs, 1), dim=-1) * align_target).sum(-1)
    aligned = (cosine_loss * wt).sum() / wt.sum()
    query, doc = target[:, 0], target[:, 1]
    # Match distributions among non-paired documents as well as the correct answer.
    ref = (query @ doc.T).fill_diagonal_(-1e4)
    logits = (q @ p.T).fill_diagonal_(-1e4)
    kd = F.kl_div(
        F.log_softmax(logits / 0.055, dim=1), F.softmax(ref / 0.055, dim=1), reduction="batchmean"
    )
    return aligned, kd


def train(args):
    folder = OUT / str(args.vocab)
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    print("preparing teachers")
    target = load_targets(args.full_cache, args.host_data)
    if args.host_data:
        torch.cuda.empty_cache()
    widths, weights = (SMALL, (0.5, 0.5)) if args.tiny else (WIDTHS, (0.2, 0.3, 0.5))
    data = blocks(folder, "train", args.host_data)
    dev = blocks(folder, "dev")
    if args.random:
        w, scalar = initial(folder)
        tag = "tiny-direct" if args.tiny else "direct"
        w = w[:, : max(widths)].contiguous()
    else:
        prefix = args.init + "-" if args.init else ""
        if args.tiny:
            prefix = "tiny-" + prefix
        initial_values = load_file(folder / (prefix + f"margins-{max(widths)}.safetensors"), device="cuda")
        w, scalar = initial_values["w"], initial_values["scalar"]
        rotate(w, scalar, data[0][:32768].cuda(), target[:32768].cuda(), widths)
        tag = prefix + "vectors"
    if args.full_cache:
        tag = "full-" + tag
    w = torch.nn.Parameter(w)
    opt = torch.optim.AdamW([w], fused=True, weight_decay=0.01)
    gen = torch.Generator(device="cuda").manual_seed(SEED)
    batches = len(target) // 1024
    best = {k: -math.inf for k in widths}
    report = {"settings": vars(args), "selected": {}, "epochs": []}
    for ep in range(1, args.epochs + 1):
        order = torch.randperm(len(target), device="cuda", generator=gen)
        t0 = time.monotonic()
        values = []
        for i in range(batches):
            idx = order[i * 1024 : (i + 1) * 1024]
            rows, groups, margins, teacher = gather((*data, target), idx)
            t = (i + batches * (ep - 1) + 1) / (batches * args.epochs)
            lr = args.lr * min(1.0, t / 0.04) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * t)))
            opt.param_groups[0]["lr"] = lr
            table = (fake_q4(w) if t > 0.8 else w) * scalar[:, None]
            vecs = [pooled(table, x) for x in rows.split(LENGTHS, dim=1)]
            supervised = retrieval_loss(
                vecs, groups, margins, True, tau=0.06 if args.tiny else 0.04, widths=widths, weights=weights
            )
            aligned, kd = geometry_loss(vecs, teacher)
            loss = supervised + 3.0 * aligned + 0.65 * kd
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w], 1.0)
            opt.step()
            values.append(torch.stack([supervised, aligned, kd]).detach())
        stats = {"epoch": ep, "losses": torch.stack(values).mean(0).tolist(), "dev": {}}
        for width in widths:
            v = w.detach()[:, :width].contiguous()
            dev_scores = validate(dev, fake_q4(v) * scalar[:, None], width)
            stats["dev"][width] = dev_scores
            if score(dev_scores) > best[width]:
                best[width] = score(dev_scores)
                report["selected"][width] = ep
                save_file({"w": v.cpu(), "scalar": scalar.cpu()}, folder / f"{tag}-{width}.safetensors")
        stats["seconds"] = round(time.monotonic() - t0, 2)
        print(stats)
        report["epochs"].append(stats)
        write_json(folder / (tag + "-dev.json"), report)
    for width in widths:
        key = f"{tag}-{width}"
        rec = load_file(folder / (key + ".safetensors"))
        export(folder, key, rec["w"], rec["scalar"], width)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full-cache", action="store_true")
    ap.add_argument(
        "--host-data", action="store_true", help="keep training rows and projected teachers in host RAM"
    )
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.00075)
    ap.add_argument("--vocab", type=int, default=32768)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--init", choices=["inkling", "qwen4", "both"])
    source.add_argument("--random", action="store_true")
    train(ap.parse_args())
