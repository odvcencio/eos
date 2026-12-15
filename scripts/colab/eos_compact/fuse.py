"""Compress independently learned lookup tables into one static embedding model."""

import argparse
import math

import numpy as np
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from bench_static import bench
from train_retrieval import (
    LENGTHS,
    OUT,
    SEED,
    blocks,
    export,
    fake_q4,
    pooled,
    score,
    sha,
    validate,
    write_json,
)

DIMS = (64, 128, 256, 512)
DEFAULT = ["vectors", "inkling-vectors", "qwen4-vectors"]


def concatenate(tables):
    """A bag of words maps linearly into each independently rotated space."""
    if not tables or len({x.shape[0] for x in tables}) != 1:
        raise ValueError("different vocabulary sizes")
    if not all(t.ndim == 2 and t.isfinite().all() and not t[0].any() for t in tables):
        raise ValueError("invalid table or nonzero pad")
    scale = [t.norm(dim=1).square().mean().sqrt() for t in tables]
    if not all(s > 0 for s in scale):
        raise ValueError("empty table")
    return torch.cat([t / s for t, s in zip(tables, scale)], dim=1) / math.sqrt(len(tables))


def moments(table, train):
    # No centering. Centering a pooled sentence and centering its tokens yield
    # different offsets, and a standalone table cannot add a sentence bias.
    unit = F.normalize(table)
    word = unit.T @ unit / len(unit)
    sentence = torch.zeros_like(word)
    for batch in train.split(2048):
        q, p, _ = batch.split(LENGTHS, 1)
        for ids in [q, p]:
            x = F.normalize(pooled(table, ids))
            sentence.addmm_(x.T, x, alpha=0.5 / len(train))
    return {"word": word, "sentence": sentence}


def directions(moment, rank):
    if rank <= 0 or rank > len(moment):
        raise ValueError("rank outside feature dimension")
    eigen, rotation = torch.linalg.eigh(moment)
    eigen = eigen.flip(0)[:rank]
    if eigen[-1] <= 0:
        raise ValueError("not enough nonzero features")
    return eigen, rotation.flip(1)[:, :rank]


def round_table(w):
    raw = fake_q4(w)
    # Compensate for rounding by solving for a scalar per row.
    gain = ((w * raw).sum(1) / raw.square().sum(1).clamp_min(1e-12)).clamp_min(0)
    return raw * gain[:, None]


def rotate(w, steps=4):
    """Alternate scale fitting and an orthogonal Procrustes step.

    The table is stored in the final coordinate system. No rotation matrix is
    needed when embedding a query or document.
    """
    norm = w.norm(dim=1, keepdim=True).clamp_min(1e-9)
    unit = w / norm
    weight = (norm / norm.median()).sqrt().clamp(0.25, 4)
    candidate = w
    for _ in range(steps):
        target = round_table(candidate) / norm
        u, _, vh = torch.linalg.svd((unit * weight).T @ target, full_matrices=False)
        candidate = w @ (u @ vh)
    return candidate


@torch.inference_mode()
def run(args):
    torch.manual_seed(SEED)
    folder = OUT / "32768"
    tables = []
    report = {"sources": {}, "vocab_sha256": sha(folder / "vocab.txt"), "candidates": [], "selected": {}}
    for name in args.sources:
        path = folder / (name + "-512.safetensors")
        report["sources"][name] = sha(path)
        data = load_file(path, device="cuda")
        tables.append(data["w"] * data["scalar"][:, None])
    joint = concatenate(tables)
    train = torch.as_tensor(
        np.load(folder / "train.npy", mmap_mode="c")[:65536], device="cuda", dtype=torch.int32
    )
    dev = blocks(folder, "dev")
    best = {d: -math.inf for d in DIMS}
    for kind, cov in moments(joint, train).items():
        eigen, axes = directions(cov, max(DIMS))
        projected = joint @ axes
        for power in [0.0, 0.25, 0.5]:
            base = projected * (eigen / eigen.mean()).pow(-power)
            for dim in DIMS:
                candidate = rotate(base[:, :dim].contiguous())
                matrix = round_table(candidate)
                metrics = validate(dev, matrix, dim)
                quality = score(metrics)
                row = {"moment": kind, "power": power, "dim": dim, "dev": metrics, "score": quality}
                print(kind, power, dim, round(quality, 5))
                report["candidates"].append(row)
                if quality > best[dim]:
                    best[dim] = quality
                    report["selected"][dim] = row
                    path = folder / f"{args.name}-{dim}.safetensors"
                    save_file({"w": matrix.cpu(), "scalar": torch.ones(len(matrix))}, path)
    write_json(folder / (args.name + "-selection.json"), report)
    keys = [f"{args.name}-{d}" for d in DIMS]
    for name, dim in zip(keys, DIMS):
        z = load_file(folder / (name + ".safetensors"))
        export(folder, name, z["w"], z["scalar"], dim)
    bench(folder, keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=DEFAULT)
    parser.add_argument("--name", default="fused")
    run(parser.parse_args())
