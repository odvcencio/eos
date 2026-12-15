"""Paired, task-balanced comparison of two per-query BEIR evaluation files."""

import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    raw = json.loads(path.read_text())
    raw = raw.get("scores", raw)
    return {name: ds["per_query"] for name, ds in raw.items() if isinstance(ds, dict) and "per_query" in ds}


def exclude(data, overlap):
    """Keep the full results intact and remove known training overlaps for a second score."""
    if set(overlap) != set(data):
        raise ValueError("overlap report covers different tasks")
    filtered = {}
    for task, scores in data.items():
        entries = overlap[task]
        ids = entries["exclude_from_clean"]
        blocked = set(ids)
        if (
            len(scores) != entries["queries"]
            or len(ids) != len(blocked)
            or not blocked.issubset(scores)
            or len(blocked) == len(scores)
        ):
            raise ValueError(f"invalid overlap ids on {task}")
        filtered[task] = {key: v for key, v in scores.items() if key not in blocked}
    return filtered


def compare(current, control, n_boot=10000, seed=1042):
    """Resample paired queries independently for each task, then weight tasks equally."""
    datasets = sorted(current)
    if not datasets or set(control) != set(current) or n_boot < 1:
        raise ValueError("expected matching tasks and a positive replicate count")
    rngs = np.random.SeedSequence(seed).spawn(len(datasets))
    scores = []
    refs = []
    deltas = {}
    boot = np.zeros(n_boot)
    for ds, stream in zip(datasets, rngs, strict=True):
        keys = sorted(current[ds])
        if not keys or set(keys) != set(control[ds]):
            raise ValueError(f"different or missing query ids on {ds}")
        data = np.asarray([[arm[ds][q] for q in keys] for arm in [current, control]], dtype=np.float64)
        if not (np.isfinite(data).all() and data.min() >= 0 and data.max() <= 1.000001):
            raise ValueError(f"invalid nDCG on {ds}")
        scores.append(data[0].mean())
        refs.append(data[1].mean())
        d = data[0] - data[1]
        deltas[ds] = float(d.mean())
        rng = np.random.default_rng(stream)
        chunk = max(1, 1_000_000 // len(keys))
        for start in range(0, n_boot, chunk):
            size = min(chunk, n_boot - start)
            idx = rng.integers(0, len(keys), size=(size, len(keys)))
            boot[start : start + size] += d[idx].mean(axis=1)
    return {
        "macro": float(np.mean(scores)),
        "control_macro": float(np.mean(refs)),
        "delta": float(np.mean(list(deltas.values()))),
        "task_deltas": deltas,
        "ci95": np.quantile(boot / len(datasets), [0.025, 0.975]).tolist(),
        "replicates": n_boot,
        "seed": seed,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("current", type=Path)
    ap.add_argument("control", type=Path)
    ap.add_argument("--overlap", type=Path, help="also report a comparison after exact overlap exclusions")
    args = ap.parse_args()
    current, control = read(args.current), read(args.control)
    result = {"all": compare(current, control)}
    if args.overlap:
        overlap = json.loads(args.overlap.read_text())
        result["clean"] = compare(exclude(current, overlap), exclude(control, overlap))
    print(json.dumps(result, indent=2, allow_nan=False))
