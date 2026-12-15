"""Calibrate copy versus abstain using verified development queries only."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from train_qwen4_semantic import load_teacher_traces


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def unit(x):
    norm = math.sqrt(dot(x, x))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("invalid calibration vector")
    return [v / norm for v in x]


def calibrate(adapter, rows):
    """Center the worst copy and no-link margins along the mean query.

    Every candidate has exactly one kind. Adding the same vector to all
    kind weights shifts all candidate logits equally relative to the null
    logit (zero). It preserves their ranking and leaves the Go format intact.
    """
    if not rows or adapter["version"] != 2 or adapter["query"]:
        raise ValueError("expected semantic adapter and development states")
    weights = dict(zip(adapter["keys"], adapter["w"], strict=True))
    if len(weights) != len(adapter["keys"]):
        raise ValueError("duplicate keys")
    queries = [unit(r["hidden"]) for r in rows]
    axis = unit([sum(column) for column in zip(*queries, strict=True)])
    lower, upper = -math.inf, math.inf
    for row, query in zip(rows, queries, strict=True):
        if row["revision"] != adapter["revision"] or len(query) != adapter["hidden"]:
            raise ValueError("incompatible base model")
        factor = dot(axis, query)
        if factor <= 1e-6:
            raise ValueError("inconsistent query direction")
        scores = {key: dot(w, query) for key, w in weights.items()}
        detached = []
        for group in row["groups"]:
            keys = group["keys"]
            kinds = [k for k in keys if k.startswith("kind/")]
            if len(kinds) != 1 or kinds[0] not in scores:
                raise ValueError("expected a single known type per span")
            detached.append(math.log(group["count"]) + sum(
                scores.get(k, 0) for k in keys if not k.startswith(("link/", "self/"))))
        gold = sum(scores.get(k, 0) for k in row["groups"][row["positive"]]["keys"])
        peak = max(detached)
        total = peak + math.log(sum(math.exp(s - peak) for s in detached))
        lower = max(lower, -gold / factor)
        upper = min(upper, -total / factor)
    if not lower < upper or not math.isfinite(lower + upper):
        raise ValueError("cannot separate all development controls")
    coefficient = (lower + upper) / 2
    matrix = [[x + coefficient*z for x, z in zip(w, axis, strict=True)]
              if key.startswith("kind/") else w for key, w in weights.items()]
    return dict(adapter, w=matrix), dict(lower=lower, upper=upper, coefficient=coefficient,
                                       examples=len(rows))


def run(manifest, trace, adapter, output):
    sequences = load_teacher_traces(manifest, trace, calibration=True)
    weights, report = calibrate(json.loads(adapter.read_text()), [r for seq in sequences for r in seq])
    report["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in (manifest, trace, adapter)}
    output.mkdir()
    for name, obj in (("adapter", weights), ("calibration", report)):
        (output / f"{name}.json").write_text(json.dumps(obj, allow_nan=False))
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "trace", "adapter", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
