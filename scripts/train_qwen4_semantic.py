"""Fit a hidden-state copy head over mixed types on verified Qwen4 traces."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from qwen4_semantic_data import FIELDS, frozen


def validate_row(row):
    hidden, groups = row["hidden"], row["groups"]
    if (len(hidden) != 2048 or not all(type(x) in (int, float) and math.isfinite(x) for x in hidden)
            or not 490000 <= row["prompt_tokens"] <= 524288):
        raise ValueError("invalid semantic hidden state or context")
    pos = row["positive"]
    if type(pos) is not int or not 0 <= pos < len(groups) or groups[pos]["count"] != 1:
        raise ValueError("missing or ambiguous source group")
    for g in groups:
        keys = g["keys"]
        if (not keys or any(not isinstance(k, str) or not 0 < len(k) <= 64 for k in keys)
                or len(set(keys)) != len(keys) or type(g["count"]) is not int or g["count"] < 1):
            raise ValueError("invalid semantic group")
    if not any(k.startswith("link/") for k in groups[pos]["keys"]):
        raise ValueError("unaligned teacher chain")


def load_teacher_traces(manifest, trace, *, calibration=False):
    meta, teacher = frozen(manifest)
    expected = "dev" if calibration else "train"
    if meta["split"] != expected:
        raise ValueError(f"expected {expected} split")
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    if len({r["revision"] for r in rows}) != 1 or not rows[0]["revision"]:
        raise ValueError("missing or mixed model revision")
    if len(rows) != len(FIELDS) * len(teacher["examples"]):
        raise ValueError("incomplete training trace")
    sequences = []
    for i, ex in enumerate(teacher["examples"]):
        seq = rows[i * len(FIELDS):(i+1) * len(FIELDS)]
        answer = json.loads(ex["answer"])
        previous = -1
        for row, field, source in zip(seq, FIELDS, ex["sources"], strict=True):
            if (row["seed"] != ex["seed"] or row["value"] != answer[field] or row["source"] != source
                    or row["position"] <= previous or row["prompt_tokens"] != seq[0]["prompt_tokens"]):
                raise ValueError("unverified teacher label, provenance or ordering")
            validate_row(row)
            previous = row["position"]
            row["query"] = []  # The only query input is the native Qwen4 hidden state.
        sequences.append(seq)
    return sequences


def contrastive(rows):
    """When every link disappears, supervise abstention instead of an arbitrary copy."""
    for row in rows:
        yield row
        detached = [dict(g, keys=[k for k in g["keys"] if not k.startswith(("link/", "self/"))])
                    for g in row["groups"]]
        yield dict(row, groups=detached, positive=-1)


def train(manifest, trace, output, device):
    import torch
    from train_qwen4_native import fit_pointer

    torch.manual_seed(0)
    torch.set_num_threads(3)
    sequences = load_teacher_traces(manifest, trace)
    train_rows = [r for seq in sequences[:-8] for r in seq]
    valid_rows = [r for seq in sequences[-8:] for r in seq]
    head, report = fit_pointer(list(contrastive(train_rows)), list(contrastive(valid_rows)), device,
                               epochs=500, shifts=2)
    weights = dict(version=2, revision=train_rows[0]["revision"], hidden=2048, **head)
    if len(head["keys"]) > 4096 or head["query"]:
        raise ValueError("unexpected semantic vocabulary")
    report.update(device=torch.cuda.get_device_name() if device == "cuda" else device,
                  sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), train_sequences=len(sequences)-8,
                  validation_sequences=8, parameters=len(head["keys"])*2048, trace_steps=len(train_rows)+len(valid_rows),
                  conditions=["source", "without_links"])
    print(report, flush=True)
    output.mkdir()
    for name, data in [("adapter", weights), ("metrics", report)]:
        (output / f"{name}.json").write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    train(args.manifest, args.trace, args.output, args.device)
