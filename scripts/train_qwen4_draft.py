"""Add train-only Qwen4 semantic-copy draft prototypes to an adapter.

Five unit hidden-state centroids are fitted, one for each future field
2..6. The train manifest contains disjoint fit and validation pairs. The
verified training rows alone contribute to the draft. With --include-first
the first field also gets a separate centroid for full answer speculation.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from qwen4_intent_data import FIT_PAIRS
from qwen4_semantic_data import FIELDS, frozen
from train_qwen4_intent import HIDDEN, label
from train_qwen4_semantic import load_teacher_traces


def _unit_vector(values):
    if not isinstance(values, (list, tuple)) or len(values) != HIDDEN:
        raise ValueError("hidden row has width != 2048")
    if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
           for x in values):
        raise ValueError("hidden row contains a non-finite value")
    row = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(row))
    if not math.isfinite(norm) or norm <= 1e-12:
        raise ValueError("hidden row has invalid norm")
    return row / norm


def _check_sequence(seq):
    if not isinstance(seq, (list, tuple)) or len(seq) != len(FIELDS):
        raise ValueError("teacher sequence must contain one row per field in order")
    position = -1
    seed = None
    for idx, row in enumerate(seq):
        if not isinstance(row, dict):
            raise ValueError("teacher row must be an object")
        if "field" in row and row["field"] != FIELDS[idx]:
            raise ValueError("teacher row is in the wrong field order")
        pos = row.get("position")
        if isinstance(pos, bool) or not isinstance(pos, int) or pos <= position:
            raise ValueError("teacher row positions are not strictly increasing")
        if "seed" in row:
            if seed is None:
                seed = row["seed"]
            elif row["seed"] != seed:
                raise ValueError("teacher sequence mixes seeds")
        _unit_vector(row.get("hidden"))
        position = pos


def _centroid(sequences, field_idx):
    units = np.stack([_unit_vector(seq[field_idx]["hidden"]) for seq in sequences])
    centroid = units.mean(axis=0)
    norm = float(np.linalg.norm(centroid))
    if not math.isfinite(norm) or norm <= 1e-12 or not np.isfinite(centroid).all():
        raise ValueError("invalid draft centroid")
    centroid = centroid / norm
    if not np.isfinite(centroid).all():
        raise ValueError("non-finite draft prototype")
    # EOS loads float32. Quantize here so sub-ulp differences between
    # CPU norm implementations do not change the serialized artifact.
    return centroid.astype("<f4").tolist()


def _checked_sequences(sequences):
    sequences = list(sequences)
    if not sequences:
        raise ValueError("no training sequences")
    for seq in sequences:
        _check_sequence(seq)
    return sequences


def fit_first_prototype(sequences):
    """Mean unit field-1 rows, then normalize; identical to fields 2..6."""
    return _centroid(_checked_sequences(sequences), 0)


def fit_prototypes(sequences, include_first=False):
    """Mean unit rows per future field, then normalize each centroid.

    By default fit fields 2..6 only (five prototypes), preserving the
    existing artifact. With include_first, also fit field 1 identically
    and return six prototypes, field 1 first; callers must split them
    so the five-field ``draft`` is written unchanged.
    """
    sequences = _checked_sequences(sequences)
    start = 0 if include_first else 1  # Field 1 is already committed by default.
    prototypes = [_centroid(sequences, field_idx) for field_idx in range(start, len(FIELDS))]
    if len(prototypes) != len(FIELDS) - start:
        raise ValueError(f"expected {len(FIELDS) - start} draft prototypes")
    return prototypes


def train(manifest, adapter_path, trace, output, include_first=False):
    meta, teacher = frozen(manifest)
    if meta.get("split") != "train" or meta.get("task") != "intent-v1":
        raise ValueError("expected a verified intent training manifest")
    sequences = load_teacher_traces(manifest, trace)
    examples = teacher["examples"]
    for i, (ex, seq) in enumerate(zip(examples, sequences, strict=True)):
        if label(ex, seq[0]) != -label(examples[i ^ 1], sequences[i ^ 1][0]):
            raise ValueError("unpaired intent supervision")
    train_sequences = sequences[:2 * FIT_PAIRS]
    validation_sequences = sequences[2 * FIT_PAIRS:]
    if not validation_sequences or len(validation_sequences) % 2:
        raise ValueError("expected disjoint validation pairs")
    draft_all = fit_prototypes(train_sequences, include_first=include_first)
    if include_first:
        draft_first, draft = draft_all[0], draft_all[1:]
    else:
        draft_first, draft = None, draft_all
    summaries = {}
    if include_first:
        cosines_first = [float(np.dot(_unit_vector(seq[0]["hidden"]), draft_first))
                         for seq in validation_sequences]
        summaries[FIELDS[0]] = dict(mean=float(np.mean(cosines_first)), minimum=min(cosines_first))
    for i, field in enumerate(FIELDS[1:]):
        cosines = [float(np.dot(_unit_vector(seq[i+1]["hidden"]), draft[i]))
                   for seq in validation_sequences]
        summaries[field] = dict(mean=float(np.mean(cosines)), minimum=min(cosines))

    adapter = json.loads(adapter_path.read_text())
    if (adapter.get("version") != 2 or adapter.get("hidden") != HIDDEN
            or adapter.get("revision") != sequences[0][0]["revision"] or "draft" in adapter
            or "draft_first" in adapter):
        raise ValueError("incompatible semantic adapter")
    adapter["draft"] = draft
    if include_first:
        adapter["draft_first"] = draft_first
    adapter_text = json.dumps(adapter, allow_nan=False) + "\n"
    metrics = {
        "version": 1,
        "split": "train",
        "revision": sequences[0][0]["revision"],
        "hidden": HIDDEN,
        "draft_fields": FIELDS[1:],
        "draft_entries": len(draft),
        "draft_norms": [float(np.linalg.norm(v)) for v in draft],
        "train_sequences": len(train_sequences),
        "validation_sequences": len(validation_sequences),
        "fit_pairs_train": FIT_PAIRS,
        "trace_sha256": hashlib.sha256(trace.read_bytes()).hexdigest(),
        "adapter_sha256": hashlib.sha256(adapter_path.read_bytes()).hexdigest(),
        "validation_cosines": summaries,
    }
    if include_first:
        metrics["draft_first_field"] = FIELDS[0]
        metrics["draft_first_norm"] = float(np.linalg.norm(draft_first))
    metrics_text = json.dumps(metrics, allow_nan=False, indent=2) + "\n"

    output.mkdir(parents=True, exist_ok=False)
    (output / "adapter.json").write_text(adapter_text)
    (output / "metrics.json").write_text(metrics_text)
    print(metrics, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-first", action="store_true",
                        help="also fit and store the field 1 draft_first centroid (train split only)")
    args = parser.parse_args()
    train(args.manifest, args.adapter, args.trace, args.output, include_first=args.include_first)
