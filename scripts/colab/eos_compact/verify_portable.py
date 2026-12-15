"""Compare the Python zipapp with the native Q4 embedder on CPU."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

PROBES = [
    "How do I quickly find similar passages?",
    "electric vehicles and battery charging",
    "naïve façade, café résumé",
    "func main() { fmt.Println(123) }",
    "A long query about model weights, training and inference. " * 90,
    "compact dense retrieval",
    "compact dense retrieval compact dense retrieval",
    "compact dense retrieval",
]


def verify(eos, native, portable):
    native_vectors = []
    for question in PROBES:
        record = json.loads(subprocess.check_output([eos, "embed-static", "--json", native, question]))
        if record["weight_dtype"] != "q4":
            raise ValueError("expected a Q4 export")
        native_vectors.append(record["embedding"])
    raw = subprocess.check_output(
        [sys.executable, portable], text=True, input="\n".join(PROBES) + "\n", encoding="utf-8"
    )
    compact = np.array([json.loads(line) for line in raw.splitlines()])
    baseline = np.array(native_vectors)
    if baseline.shape != compact.shape or not np.isfinite(compact).all():
        raise ValueError("invalid output")
    for table in [baseline, compact]:
        np.testing.assert_allclose(np.linalg.norm(table, axis=1), 1.0, atol=2.0e-6)
        np.testing.assert_array_equal(table[-3], table[-1])
        np.testing.assert_allclose(table[-2], table[-1], atol=1.0e-6)
    error = np.max(np.abs(compact - baseline), axis=1)
    cosine = (baseline * compact).sum(1) / (
        np.linalg.norm(baseline, axis=1) * np.linalg.norm(compact, axis=1)
    )
    if (cosine < 0.99999).any() or (error > 1.0e-4).any():
        raise ValueError(f"different vectors: cosines {cosine}, max errors {error}")
    return {
        "cases": len(PROBES),
        "width": baseline.shape[1],
        "max_abs": error.max().item(),
        "min_cosine": cosine.min().item(),
        "bytes": portable.stat().st_size,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eos", required=True)
    ap.add_argument("native", type=Path)
    ap.add_argument("portable", type=Path)
    args = ap.parse_args()
    print(json.dumps(verify(args.eos, args.native, args.portable), allow_nan=False))
