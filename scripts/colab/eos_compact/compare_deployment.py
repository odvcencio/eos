"""Compare native CPU decoding with the same prompts in a Colab report."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from check_gates import rows
from evaluate_lm import score
from run import digest


def weights(response):
    active = response["active"]
    by_id = {entry["id"]: entry["weight"] for entry in active}
    if len(active) != len(by_id) or not all(math.isfinite(w) and w > 0 for w in by_id.values()):
        raise ValueError("invalid adapter selection")
    return by_id


def compare(examples, fingerprint, native, simulation):
    if not examples or not fingerprint:
        raise ValueError("empty comparison")
    expected = {str(i) for i in range(len(examples))}
    for report in (native, simulation):
        if report["cases_sha256"] != fingerprint or set(report["outputs"]["auto"]) != expected:
            raise ValueError("mismatched cases or incomplete response set")
    counts = Counter()
    for i, case in enumerate(examples):
        a, b = (report["outputs"]["auto"][str(i)] for report in (native, simulation))
        if not isinstance(a["answer"], str) or not isinstance(b["answer"], str):
            raise ValueError(f"invalid answer for example {i}")
        left, right = weights(a), weights(b)
        hit, ref = (score(case, p["answer"])["exact"] for p in (a, b))
        counts.update(
            n=1,
            changed_answer=int(a["answer"] != b["answer"]),
            changed_ids=int(left.keys() != right.keys()),
            changed_weights=int(left != right),
            native_exact=hit,
            simulated_exact=ref,
            native_only=int(hit and not ref),
            simulated_only=int(ref and not hit),
        )
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "native", "simulation"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    result = compare(
        rows(args.cases),
        digest(args.cases),
        json.loads(args.native.read_bytes()),
        json.loads(args.simulation.read_bytes()),
    )
    print(json.dumps(result))
