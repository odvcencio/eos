"""Small English diagnostics, including a known counterexample. No model fitting."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path

from portable import Encoder
from run import digest


def diagnose(embed, triples):
    wins = Counter(wins=0, ties=0, losses=0)
    details = []
    seen = set()

    def vector(text):
        v = [float(x) for x in embed(text)]
        norm = math.hypot(*v)
        if not math.isfinite(norm) or not norm:
            raise ValueError("invalid vector")
        return [x / norm for x in v]

    for q, p, n in triples:
        if not all((q.strip(), p.strip(), n.strip())) or q in seen or p == n:
            raise ValueError("invalid or duplicate contrast")
        seen.add(q)
        a = vector(q)
        pos, neg = [math.fsum(x * y for x, y in zip(a, vector(t), strict=True)) for t in (p, n)]
        delta = pos - neg
        wins["ties" if abs(delta) <= 1e-6 else "wins" if delta > 0 else "losses"] += 1
        details.append({"query": q, "positive": pos, "negative": neg, "margin": delta})
    if not details:
        raise ValueError("empty group")
    return {
        **wins,
        "mean_margin": math.fsum(d["margin"] for d in details) / len(details),
        "details": details,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cases", type=Path, default=Path(__file__).with_name("short_queries.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minilm", action="store_true", help="also run a reference model on Colab")
    ap.add_argument("models", type=Path, nargs="+")
    args = ap.parse_args()
    cases = json.loads(args.cases.read_bytes())
    results = {"cases_sha256": digest(args.cases), "models": {}}

    def report(key, embed, identity):
        values = {name: diagnose(embed, tests) for name, tests in cases.items()}
        results["models"][key] = {"identity": identity, "groups": values}
        print(key, {name: (t["wins"], t["ties"], t["losses"]) for name, t in values.items()})
        args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")

    for p in args.models:
        report(p.name, Encoder(p).embed, digest(p))
    if args.minilm:
        from bench_encoders import frozen_encoder
        from publicref import refs
        import torch

        strings = sorted({t for group in cases.values() for row in group for t in row})
        with torch.inference_mode():
            encode, _ = frozen_encoder("minilm")
            vectors = dict(zip(strings, encode(strings).tolist(), strict=True))
        report("minilm", vectors.__getitem__, refs()["minilm"]["revision"])


if __name__ == "__main__":
    main()
