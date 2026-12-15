"""Calibrate a scoped evidence head from paired validation instructions only.

Keep the two decisions separate. A scope change only affects comparisons.
The bias applies to conventional requests and never to a signed comparison.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from probe_qwen4_scope import IntentProjection
from qwen4_intent_data import INTENTS
from qwen4_scope_data import examples
from train_qwen4_intent import checked_pairs


def validation_features(projection, pairs):
    def collect(texts):
        rows = [projection.features(t) for t in texts]
        if not rows or len(rows) % 2 or None in rows:
            raise ValueError("expected nonempty pairs within the inference limits")
        features = np.asarray(rows, dtype=np.float64).T
        if not np.isfinite(features).all():
            raise ValueError("nonfinite validation feature")
        return features

    def originals(group):
        return collect("Follow the chain for " + text for pair in group for text in pair)

    return dict(
        protected=originals(INTENTS["validation"] + INTENTS["dev"]),
        single=originals(pairs),
        contrast=collect(" ".join(ws) for ws, labels in examples(pairs, validation=True)
                         if 2 in labels),
    )


def evaluate(features, bias, min_mass, min_peak):
    base, scoped, mass, peak = features
    active = (mass >= min_mass) & (peak >= min_peak)
    scores = np.where(active, scoped, base + bias)
    margin = scores.reshape(-1, 2) * [1, -1]
    return dict(total=len(scores), correct=int((margin > 0).sum()),
                both=int((margin > 0).all(1).sum()), activated=int(active.sum()),
                balanced_margin=float(np.tanh(margin).mean(0).min()))


def quality(record):
    singles, contrasts = record["single"], record["contrast"]
    both = [2 * r["both"] / r["total"] for r in (singles, contrasts)]
    accuracies = [r["correct"] / r["total"] for r in (singles, contrasts)]
    return (record["protected"]["correct"], min(both), min(accuracies),
            sum(both), sum(accuracies), -singles["activated"],
            min(singles["balanced_margin"], contrasts["balanced_margin"]),
            -abs(record["offset"]), record["min_mass"], record["min_peak"])


def calibrate(features, base_bias):
    if not np.isfinite(base_bias) or abs(base_bias) > 1e4:
        raise ValueError("invalid base bias")

    def candidate(offset, mass, peak):
        bias = base_bias + offset
        metrics = {k: evaluate(x, bias, mass, peak) for k, x in features.items()}
        return dict(offset=offset, bias=bias, min_mass=mass, min_peak=peak, **metrics)

    # Never enable unconditional signed scoring, even on a small validation set.
    grid = (candidate(i / 4, mass, peak)
            for i in range(-4, 7) if abs(base_bias + i / 4) <= 1e4
            for mass in (0., .05, .10, .15, .20, .25)
            for peak in (0., .25, .50, .80, .95) if mass or peak)
    return max(grid, key=quality)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("adapter", "model-dir", "validation", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    head = json.loads(args.adapter.read_text())
    projection = IntentProjection(head, args.model_dir)
    if not projection.scope or not 0 < projection.gain <= 8:
        raise ValueError("expected a trained scoped projection with positive gain")
    pairs = checked_pairs(args.validation, [])
    record = calibrate(validation_features(projection, pairs), projection.bias)
    intent = head["intent"]
    intent["bias"] = record["bias"]
    intent["scope"].update(min_mass=record["min_mass"], min_peak=record["min_peak"])
    metrics = dict(revision=head["revision"], selected=record,
                   inputs={name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for name, path in (("adapter", args.adapter),
                                              ("validation", args.validation))})
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "adapter.json").write_text(json.dumps(head, allow_nan=False) + "\n")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
