"""Fit small independent token classifiers with partial feature dropout."""

from collections import Counter
import json
import math
from pathlib import Path
import random
import shutil

import numpy as np
from scipy.sparse import vstack
from sklearn.linear_model import LogisticRegression
from tokenizers import Tokenizer

from gates import design, encode, predict
from prepare import OUT
from qa_common import read_cases
from tasks import QA, SEED, SPECIALISTS


def choose_cut(scores, truth):
    if not truth.any() or truth.all():
        raise ValueError("calibration requires positives and negatives")

    def quality(t):
        pred = scores >= t
        tp = (pred & truth).sum()
        return 2 * tp / (pred.sum() + truth.sum()), -abs(t - 0.55)

    return float(max(np.arange(0.10, 0.951, 0.01), key=quality))


def fit_gates(tasks, examples, dev, tok, cap=400, cut_fn=choose_cut):
    train = list(encode(tok, examples))
    counts = Counter(key for row in train for key in row)
    keys = np.array(sorted(key for key in counts if counts[key] >= 5), np.int64)
    vocab = {key: i for i, key in enumerate(keys)}
    full = design(train, vocab)
    validation = list(encode(tok, dev))
    held = design(validation, vocab)
    # Two corrupted copies. Bigram dropout stops a recurring template from
    # eclipsing words that still signal the task in an unfamiliar question.
    rng = np.random.default_rng(SEED)
    matrices = [full]
    for uni, bi in ((0.1, 0.85), (0.25, 0.55)):
        altered = full.copy()
        drop = rng.random(altered.nnz) < np.where(keys[altered.indices] >> 32, bi, uni)
        altered.data[drop] = 0
        altered.eliminate_zeros()
        matrices.append(altered)
    matrix = vstack(matrices, format="csr")
    gates = {}
    for task in tasks:
        y = np.tile([task in ex["tags"] for ex in examples], len(matrices))
        labels = np.array([task in ex["tags"] for ex in dev])
        clf = LogisticRegression(
            C=0.5, solver="liblinear", class_weight="balanced", max_iter=300, random_state=SEED
        )
        clf.fit(matrix, y)
        # Refit on the surviving feature subset before calibrating.
        selected = np.sort(np.argsort(-np.abs(clf.coef_[0]), kind="stable")[:cap])
        clf.fit(matrix[:, selected], y)
        probabilities = clf.predict_proba(held[:, selected])[:, 1]
        threshold = cut_fn(probabilities, labels)
        weights = [
            {"feature": int(k), "weight": float(v)} for k, v in zip(keys[selected], clf.coef_[0]) if v
        ]
        gate = {"version": 1, "threshold": threshold, "bias": float(clf.intercept_[0]), "weights": weights}
        if not weights or not math.isfinite(gate["bias"]):
            raise ValueError("empty or nonfinite gate")
        gates[task] = gate
        print(
            task,
            len(weights),
            "threshold",
            round(threshold, 3),
            "TP",
            int(((probabilities >= threshold) & labels).sum()),
            "FP",
            int(((probabilities >= threshold) & ~labels).sum()),
            "positive dev",
            int(labels.sum()),
        )
    return gates


def report(gates, dev, tok, dest):
    path = dest / "probes"
    path.mkdir(parents=True, exist_ok=True)
    matched = 0
    with (path / "gate-probes.jsonl").open("w") as f:
        for ex, features in zip(dev, encode(tok, dev)):
            has_context = bool(ex.get("context", "").strip())
            scores, active = predict(gates, features, has_context)
            matched += int(sorted(active) == sorted(set(ex["tags"]) & set(gates)))
            print(
                json.dumps(
                    {
                        "question": ex["question"],
                        "scores": scores,
                        "active": active,
                        "has_context": has_context,
                    }
                ),
                file=f,
            )
    print("exact dev", matched, len(dev))
    (path / "gates.json").write_text(json.dumps(gates, allow_nan=False))


def fit(dest, source):
    rng = random.Random(SEED)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    examples = read_cases("specialists")
    for line in (QA / "instructions.jsonl").open():
        if rng.random() < 0.15:
            examples.append(json.loads(line))
    for q in [
        "What is working capital?",
        "What is a capital city?",
        "How many protons are there in a molecule?",
        "What is a chemical element?",
        "Define the term nucleus.",
        "Describe the periodic table.",
        "Which is the biggest animal?",
        "What is the highest mountain?",
        "What does this symbol mean?",
        "What is the minimum age?",
        "How do I order by date?",
        "What are prime numbers?",
    ]:
        examples.extend([{"question": q, "tags": []}] * 16)
    dev = read_cases("dev")
    gates = fit_gates(SPECIALISTS, examples, dev, tok)
    dest.mkdir(parents=True, exist_ok=True)
    report(gates, dev, tok, dest)
    for task, gate in gates.items():
        src = source / task
        target = dest / "adapters" / task
        target.mkdir(parents=True, exist_ok=True)
        for name in ["adapter_config.json", "adapter_model.safetensors"]:
            shutil.copyfile(src / name, target / name)
        spec = json.loads((src / "needle_spec.json").read_text())
        if spec["id"] != task:
            raise ValueError("wrong adapter")
        spec["token_gate"] = gate
        (target / "needle_spec.json").write_text(json.dumps(spec, allow_nan=False))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("robust"))
    parser.add_argument("--source", type=Path, default=Path("adapters"))
    options = parser.parse_args()
    fit(options.out, options.source)
