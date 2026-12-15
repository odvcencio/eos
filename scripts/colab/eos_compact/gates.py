"""Fit pluggable logistic probes on the decoder's own BPE unigrams and bigrams."""

from collections import Counter
import json
import math
import random

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression
from tokenizers import Tokenizer

from prepare import OUT
from records import structured
from qa_common import read_cases
from tasks import QA, SEED, SPECIALISTS


def features(ids):
    # Both halves are one-based so that the preceding token can be absent.
    keys = {t + 1 for t in ids}
    keys.update(((p + 1) << 32) | (t + 1) for p, t in zip(ids, ids[1:]))
    return sorted(keys)


def encode(tok, examples):
    for start in range(0, len(examples), 2048):
        texts = [" " + x["question"].strip().lower() for x in examples[start : start + 2048]]
        for enc in tok.encode_batch_fast(texts):
            yield features(enc.ids)


def design(examples, vocab):
    indptr = [0]
    cols = []
    for ex in examples:
        cols.extend(vocab[f] for f in ex if f in vocab)
        indptr.append(len(cols))
    return csr_matrix((np.ones(len(cols)), cols, indptr), shape=(len(examples), len(vocab)))


def threshold(scores, truth):
    # Calibrate each plug-in separately. Break ties toward a conservative cutoff.
    def f1(t):
        pred = scores >= t
        tp = np.sum(pred & truth)
        return 2 * tp / max(1, pred.sum() + truth.sum())

    return float(max(np.linspace(0.5, 0.93, 44), key=lambda t: (f1(t), t)))


def predict(gates, codes, context=""):
    # Some training probes carry only a presence flag. They cannot establish record structure.
    has_context = bool(context.strip() if isinstance(context, str) else context)
    result, active = {}, []
    for name, g in gates.items():
        weights = {r["feature"]: r["weight"] for r in g["weights"]}
        z = g["bias"] + sum(weights.get(k, 0.0) for k in codes)
        p = 1.0 / (1 + math.exp(-max(-700.0, z)))
        result[name] = p
        if p >= g["threshold"] and (has_context or not g.get("requires_context", False)):
            if g.get("requires_records") and (not isinstance(context, str) or not structured(context)):
                continue
            active.append((name, p))
    active.sort(key=lambda r: (-r[1], r[0]))
    total = sum(p for _, p in active[:2])
    return result, {k: p / total for k, p in active[:2]}


def train():
    rng = random.Random(SEED)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    singles = read_cases("specialists")
    negatives = []
    for line in (QA / "instructions.jsonl").open():
        if rng.random() < 0.09:
            negatives.append(json.loads(line))
    # Include ordinary questions with a shared word but a different intent.
    for text in [
        "What is working capital?",
        "How should I order my notes?",
        "What is the minimum age here?",
        "What is a national capital?",
        "What is the biggest city by population?",
        "What does that symbol mean?",
        "What is a chemical reaction?",
        "What are the elements of a story?",
        "What is a proton?",
        "What is this number?",
        "Describe the periodic table.",
        "What's the maximum capacity?",
        "What is the capital gain?",
    ]:
        negatives.extend([{"tags": [], "question": text}] * 25)
    examples = singles + negatives
    train_features = list(encode(tok, examples))
    counts = Counter(k for row in train_features for k in row)
    keys = sorted(k for k in counts if counts[k] >= 6)
    vocab = {k: i for i, k in enumerate(keys)}
    train_x = design(train_features, vocab)
    dev = read_cases("dev")
    dev_features = list(encode(tok, dev))
    dev_x = design(dev_features, vocab)
    gates = {}
    for name in SPECIALISTS:
        labels = np.array([name in ex["tags"] for ex in examples], dtype=bool)
        clf = LogisticRegression(
            C=1.5,
            penalty="l1",
            solver="liblinear",
            class_weight="balanced",
            random_state=SEED,
            max_iter=500,
        )
        clf.fit(train_x, labels)
        probabilities = clf.predict_proba(dev_x)[:, 1]
        gold = np.array([name in ex["tags"] for ex in dev])
        cut = threshold(probabilities, gold)
        weights = [{"feature": k, "weight": float(v)} for k, v in zip(keys, clf.coef_[0]) if v]
        gates[name] = {"version": 1, "threshold": cut, "bias": float(clf.intercept_[0]), "weights": weights}
        print(
            name,
            len(weights),
            f"threshold={cut:.3f}",
            "positive dev",
            int(gold.sum()),
            "TP",
            int(((probabilities >= cut) & gold).sum()),
            "FP",
            int(((probabilities >= cut) & ~gold).sum()),
        )
    route = [predict(gates, feat) for feat in dev_features]
    print("exact set dev", np.mean([sorted(w) == ex["tags"] for (_, w), ex in zip(route, dev)]))
    (QA / "gates.json").write_text(json.dumps(gates, allow_nan=False))
    (QA / "gate-probes.jsonl").write_text(
        "".join(
            json.dumps({"question": ex["question"], "scores": scores, "active": active}) + "\n"
            for ex, (scores, active) in zip(dev, route)
        )
    )


if __name__ == "__main__":
    train()
