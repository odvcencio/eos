"""Additional semantic similarity and few-shot classification on frozen vectors."""

import argparse
from collections import Counter, defaultdict

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from word_bench import seen_mask
from word_focus import Enhanced
from word_gain import write_json
from word_prepare import batches, key, similarity
from word_transfer import Reference, MODELS, known_texts

SIMILARITY = tuple(f"sts{i}" for i in range(12, 17))
CLASSIFICATION = ("banking77", "emotion", "tweet_sentiment_extraction")
SEEDS = (135, 180, 221, 265, 315)
SHOTS = 8


def correlation(x, y):
    z = float(spearmanr(x, y).statistic)
    if not np.isfinite(z):
        raise ValueError("bad correlation")
    return z


def sts(family, known, name):
    rows = similarity(name)
    labels = np.asarray([float(r["score"]) for r in rows])
    lines = [r[f] for r in rows for f in ("sentence1", "sentence2")]
    if not np.isfinite(labels).all() or not all(isinstance(t, str) for t in lines):
        raise ValueError("missing gold judgment or text")
    clean = ~seen_mask(known, lines).reshape(-1, 2).any(1)
    scores = {}
    for model, v in family.encode(lines, name).items():
        if len(v) != len(lines) or not torch.isfinite(v).all():
            raise ValueError("bad output")
        value = (v[::2] * v[1::2]).sum(1).cpu().numpy()
        scores[model] = dict(
            spearman=correlation(labels, value),
            clean=correlation(labels[clean], value[clean]),
            cosine=value.tolist(),
        )
    return dict(
        n=len(labels),
        clean_n=int(clean.sum()),
        gold=labels.tolist(),
        clean_mask=clean.tolist(),
        scores=scores,
    )


def read_split(dataset):
    return [
        (text, int(label))
        for b in batches(dataset)
        for text, label in zip(b["text"], b["label"], strict=True)
        if text and text.strip()
    ]


def support(train, test):
    # Hold out the entire test text regardless of label. Keep one row
    # per training text and remove inconsistent labels before sampling.
    blocked = {key(x) for x, y in test}
    unique = {}
    conflict = set()
    for x, y in train:
        k = key(x)
        if k in blocked:
            continue
        if k in unique and unique[k][1] != y:
            conflict.add(k)
        unique.setdefault(k, (x, y))
    pool = defaultdict(list)
    for k, (x, y) in unique.items():
        if k not in conflict:
            pool[y].append(x)
    labels = sorted(pool)
    if not set(labels) == {y for x, y in test} or len(labels) < 2:
        raise ValueError("class mismatch")
    if min(map(len, pool.values())) < SHOTS:
        raise ValueError("incomplete support")
    support = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        support.extend(
            pool[y][i]
            for y in labels
            for i in rng.choice(len(pool[y]), size=SHOTS, replace=False)
        )
    return support, labels, sum(map(len, pool.values()))


def classification(family, known, name):
    train, test = [read_split(name + "_" + s) for s in ("train", "test")]
    examples, labels, eligible = support(train, test)
    queries = [x for x, y in test]
    clean = ~seen_mask(known, queries)
    gold = np.asarray([labels.index(y) for x, y in test])
    counts = np.bincount(gold)
    unique = list(dict.fromkeys(examples))
    index = {x: i for i, x in enumerate(unique)}
    ix = [index[x] for x in examples]
    k = len(labels)
    scores = {}
    for model, vec in family.encode(unique + queries, name).items():
        if len(vec) != len(unique) + len(queries) or not torch.isfinite(vec).all():
            raise ValueError("bad classification embeddings")
        centers = F.normalize(vec[ix].reshape(len(SEEDS), k, SHOTS, -1).mean(2), dim=2)
        logits = vec[len(unique) :] @ centers.transpose(1, 2)
        pred = logits.argmax(-1).cpu().numpy()
        hit = pred == gold[None, :]
        acc = hit.mean(1)
        balanced = (hit / counts[gold]).sum(1) / k
        scores[model] = dict(
            accuracy=float(acc.mean()),
            balanced=float(balanced.mean()),
            clean=float(hit[:, clean].mean()),
            seeds=acc.tolist(),
            balanced_seeds=balanced.tolist(),
            votes=hit.sum(0).tolist(),
        )
    return dict(
        train=len(train),
        eligible=eligible,
        n=len(test),
        unique=len(Counter(map(key, queries))),
        clean_n=int(clean.sum()),
        classes=k,
        shots=SHOTS,
        seeds=SEEDS,
        scores=scores,
    )


@torch.inference_mode()
def evaluate_wide(family, tag):
    torch.set_float32_matmul_precision("highest")
    known = known_texts()
    result = {"models": family.configs, "semantic": {}, "classify": {}}
    for tasks, group, run, metric in (
        (SIMILARITY, "semantic", sts, "spearman"),
        (CLASSIFICATION, "classify", classification, "balanced"),
    ):
        for task in tasks:
            r = run(family, known, task)
            result[group][task] = r
            print(
                task,
                r["n"],
                r["clean_n"],
                {k: round(v[metric], 4) for k, v in r["scores"].items()},
                flush=True,
            )
    write_json(tag + "-wide.json", result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", choices=MODELS)
    args = ap.parse_args()
    evaluate_wide(Reference(args.ref) if args.ref else Enhanced(), args.ref or "omni")
