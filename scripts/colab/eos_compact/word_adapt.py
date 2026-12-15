"""Compare simple length-aware pooling on the previously explored six corpora."""

import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT, load, measure
from word_bench import packed, chunks, specs, summarize
from word_gain import initial, write_json
from word_pool import blocks
from word_prepare import reference

CORE = ("sum", "repeat", "front", "position", "next", "skip", "role")
TERMS = CORE + ("whole", "common", "lead", "sqrt", "continuation")


def candidates():
    x = specs()["balanced"][1]
    a = x["front"]
    r = x["repeat"]
    order = {k: x[k] for k in ("position", "next", "skip", "role")}
    root = {"front": a}
    moving = {**root, "repeat": r, "tf_length": 64}
    plans = {"original": {}, "early": root, "short": moving}
    for weight in (0.15, 0.4, 0.55, 0.7, 0.85):
        plans[f"early-{weight}"] = {"front": weight}
    for k in (0.4, 1.0, 2.0, 4.0):
        plans[f"title-{k}"] = {"lead": k}
    for length in (32, 96, 128):
        plans[f"short-{length}"] = {**moving, "tf_length": length}
    for key in ("whole", "common", "continuation"):
        plans[key] = {**root, key: r}
        plans[key + "-short"] = {**root, key: r, "tf_length": 64}
    for weight in (0.15, 0.35, 0.6):
        plans["flatten-" + str(weight)] = {**root, "sqrt": weight}
    for i in (0.4, 0.7, 1.0):
        for label, base in [("early", root), ("short", moving)]:
            plans[f"{label}-order-{i}"] = {
                **base,
                "order_length": 48,
                **{k: round(v * i, 6) for k, v in order.items()},
            }
    for k in (0.5, 1.0, 2.0):
        plans[f"lead-order-{k}"] = {**moving, "lead": k, **order, "order_length": 48}
    return plans


def extra(ids, lens, signs, w, continuation, median):
    info = blocks(ids, lens, signs, w, CORE)
    if not len(ids):
        return w.new_zeros((len(lens), len(TERMS), signs.shape[1]))
    doc = torch.repeat_interleave(
        torch.arange(len(lens), device=ids.device), lens, output_size=len(ids)
    )
    start = lens.cumsum(0) - lens
    pos = torch.arange(len(ids), device=ids.device) - start[doc]
    _, inv, count = torch.unique(
        doc * len(w) + ids, return_inverse=True, return_counts=True
    )
    scale = w[ids]
    terms = signs[ids]

    def pool(obj):
        return torch.segment_reduce(terms * obj[:, None], "sum", lengths=lens)

    continuation = continuation[ids]
    followed = F.pad(continuation[1:] & (doc[1:] == doc[:-1]), (0, 1))
    whole = ~(continuation | followed)
    delta = scale * (count[inv].float().rsqrt() - 1)
    # A longer string can contain many instances of a technical expression.
    # Repeating an intact word and repeating a fragment are distinct signals.
    values = [
        pool(delta * whole),
        pool(delta * median / (scale + median)),
        pool(scale * (pos < 16)) * ((lens.float() - 16) / 16).clamp(0, 1)[:, None],
        pool((scale * median).sqrt() - scale),
        pool(delta * continuation),
    ]
    return torch.cat([info, torch.stack(values, dim=1)], dim=1)


def gate(lens, horizon):
    if not horizon:
        return 1.0
    return (1.0 + (lens.float()[:, None] / horizon).square()).reciprocal()


def vector(data, c):
    v, n = data
    x = v[:, 0]
    tf = gate(n, c.get("tf_length"))
    order = gate(n, c.get("order_length"))
    for k, a in c.items():
        if k in ("order_length", "tf_length"):
            continue
        h = 1.0
        if k in ("repeat", "whole", "common", "continuation"):
            h = tf
        if k in ("position", "next", "skip", "role"):
            h = order
        x = x + v[:, TERMS.index(k)] * (h * a)
    return F.normalize(x)


class Adaptive:
    def __init__(self, configs):
        self.configs = configs
        self.signs, self.weights = initial()
        self.tok = reference().tok
        self.suffix = torch.tensor(
            [
                self.tok.id_to_token(i).startswith("##")
                for i in range(len(self.weights))
            ],
            device="cuda",
        )
        self.median = self.weights.median()

    @torch.inference_mode()
    def data(self, texts, cache=None):
        data = packed(self.tok, texts, cache)
        features = self.weights.new_empty(len(texts), len(TERMS), self.signs.shape[1])
        lens = torch.as_tensor(data[1], device="cuda")
        for start, end, ids, lengths in chunks(data):
            features[start:end] = extra(
                ids, lengths, self.signs, self.weights, self.suffix, self.median
            )
        return features, lens

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        info = self.data(texts, cache)
        return {k: vector(info, v) for k, v in self.configs.items()}


def scan(family, tag="adapt", tasks=ARCHIVES | HELD_OUT):
    t = time.monotonic()
    all_scores = {k: {} for k in family.configs}
    for name in tasks:
        queries, docs, rel = load(name)
        q = family.data([queries[k] for k in rel], name + "-queries")
        d = family.data(list(docs.values()), name + "-documents")
        for model, c in family.configs.items():
            all_scores[model][name] = measure(
                vector(q, c), vector(d, c), docs, rel, mask_self=name in HELD_OUT
            )
        print(name, round(time.monotonic() - t, 1), flush=True)
        del q, d, queries, docs, rel
    paired = summarize(all_scores)
    write_json(
        tag + "-beir.json",
        dict(configs=family.configs, scores=all_scores, paired=paired),
    )
    for m, r in sorted(paired.items(), key=lambda x: -x[1]["macro"]):
        print(
            m,
            round(r["macro"], 5),
            *[round(x["ndcg@10"], 4) for x in all_scores[m].values()],
            np.round(r["ci95"], 5),
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="adapt")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    family = Adaptive(candidates())
    scan(family, args.tag)
