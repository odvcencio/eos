"""Full, untruncated cosine search and independent sentence diagnostics."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT, load, measure
from compare_retrieval import compare
from word_prepare import OUT, key, reference, similarity
from word_gain import initial, write_json
from word_pool import FEATURES, ORDER, blocks, combine
from word_study import load_scales


def specs():
    study = json.loads((OUT / "pooling.json").read_text())
    scale = study["source"]
    anchor = study["score"][study["anchor"]]["coeff"]
    balanced = study["score"][study["best"]]["coeff"]
    diagnostic = study["score"][study["diagnostic"]]["coeff"]
    order = {k: v for k, v in balanced.items() if k in ORDER}
    return {
        "original": ["original", {}],
        "control": [scale, {}],
        "hard": ["hard", {}],
        "mixed": ["mixed", {}],
        "repeat": [scale, {"repeat": anchor["repeat"]}],
        "front": [scale, {"front": anchor["front"]}],
        "anchor": [scale, anchor],
        "order": ["original", order],
        "plain-order": [scale, order],
        "original-anchor": ["original", anchor],
        "original-balanced": ["original", balanced],
        "balanced": [scale, balanced],
        "strong": [scale, diagnostic],
    }


def packed(tok, texts, cache=None):
    """Cache exact token IDs for this tokenizer and ordered sequence of strings."""
    name = None
    if cache:
        digest = hashlib.sha256(tok.to_str().encode())
        for text in texts:
            b = text.encode()
            digest.update(len(b).to_bytes(8, "little"))
            digest.update(b)
        name = Path("packed") / (cache + "-" + digest.hexdigest() + ".npz")
        name.parent.mkdir(exist_ok=True)
        if name.exists():
            with np.load(name) as file:
                return file["flat"], file["lengths"]
    lengths = []
    parts = []
    for i in range(0, len(texts), 1024):
        values = tok.encode_batch_fast(texts[i : i + 1024], add_special_tokens=False)
        ids = [x.ids for x in values]
        lengths.extend(map(len, ids))
        parts.append(np.fromiter((x for row in ids for x in row), np.uint16))
    lengths = np.asarray(lengths, dtype=np.int32)
    flat = np.concatenate(parts)
    if name:
        np.savez(name, flat=flat, lengths=lengths)
    return flat, lengths


def chunks(data, budget=49152):
    flat, lens = data
    offsets = np.concatenate([[0], np.cumsum(lens)])
    if len(flat) != offsets[-1] or np.any(lens < 0):
        raise ValueError("invalid offsets")
    start = 0
    while start < len(lens):
        end = min(
            start + 4096,
            len(lens),
            max(
                start + 1,
                offsets.searchsorted(offsets[start] + budget, side="right") - 1,
            ),
        )
        ids = flat[offsets[start] : offsets[end]]
        yield (
            start,
            end,
            torch.as_tensor(ids.astype(np.int32), device="cuda"),
            torch.as_tensor(lens[start:end], device="cuda", dtype=torch.long),
        )
        start = end


class Family:
    def __init__(self, configs, sign_tables=None):
        self.tokenizer = reference().tok
        self.configs = configs
        self.groups = {}
        self.signs = {}
        self.scales = {}
        signs, frozen = initial()
        for name, (version, c) in configs.items():
            self.groups.setdefault(version, {})[name] = c
        for version in self.groups:
            self.signs[version] = (sign_tables or {}).get(version, signs)
            self.scales[version] = (
                frozen if version == "original" else load_scales(version)
            )

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        data = packed(self.tokenizer, texts, cache)
        out = {
            name: torch.empty((len(texts), 512), device="cuda") for name in self.configs
        }
        for version, models in self.groups.items():
            w = self.scales[version]
            signs = self.signs[version]
            table = signs * w[:, None]
            terms = set().union(*(c.keys() for c in models.values()))
            wanted = tuple(k for k in FEATURES if k == "sum" or k in terms)
            if not terms.issubset(wanted):
                raise ValueError("missing feature term")
            for start, end, ids, lens in chunks(data):
                if terms:
                    values = blocks(ids, lens, signs, w, wanted)
                if any(not coeff for coeff in models.values()):
                    offsets = (lens.cumsum(0) - lens).int()
                    raw = F.normalize(F.embedding_bag(ids, table, offsets, mode="sum"))
                for name, c in models.items():
                    out[name][start:end] = combine(values, c, wanted) if c else raw
        return out


def summarize(outputs):
    base = outputs["original"]
    return {
        name: compare(
            {k: v["per_query"] for k, v in records.items()},
            {k: v["per_query"] for k, v in base.items()},
        )
        for name, records in outputs.items()
        if name != "original"
    }


def beir_suite(family, tasks, tag):
    t = time.monotonic()
    outputs = {k: {} for k in family.configs}
    for ds in tasks:
        q, docs, rel = load(ds)
        queries = family.encode([q[k] for k in rel], ds + "-queries")
        passages = family.encode(list(docs.values()), ds + "-documents")
        for name in outputs:
            outputs[name][ds] = measure(
                queries[name], passages[name], docs, rel, mask_self=ds in HELD_OUT
            )
        print(
            ds,
            round(time.monotonic() - t, 1),
            [
                (k, round(v[ds]["ndcg@10"], 4))
                for k, v in outputs.items()
                if k in ("original", "control", "anchor", "balanced", "strong")
            ],
            flush=True,
        )
        del queries, passages, q, docs, rel
    diff = summarize(outputs)
    for name, r in diff.items():
        print(
            name,
            round(r["macro"], 5),
            round(r["delta"], 5),
            np.round(r["ci95"], 5),
            flush=True,
        )
    write_json(
        tag + "-beir.json", dict(configs=family.configs, scores=outputs, paired=diff)
    )


def seen_texts():
    # Conservative exclusion. Remove exact normalized matches from either
    # original training or development, plus this recalibration's inputs.
    groups = [np.load("lineage/" + k + ".npy") for k in ("train", "dev")]
    for source in ("control", "hard", "nli", "quora", "nli_dev", "dev"):
        with np.load(OUT / (source + ".npz")) as f:
            groups.append(f["groups"].ravel())
    return np.unique(np.concatenate(groups))


def seen_mask(known, texts):
    hashes = np.fromiter(
        (int.from_bytes(key(t)[:8], "little", signed=True) for t in texts),
        dtype=np.int64,
    )
    # Both seen_texts and known_texts return sorted, unique ids. Avoid
    # re-sorting millions of training hashes for each small query set.
    if not len(known):
        return np.zeros(len(hashes), dtype=bool)
    idx = np.searchsorted(known, hashes)
    return known[idx.clip(max=len(known) - 1)] == hashes


def contrast(family):
    groups = json.loads(Path("short_queries.json").read_text())
    report = {k: {} for k in family.configs}
    for name, triples in groups.items():
        vectors = family.encode([x for t in triples for x in t])
        for model, matrix in vectors.items():
            q, p, n = matrix.double().view(-1, 3, matrix.shape[1]).unbind(dim=1)
            gap = (q * (p - n)).sum(1).tolist()
            win = sum(t > 1e-6 for t in gap)
            tie = sum(abs(t) <= 1e-6 for t in gap)
            report[model][name] = dict(
                wins=win,
                ties=tie,
                losses=len(gap) - tie - win,
                margins=gap,
                mean=math.fsum(gap) / len(gap),
            )
    return report


def sts(family, known):
    scores = {k: {} for k in family.configs}
    for task in ("stsb", "sickr"):
        items = similarity(task)
        labels = np.asarray([float(x["score"]) for x in items])
        texts = [x[k] for x in items for k in ("sentence1", "sentence2")]
        keep = ~seen_mask(known, texts).reshape(-1, 2).any(1)
        for name, v in family.encode(texts).items():
            pred = (v[::2] * v[1::2]).sum(1).cpu().numpy()
            scores[name][task] = dict(
                n=len(items),
                spearman=float(spearmanr(pred, labels).statistic),
                clean_n=int(keep.sum()),
                clean=float(spearmanr(pred[keep], labels[keep]).statistic),
            )
    return scores


def run(family, tasks, tag):
    if tasks == "beir":
        beir_suite(family, ARCHIVES | HELD_OUT, tag)
    elif tasks == "screen":
        beir_suite(family, ARCHIVES, tag)
    elif tasks == "similarity":
        report = contrast(family)
        scores = sts(family, seen_texts())
        for model, g in report.items():
            print(
                model,
                [(k, v["wins"]) for k, v in g.items()],
                *[round(x["spearman"], 4) for x in scores[model].values()],
                flush=True,
            )
        write_json(
            tag + "-semantic.json",
            dict(configs=family.configs, contrast=report, similarity=scores),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["beir", "screen", "similarity"])
    parser.add_argument("--tag", default="first")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    run(Family(specs()), args.task, args.tag)
