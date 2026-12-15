"""Eight small unseen retrieval tests and two corresponding full-corpus runs."""

import argparse
import time
from collections import defaultdict

import torch
import numpy as np

from word_domains import corpus, measure_chunks
from word_focus import Enhanced
from word_gain import write_json
from word_prepare import batches, texts
from word_transfer import Reference, MODELS, known_texts, overlaps

NANO = (
    "nanoclimatefever",
    "nanofever",
    "nanohotpotqa",
    "nanomsmarco",
    "nanonq",
    "nanoquoraretrieval",
    "nanodbpedia",
    "nanotouche2020",
)
FULL = ("quora", "touche2020")


def load_small(name):
    q = dict(texts(name + "_queries"))
    d = dict(texts(name + "_corpus"))
    rel = defaultdict(dict)
    for b in batches(name + "_rel"):
        for a, c in zip(b["query-id"], b["corpus-id"], strict=True):
            if str(a) not in q or str(c) not in d or str(c) in rel[str(a)]:
                raise ValueError("corrupt NanoBEIR identifiers")
            rel[str(a)][str(c)] = 1.0
    return q, d, dict(rel)


@torch.inference_mode()
def large_search(q, d, docs, rel, limit=32):
    """Exact cosine rank with a sparse relevance lookup for >500K documents."""
    if len(d) != len(docs) or len(q) != len(rel) or len(d) < 11 or not len(q):
        raise ValueError("mismatched rows")
    if not torch.isfinite(q).all() or not torch.isfinite(d).all():
        raise ValueError("invalid vectors")
    index = {k: i for i, k in enumerate(docs)}
    pairs = list(rel.items())
    discount = 1 / np.log2(np.arange(2, 12))
    per_query = {}
    recall = 0.0
    for start in range(0, len(q), limit):
        rows = pairs[start : start + limit]
        scores = q[start : start + limit] @ d.T
        mask = [(i, index[k]) for i, (k, _) in enumerate(rows) if k in index]
        if mask:
            i, j = zip(*mask)
            scores[list(i), list(j)] = -torch.inf
        # Top-k can choose arbitrary tied indices. Re-order the shortlist
        # stably, falling back to all scores for ties across the cutoff.
        vals, indices = scores.topk(11, dim=1)
        selected = indices[:, :10].sort(dim=1).values
        ranking = scores.gather(1, selected).argsort(
            dim=1, descending=True, stable=True
        )
        selected = selected.gather(1, ranking)
        boundary = vals[:, 9] == vals[:, 10]
        if boundary.any():
            selected[boundary] = scores[boundary].argsort(
                dim=1, descending=True, stable=True
            )[:, :10]
        for (k, r), top in zip(rows, selected.tolist(), strict=True):
            if (
                not r
                or k in r
                or any(
                    t not in index or not (np.isfinite(x) and x > 0)
                    for t, x in r.items()
                )
            ):
                raise ValueError("invalid or missing positive")
            truth = {index[t]: x for t, x in r.items()}
            got = np.array([truth.get(i, 0) for i in top])
            best = sorted(r.values(), reverse=True)[:10]
            per_query[k] = float((got @ discount) / (best @ discount[: len(best)]))
            recall += np.count_nonzero(got) / len(truth)
    return {
        "queries": len(q),
        "documents": len(d),
        "missing_positives": 0,
        "ndcg@10": sum(per_query.values()) / len(q),
        "recall@10": recall / len(q),
        "per_query": per_query,
    }


@torch.inference_mode()
def test(family, tag, panel):
    torch.set_float32_matmul_precision("highest")
    known = known_texts()
    results = {
        "models": family.configs,
        "overlap": {},
        "search": {k: {} for k in family.configs},
    }
    begin = time.monotonic()
    for name in FULL if panel == "full" else NANO:
        q, d, rel = corpus(name) if panel == "full" else load_small(name)
        if panel == "nano" and (
            len(q) != len(rel) or len(rel) != (49 if name == "nanotouche2020" else 50)
        ):
            raise ValueError("missing queries in small task")
        print(name, len(q), len(d), len(rel), flush=True)
        # Ignore wholly nonpositive rows in datasets with explicit negatives.
        rel = {
            k: {a: r for a, r in row.items() if r > 0}
            for k, row in rel.items()
            if any(r > 0 for r in row.values())
        }
        overlap = overlaps(known, q, d, rel)
        results["overlap"][name] = overlap
        queries = family.encode([q[k] for k in rel], name + "-queries")
        docs = family.encode(list(d.values()), name + "-documents")
        for model in results["search"]:
            # Bound each ranking matrix to about 17M document scores.
            width = max(1, min(256, 16_777_216 // len(d)))
            evaluate = large_search if panel == "full" else measure_chunks
            r = evaluate(queries[model], docs[model], d, rel, limit=width)
            remaining = sorted(set(rel) - set(overlap["exclude_from_clean"]))
            r["clean_n"] = len(remaining)
            r["clean"] = (
                float(np.mean([r["per_query"][k] for k in remaining]))
                if remaining
                else None
            )
            results["search"][model][name] = r
        print("evaluated", name, round(time.monotonic() - begin, 1), flush=True)
        del queries, docs, q, d, rel
    write_json(tag + "-" + panel + ".json", results)
    for model, tasks in results["search"].items():
        print(
            model,
            round(float(np.mean([r["ndcg@10"] for r in tasks.values()])), 4),
            flush=True,
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", choices=MODELS)
    ap.add_argument("--panel", choices=("full", "nano"), default="nano")
    args = ap.parse_args()
    test(
        Reference(args.ref) if args.ref else Enhanced(), args.ref or "omni", args.panel
    )
