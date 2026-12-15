"""Hold out eleven full-corpus search domains and negation/paraphrase pairs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from beir import measure
from word_bench import seen_mask
from word_gain import write_json
from word_gate import Contextual
from word_transfer import Reference, MODELS, known_texts, overlaps
from word_study import auc

PUBLIC = Path("public")
DOMAINS = (
    "english",
    "gaming",
    "gis",
    "mathematica",
    "physics",
    "programmers",
    "stats",
    "tex",
    "unix",
    "webmasters",
    "wordpress",
)


def corpus(name):
    def read_texts(tag):
        with (PUBLIC / f"{name}_{tag}.jsonl").open(encoding="utf-8") as f:
            items = {}
            for row in map(json.loads, f):
                k = str(row["_id"])
                if k in items:
                    raise ValueError("duplicate id")
                items[k] = (
                    (row.get("title") or "") + " " + row["text"].strip()
                ).strip()
            return items

    q, d = read_texts("queries"), read_texts("corpus")
    rel = defaultdict(dict)
    with (PUBLIC / f"{name}_rel.tsv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            a, b, score = r["query-id"], r["corpus-id"], float(r["score"])
            if a not in q or b not in d or b in rel[a] or a == b:
                raise ValueError("unexpected judgment")
            if score > 0:
                rel[a][b] = score
    return q, d, dict(rel)


def cannot_pairs():
    with (PUBLIC / "cannot.tsv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))
    if not all(
        r["label"] in ("0", "1") and r["premise"] and r["hypothesis"] for r in rows
    ):
        raise ValueError("invalid negation dataset")
    lines = [x[s] for x in rows for s in ("premise", "hypothesis")]
    # Class zero is the paraphrase, class one a negated sentence.
    y = np.array([int(r["label"] == "0") for r in rows])
    return lines, y


def cannot(family, known):
    lines, y = cannot_pairs()
    keep = ~seen_mask(known, lines).reshape(-1, 2).any(1)
    scores = defaultdict(list)
    for i in range(0, len(lines), 8192):
        for name, emb in family.encode(lines[i : i + 8192], f"cannot-{i}").items():
            score = (emb[::2] * emb[1::2]).sum(1).cpu().numpy()
            scores[name].append(score)
    out = {}
    for name, parts in scores.items():
        pred = np.concatenate(parts)
        out[name] = dict(auc=auc(y, pred), clean=auc(y[keep], pred[keep]))
    return dict(n=len(y), clean_n=int(keep.sum()), paraphrases=int(y.sum()), scores=out)


def measure_chunks(q, d, docs, rel, limit=256):
    """Bound the score and rank matrices even for long lists of queries."""
    ids = list(rel)
    per_query = {}
    recall = 0.0
    for start in range(0, len(q), limit):
        part = {k: rel[k] for k in ids[start : start + limit]}
        m = measure(q[start : start + limit], d, docs, part, mask_self=True)
        if m["missing_positives"]:
            raise ValueError("missing positive")
        per_query.update(m["per_query"])
        recall += m["recall@10"] * len(part)
    if len(per_query) != len(q):
        raise ValueError("missing rows")
    return {
        "queries": len(q),
        "documents": len(d),
        "missing_positives": 0,
        "ndcg@10": sum(per_query.values()) / len(q),
        "recall@10": recall / len(q),
        "per_query": per_query,
    }


@torch.inference_mode()
def domains(family, tag):
    known = known_texts()
    report = {
        "models": family.configs,
        "overlap": {},
        "search": {k: {} for k in family.configs},
    }
    report["cannot"] = cannot(family, known)
    print("CANNOT pairs", report["cannot"]["n"], flush=True)
    for name in DOMAINS:
        queries, docs, rel = corpus(name)
        info = overlaps(known, queries, docs, rel)
        report["overlap"][name] = info
        q = family.encode([queries[k] for k in rel], name + "-queries")
        d = family.encode(list(docs.values()), name + "-documents")
        for k in q:
            res = measure_chunks(q[k], d[k], docs, rel)
            remaining = set(rel) - set(info["exclude_from_clean"])
            res.update(
                clean_n=len(remaining),
                clean=float(np.mean([res["per_query"][v] for v in sorted(remaining)])),
            )
            report["search"][k][name] = res
        print("evaluated", name, len(rel), len(docs), flush=True)
        del q, d, queries, docs, rel
    write_json(tag + "-domains.json", report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", choices=MODELS)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    domains(
        Reference(args.reference) if args.reference else Contextual(),
        args.reference or "omni",
    )
