"""Paired CPU checks for code search, with the installed EOS Q8 encoder as a control."""

import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import re
import subprocess

import numpy as np

from verify_omni_index import dataset, reference, run, sha
from word_report import balanced

MODELS = ("original", "focus", "refined", "sense", "full")


def clean(text):
    return " ".join(text.split())


def callers(root, previous):
    """Pair caller bodies with unique callees. Remove the calling row from search."""
    corpus = root / "eos-code" / "corpus.jsonl"
    raw = root / "raw_pairs.jsonl"
    lookup = {}
    documents = []
    for line in corpus.read_text().splitlines():
        record = json.loads(line)
        k = clean(record["text"]).lower()
        if not k or k in lookup:
            raise ValueError("ambiguous body")
        lookup[k] = len(documents)
        documents.append(clean((record.get("title") or "") + " " + record["text"]))
    questions = {}
    positive = defaultdict(set)
    old = {clean(q).lower() for q in previous}
    for line in raw.read_text().splitlines():
        row = json.loads(line)
        if row["pair_type"] != "caller_to_callee":
            continue
        query = clean(row["query"])
        q, p = query.lower(), clean(row["positive"]).lower()
        if q in old or q not in lookup or p not in lookup or q == p:
            raise ValueError("unexpected caller or target")
        questions.setdefault(q, query)
        positive[q].add(lookup[p])
    if not questions:
        raise ValueError("missing callers")
    return (
        documents,
        list(questions.values()),
        [positive[q] for q in questions],
        [lookup[q] for q in questions],
        dict(corpus=sha(corpus), raw=sha(raw)),
    )


def fixtures(root):
    previous = []
    for task in ("eos-code", "eos-code-semantic"):
        folder = root / task
        docs, questions, labels = dataset(folder)
        previous.extend(questions.values())
        hashes = {
            p: sha(folder / p)
            for p in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
        }
        yield (
            task,
            (
                list(docs.values()),
                list(questions.values()),
                [{labels[q]} for q in questions],
                None,
                hashes,
            ),
        )
    yield "callers", callers(root, previous)


def q8_vectors(exe, model, texts):
    data = "".join(
        json.dumps(dict(id=str(i), text=t)) + "\n" for i, t in enumerate(texts)
    )
    args = [exe, "embed", "--host-only", "--jsonl", "--role", "raw", "--model", model]
    proc = subprocess.run(
        args, input=data, capture_output=True, text=True, timeout=300, check=True
    )
    entries = [json.loads(s) for s in proc.stdout.splitlines()]
    if [row.get("id") for row in entries] != [str(i) for i in range(len(texts))]:
        raise ValueError("missing, duplicate or unordered Q8 responses")
    return [row["embedding"] for row in entries]


def dense(rows, n, dim):
    x = np.asarray(rows, dtype=np.float32).astype(float)
    if (
        x.shape != (n, dim)
        or not np.isfinite(x).all()
        or not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1.0e-5)
    ):
        raise ValueError("expected finite unit embeddings")
    return x


def terms(text):
    """Retain exact identifiers plus components of camel-case identifiers."""
    for token in re.findall(r"[A-Za-z]+|[0-9]+", text):
        yield token.lower()
        parts = re.findall(r"[A-Z]+(?=[A-Z][a-z]|$)|[A-Z]?[a-z]+", token)
        if len(parts) > 1:
            yield from (p.lower() for p in parts)


def bm25(questions, docs, k1=1.5, b=0.75):
    index = defaultdict(list)
    lengths = []
    for i, doc in enumerate(docs):
        counts = Counter(terms(doc))
        lengths.append(sum(counts.values()))
        for word, tf in counts.items():
            index[word].append((i, tf))
    avg = float(np.mean(lengths)) or 1
    scale = k1 * (1 - b + b * np.array(lengths) / avg)
    out = np.zeros((len(questions), len(docs)))
    for row, q in zip(out, questions, strict=True):
        for term in sorted(set(terms(q))):
            hits = index.get(term, ())
            if hits:
                idf = math.log(1 + (len(docs) - len(hits) + 0.5) / (len(hits) + 0.5))
                for j, f in hits:
                    row[j] += idf * (k1 + 1) * f / (scale[j] + f)
    return out


def order(scores, mask):
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("invalid score matrix")
    if mask is not None:
        if len(mask) != len(scores) or any(i < 0 or i >= scores.shape[1] for i in mask):
            raise ValueError("invalid caller mask")
        scores = scores.copy()
        scores[np.arange(len(scores)), mask] = -np.inf
    rank = np.argsort(-scores, axis=1, kind="stable")
    return rank if mask is None else rank[:, :-1]


def reciprocal(scores, mask):
    rank = order(scores, mask)
    r = np.zeros_like(scores, dtype=float)
    np.put_along_axis(r, rank, 1.0 / (61 + np.arange(rank.shape[1])), axis=1)
    return r


def quality(scores, targets, mask=None):
    ranked = order(scores, mask)
    weights = 1 / np.log2(np.arange(2, 12))
    per = {}
    recall = []
    first = []
    for i, (row, gold) in enumerate(zip(ranked, targets, strict=True)):
        if (
            not gold
            or any(y < 0 or y >= scores.shape[1] for y in gold)
            or (mask is not None and mask[i] in gold)
        ):
            raise ValueError("missing or invalid target")
        positions = [j for j, c in enumerate(row[:10]) if c in gold]
        per[str(i)] = float(
            weights[positions].sum() / weights[: min(10, len(gold))].sum()
        )
        recall.append(len(positions) / len(gold))
        first.append(1 / (1 + positions[0]) if positions else 0.0)
    return dict(
        ndcg=float(np.mean(list(per.values()))),
        recall=float(np.mean(recall)),
        mrr=float(np.mean(first)),
        per_query=per,
    )


def evaluate(args):
    files = {
        name: args.run / "omni-release" / f"omni-563k-{name}.omni" for name in MODELS
    }
    files["original"] = args.run / "omni-563k.pyz"
    report = dict(
        files={
            k: dict(bytes=v.stat().st_size, sha256=sha(v))
            for k, v in dict(files, eos=args.eos, omni=args.omni, q8=args.q8).items()
        },
        tasks={},
    )
    for task, (docs, questions, gold, mask, hashes) in fixtures(args.fixtures):
        texts = docs + questions
        n = len(docs)
        scores = {"bm25": bm25(questions, docs)}
        lex = reciprocal(scores["bm25"], mask)
        for name in ("q8", *MODELS):
            if name == "q8":
                x = dense(q8_vectors(args.eos, args.q8, texts), len(texts), 256)
            else:
                x = dense(
                    run([args.omni, "--model", files[name]], texts), len(texts), 512
                )
            d, q = x[:n], x[n:]
            scores[name] = q @ d.T
            scores[name + "_rrf"] = lex + reciprocal(scores[name], mask)
            if name in ("focus", "refined"):
                scores[name + "_q4"] = q @ reference(d)[1].T
        results = {k: quality(v, gold, mask) for k, v in scores.items()}
        group = {name: {task: r["per_query"]} for name, r in results.items()}
        record = dict(
            sha256=hashes,
            documents=n,
            queries=len(questions),
            positives=sum(map(len, gold)),
            mask_self=mask is not None,
            results=results,
            paired={base: balanced(group, reference=base) for base in ("q8", "bm25")},
        )
        print(
            task,
            n,
            len(questions),
            record["positives"],
            {k: round(v["ndcg"], 5) for k, v in results.items()},
            flush=True,
        )
        report["tasks"][task] = record
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for name in ("run", "fixtures", "eos", "omni", "q8", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    opts = ap.parse_args()
    opts.eos = opts.eos.resolve()
    opts.omni = opts.omni.resolve()
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        GOMAXPROCS="1",
    )
    opts.out.write_text(json.dumps(evaluate(opts), indent=2, allow_nan=False) + "\n")
