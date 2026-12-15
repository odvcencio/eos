"""Fixed independent evaluations, identical corpora and candidate lists for every model."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from beir import measure
from word_adapt import Adaptive
from word_bench import seen_texts, seen_mask, contrast, sts
from word_gain import write_json
from word_prepare import batches, texts, judgments, SECOND, key
from word_study import auc

MODELS = ("potion8", "staticmrl", "minilm", "bge", "qwen")


def rank_list(q, d, docs, rels):
    # Duplicate-question benchmarks only judge a specific list per query.
    # Never remove a judged negative before ranking or add unjudged negatives.
    ids = {k: i for i, k in enumerate(docs)}
    rows = [(i, sorted(r)) for i, r in enumerate(rels.values())]
    lengths = [len(items) for _, items in rows]
    pairs = [(i, ids[j]) for i, items in rows for j in items]
    qi, di = np.asarray(pairs).T
    sims = (q[qi] * d[di]).sum(1).cpu().numpy()
    if not np.isfinite(sims).all():
        raise ValueError("bad pair similarities")
    values = {}
    start = 0
    for (qid, rel), (i, items) in zip(rels.items(), rows, strict=True):
        scores = sims[start : start + lengths[i]]
        start += lengths[i]
        truth = np.asarray([rel[j] for j in items], float)
        hit = truth[np.argsort(-scores, kind="stable")]
        positives = int(hit.sum())
        if positives == 0:
            continue
        discount = 1 / np.log2(2 + np.arange(min(len(hit), 10)))
        ndcg = np.dot(hit[:10], discount) / discount[:positives].sum()
        where = np.flatnonzero(hit) + 1
        ap = float(np.mean(np.arange(1, len(where) + 1) / where))
        values[qid] = (float(ndcg), ap, float(1 / where[0]))
    if not values:
        raise ValueError("no queries with positives")
    return {
        "queries": len(values),
        "documents": len(docs),
        "no_positive": len(rels) - len(values),
        "candidates": [min(lengths), max(lengths)],
        "ndcg@10": np.mean([v[0] for v in values.values()]),
        "map": np.mean([v[1] for v in values.values()]),
        "mrr": np.mean([v[2] for v in values.values()]),
        "per_query": {k: v[0] for k, v in values.items()},
    }


def overlaps(known, queries, docs, rel):
    qq = {
        k
        for k, z in zip(rel, seen_mask(known, [queries[k] for k in rel]), strict=True)
        if z
    }
    dd = {k for k, z in zip(docs, seen_mask(known, docs.values()), strict=True) if z}
    exclude = qq | {
        qid
        for qid, r in rel.items()
        if any(did in dd and s > 0 for did, s in r.items())
    }
    return dict(
        queries=len(rel),
        documents=len(docs),
        queries_seen=len(qq),
        docs_seen=len(dd),
        exclude_from_clean=sorted(exclude),
    )


def search(family, known):
    outputs = {k: {} for k in family.configs}
    exclusions = {}
    for ds in SECOND:
        queries = dict(texts(ds + "_queries"))
        docs = dict(texts(ds + "_corpus"))
        rel = judgments(ds)
        if any(d not in docs for row in rel.values() for d in row):
            raise ValueError("missing document in secondary task")
        exclusions[ds] = overlaps(known, queries, docs, rel)
        q = family.encode([queries[k] for k in rel], ds + "-queries")
        d = family.encode(list(docs.values()), ds + "-documents")
        for model in outputs:
            if ds == "android":
                result = measure(q[model], d[model], docs, rel)
            else:
                result = rank_list(q[model], d[model], docs, rel)
            keep = set(result["per_query"]) - set(exclusions[ds]["exclude_from_clean"])
            values = [result["per_query"][k] for k in sorted(keep)]
            result["clean_n"] = len(values)
            result["clean"] = float(np.mean(values)) if values else None
            outputs[model][ds] = result
        print(
            "evaluated",
            ds,
            len(rel),
            len(docs),
            len(exclusions[ds]["exclude_from_clean"]),
            flush=True,
        )
        del q, d
    return outputs, exclusions


def placements(positive, negative):
    """Positive-row AUC contributions. Exact ties get half credit."""
    neg = np.sort(negative)
    left = neg.searchsorted(positive, side="left")
    right = neg.searchsorted(positive, side="right")
    return (left + right) / (2 * len(neg))


def paired_auc(y, a, b):
    y = np.asarray(y)
    pos = y == 1
    if not np.isin(y, [0, 1]).all() or min(np.sum(pos), np.sum(~pos)) < 2:
        raise ValueError("need both classes for DeLong variance")

    def influence(s):
        s = np.asarray(s)
        u, v = s[pos], s[~pos]
        return placements(u, v), 1 - placements(v, u)

    ap, an = influence(a)
    bp, bn = influence(b)
    delta = float((ap - bp).mean())
    se = math.sqrt((ap - bp).var(ddof=1) / len(ap) + (an - bn).var(ddof=1) / len(an))
    return {"delta": delta, "ci95": [delta - 1.959964 * se, delta + 1.959964 * se]}


def paraphrases(family, known):
    rows = []
    for batch in batches("paws_test"):
        rows.extend(
            zip(batch["sentence1"], batch["sentence2"], batch["label"], strict=True)
        )
    if len(rows) != 8000:
        raise ValueError("unexpected PAWS test count")
    labels = np.array([r[2] for r in rows])
    pairs = [s for a, b, _ in rows for s in (a, b)]
    keep = ~seen_mask(known, pairs).reshape(-1, 2).any(1)
    results = {}
    for model, v in family.encode(pairs, "paws-test").items():
        score = (v[::2] * v[1::2]).sum(1).cpu().numpy().astype(np.float64)
        results[model] = {
            "auc": auc(labels, score),
            "clean": auc(labels[keep], score[keep]),
            "cosine": score.tolist(),
        }
    return dict(
        labels=labels.tolist(), n=len(rows), clean_n=int(keep.sum()), scores=results
    )


def nevir(family, known):
    queries = dict(texts("neg_queries"))
    docs = dict(texts("neg_corpus"))
    gold = {}
    for b in batches("neg_qrels"):
        for q, d, y in zip(b["query-id"], b["corpus-id"], b["score"], strict=True):
            if y == 1:
                if q in gold:
                    raise ValueError("repeated positive")
                gold[q] = d
    pairs = defaultdict(list)
    for b in batches("neg_top_ranked"):
        for q, targets in zip(b["query-id"], b["corpus-ids"], strict=True):
            if len(set(targets)) != 2 or gold[q] not in targets:
                raise ValueError("expected two candidates and one answer")
            pairs[tuple(sorted(targets))].append(q)
    if len(pairs) * 2 != len(queries) or any(
        len(q) != 2 or set(map(gold.get, q)) != set(d) for d, q in pairs.items()
    ):
        raise ValueError("noncomplementary questions")
    qs = [queries[q] for d, row in pairs.items() for q in sorted(row, key=gold.get)]
    ds = [docs[d] for row in pairs for d in row]
    use = ~(seen_mask(known, qs) | seen_mask(known, ds)).reshape(-1, 2).any(1)
    qv = family.encode(qs, "neg-queries")
    dv = family.encode(ds, "neg-documents")
    scores = {}
    for name, q in qv.items():
        d = dv[name]
        gaps = (q * (d - d.view(-1, 2, d.shape[-1]).flip(1).reshape_as(d))).sum(1)
        gaps = gaps.cpu().numpy().reshape(-1, 2)
        if not np.isfinite(gaps).all():
            raise ValueError("nonfinite gap")
        # Neither ties nor a fixed preference can pass both questions.
        ok = gaps > 1e-6
        success = ok.all(1)
        scores[name] = dict(
            single=float(ok.mean()),
            both=float(success.mean()),
            clean=float(success[use].mean()),
            ties=int((np.abs(gaps) <= 1e-6).sum()),
            correct=success.astype(int).tolist(),
        )
    return dict(pairs=len(pairs), clean_n=int(use.sum()), scores=scores)


def known_texts():
    extra = [
        int.from_bytes(key(t)[:8], "little", signed=True)
        for split in ("train", "validation")
        for b in batches("paws_" + split)
        for field in ("sentence1", "sentence2")
        for t in b[field]
    ]
    return np.union1d(seen_texts(), np.asarray(extra, np.int64))


@torch.inference_mode()
def evaluate(family, tag):
    torch.set_float32_matmul_precision("highest")
    known = known_texts()
    research = paraphrases(family, known)
    neg = nevir(family, known)
    small = contrast(family)
    print("pair tests complete", tag, flush=True)
    search_scores, mask = search(family, known)
    data = dict(
        configs=family.configs,
        paws=research,
        negation=neg,
        contrast=small,
        search=search_scores,
        overlap=mask,
        similarity=sts(family, known),
    )
    write_json(tag + "-transfer.json", data)
    print("complete", tag, flush=True)


class Reference:
    def __init__(self, name):
        from publicref import refs, snapshot

        self.name = name
        self.cfg = refs()[name]
        self.prefix = ""
        if name in ("potion8", "staticmrl"):
            from bench_tiny import frozen_encoder

            encode_static, stats = frozen_encoder(name)

            # Keep the flattened token buffer bounded for long full corpora.
            def encode_chunks(strings):
                result = torch.empty((len(strings), stats["dim"]), device="cuda")
                for i in range(0, len(strings), 4096):
                    result[i : i + 4096] = encode_static(strings[i : i + 4096])
                return result

            self.run = encode_chunks
            self.configs = {name: {**stats, "dtype": "float32"}}
            return
        from transformers import AutoTokenizer, AutoModel
        from bench_encoders import PREFIX

        self.prefix = PREFIX[name]
        root = snapshot(name)
        tok = AutoTokenizer.from_pretrained(
            root, local_files_only=True, trust_remote_code=False
        )
        if name == "qwen":
            tok.padding_side = "left"
        model = (
            AutoModel.from_pretrained(
                root,
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
                dtype=torch.float16,
            )
            .cuda()
            .eval()
        )
        cap = 256 if name == "minilm" else 512
        self.configs = {
            name: dict(
                repo=self.cfg["repo"],
                revision=self.cfg["revision"],
                cap=cap,
                dtype="float16",
                parameters=sum(p.numel() for p in model.parameters()),
                dim=model.config.hidden_size,
            )
        }

        def encode(strings):
            order = sorted(range(len(strings)), key=lambda i: len(strings[i]))
            result = torch.empty(
                (len(strings), model.config.hidden_size), device="cuda"
            )
            for start in range(0, len(strings), 72):
                idx = order[start : start + 72]
                data = tok(
                    [strings[i] for i in idx],
                    padding=True,
                    truncation=True,
                    max_length=cap,
                    pad_to_multiple_of=8,
                    return_tensors="pt",
                ).to("cuda")
                h = model(**data).last_hidden_state.float()
                if name == "qwen":
                    rows = h[:, -1]
                elif name == "bge":
                    rows = h[:, 0]
                else:
                    rows = (h * data.attention_mask[:, :, None]).sum(1)
                result[idx] = F.normalize(rows)
            return result

        self.run = encode

    def encode(self, strings, cache=None):
        prefix = self.prefix if (cache or "").endswith("-queries") else ""
        values = self.run([prefix + s for s in strings])
        if not torch.isfinite(values).all():
            raise ValueError("invalid comparison embeddings")
        return {self.name: values}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference", choices=MODELS)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--tag", default="final")
    args = parser.parse_args()
    if bool(args.reference) == bool(args.models):
        parser.error("supply one of --reference and --models")
    if args.reference:
        evaluate(Reference(args.reference), args.reference)
    else:
        evaluate(Adaptive(json.loads(args.models.read_text())), args.tag)
