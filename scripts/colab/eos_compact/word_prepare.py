"""Mine difficult public triples with the exact exported 563 KB reference."""

from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT, load
from portable import Encoder, decode_planes

OUT = Path("words")
BASE = Path("omni-563k.pyz")
BASE_HASH = "79807000ab6b45e373770f3ce5ad80c5c3693e9cab87cbb611eed8964b8a6114"
SECOND = ("android", "ubuntu", "overflow")


def key(text):
    return hashlib.blake2b(
        " ".join(text.lower().split()).encode(), digest_size=16
    ).digest()


def reference():
    if hashlib.sha256(BASE.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("expected the original 563 KB reference")
    enc = Encoder(BASE)
    if enc.weights[0] != 0 or enc.codes.shape != (8192, 1, 64):
        raise ValueError("unexpected reference shape or padding scale")
    return enc


def batches(name):
    for batch in pq.ParquetFile(f"public/{name}.parquet").iter_batches(8192):
        yield batch.to_pydict()


def texts(name):
    for batch in batches(name):
        ids = batch["id"] if "id" in batch else batch["_id"]
        for i, text in enumerate(batch["text"]):
            title = (batch["title"][i] or "") if "title" in batch else ""
            yield str(ids[i]), (title + " " + (text or "")).strip()


def judgments(name):
    # Ubuntu and Stack Overflow provide a list of candidates for each
    # query, including explicit negatives. Keep the full list for scoring.
    qrels = name + ("_qrels" if name == "android" else "_data")
    candidates = defaultdict(dict)
    for b in batches(qrels):
        for q, d, score in zip(b["query-id"], b["corpus-id"], b["score"], strict=True):
            if d in candidates[q]:
                raise ValueError("duplicate judgment")
            candidates[q][d] = int(score)
    return dict(candidates)


def similarity(name):
    with gzip.open(f"public/{name}.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def exclude():
    blocked = set()
    for name in ARCHIVES | HELD_OUT:
        queries, docs, _ = load(name)
        blocked.update(map(key, queries.values()))
        blocked.update(map(key, docs.values()))
        del queries, docs
    for name in SECOND:
        for part in ("queries", "corpus"):
            blocked.update(key(t) for _, t in texts(name + "_" + part))
    for split in ("validation", "test"):
        for batch in batches("paws_" + split):
            for col in ("sentence1", "sentence2"):
                blocked.update(map(key, batch[col]))
    for task in ("stsb", "sickr"):
        for row in similarity(task):
            blocked.update(key(row[k]) for k in ("sentence1", "sentence2"))
    for group in json.loads(Path("short_queries.json").read_text()).values():
        for row in group:
            blocked.update(map(key, row))
    for batch in batches("nli_dev"):
        for col in ("anchor", "positive", "negative"):
            blocked.update(map(key, batch[col]))
    return blocked


def shortlist(q, p, n, margin, limit=5):
    """Pick distinct, teacher-preferred negatives per query before mining."""
    # Reject any negative marked as a positive for this query, even on
    # rows with weak or missing teacher margins.
    if not len(q):
        return np.empty(0, dtype=np.int64)
    span = int(max(p.max(), n.max())) + 1
    keys = q.astype(np.int64) * span
    positives = np.unique(keys + p)
    take = np.flatnonzero(np.isfinite(margin) & (margin >= 3) & (margin <= 15))
    take = take[~np.isin(keys[take] + n[take], positives, kind="sort")]
    if not len(take):
        return take
    # Keep the row closest to margin five as an ordinary training control.
    take = take[np.lexsort((take, np.abs(margin[take] - 5), n[take], q[take]))]
    take = take[np.r_[True, (np.diff(q[take]) != 0) | (np.diff(n[take]) != 0)]]
    take = take[np.lexsort((n[take], np.abs(margin[take] - 5), q[take]))]
    group = np.r_[True, np.diff(q[take]) != 0]
    pos = np.arange(len(take))
    return take[pos - np.maximum.accumulate(pos * group) < limit]


def candidates():
    table = pq.read_table("public/pairs.parquet")
    q, p, n = [
        table[k].cast("int32").to_numpy()
        for k in ("query_id", "positive_id", "negative_id")
    ]
    margin = np.asarray(table["score"], np.float32)
    if min(q.min(), p.min(), n.min()) < 0:
        raise ValueError("expected unsigned identifiers")
    rows = shortlist(q, p, n, margin)
    print(
        "shortlist",
        len(rows),
        "of",
        len(q),
        "queries",
        np.unique(q[rows]).size,
        flush=True,
    )
    return q[rows], p[rows], n[rows], margin[rows]


def tokenize(tokenizer, values, width):
    ids = np.zeros((len(values), width), np.uint16)
    for start in range(0, len(values), 4096):
        encoded = tokenizer.encode_batch_fast(
            values[start : start + 4096], add_special_tokens=False
        )
        for row, e in enumerate(encoded, start):
            item = e.ids[:width]
            ids[row, : len(item)] = item
    return ids


def gather(enc, wanted, is_query, blocked):
    # Keep a sorted ID map to share the same tokenization across triples.
    wanted = np.unique(wanted)
    locations = np.full(int(wanted[-1]) + 1, -1, np.int32)
    locations[wanted] = np.arange(len(wanted), dtype=np.int32)
    width = 40 if is_query else 128
    target = np.zeros((len(wanted), width), np.uint16)
    hashes = np.zeros(len(wanted), "V16")
    ok = np.zeros(len(wanted), bool)
    names = ["queries"] if is_query else [f"passages{i}" for i in range(7)]
    col = "query" if is_query else "passage"
    for name in names:
        for batch in batches(name):
            raw = np.asarray(batch[col + "_id"], dtype=np.int64)
            inside = np.flatnonzero((raw >= 0) & (raw < len(locations)))
            i = inside[locations[raw[inside]] >= 0]
            if not len(i):
                continue
            write = locations[raw[i]]
            lines = [batch[col][j].strip() for j in i]
            digests = [key(t) for t in lines]
            hashes[write] = np.asarray(digests, "V16")
            ok[write] = [
                5 <= len(t) <= 30000 and d not in blocked
                for t, d in zip(lines, digests)
            ]
            target[write] = tokenize(enc.tok, lines, width)
        print("tokenized", name, int(ok.sum()), flush=True)
    if (hashes.view("<u8").reshape(-1, 2) == 0).all(axis=1).any():
        raise ValueError("missing source text")
    return target, locations, hashes, ok


def best(q, margin, neg, student_gap):
    # Smaller positive-minus-negative gap means a more confusing distractor.
    i = np.lexsort((neg, -margin, student_gap, q))
    return i[np.r_[True, np.diff(q[i]) != 0]]


@torch.inference_mode()
def mine(enc, qids, docs, q, p, n):
    table = torch.as_tensor(
        decode_planes(enc.codes) * enc.weights[:, None], device="cuda"
    )
    out = np.empty(len(q), dtype=np.float32)
    for i in range(0, len(q), 8192):
        part = slice(i, i + 8192)
        vec = []
        for matrix, ids in ((qids, q), (docs, p), (docs, n)):
            rows = torch.as_tensor(matrix[ids[part]].astype(np.int32), device="cuda")
            vec.append(
                F.normalize(F.embedding_bag(rows, table, mode="sum", padding_idx=0))
            )
        out[part] = (vec[0] * (vec[1] - vec[2])).sum(1).cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError("nonfinite similarities")
    return out


def save(name, q, p, n, groups, margin):
    np.savez(OUT / (name + ".npz"), q=q, p=p, n=n, groups=groups, margin=margin)
    print("saved", name, len(q), flush=True)


def prepare():
    OUT.mkdir(exist_ok=True)
    enc = reference()
    blocked = exclude()
    print("reserved normalized texts", len(blocked), flush=True)
    q, p, n, margin = candidates()
    queries, qi, qhash, qok = gather(enc, q, True, blocked)
    docs, di, dhash, dok = gather(enc, np.concatenate([p, n]), False, blocked)
    q, p, n = qi[q], di[p], di[n]
    # This split uses the same text-hash rule as the first Omni run.
    dev = qhash.view("<u2")[::8] % 64 == 0
    valid = (
        qok[q]
        & dok[p]
        & dok[n]
        & (dhash[n] != dhash[p])
        & (qhash[q] != dhash[p])
        & (qhash[q] != dhash[n])
    )
    # Exclude the entire development group from further training.
    held = valid & dev[q]
    for arr in (qhash[q[held]], dhash[p[held]], dhash[n[held]]):
        blocked.update(map(bytes, arr))
    reserved_doc = np.array([bytes(x) in blocked for x in dhash])
    reserved_q = np.array([bytes(x) in blocked for x in qhash])
    valid &= held | (~reserved_q[q] & ~reserved_doc[p] & ~reserved_doc[n])
    q, p, n, margin = q[valid], p[valid], n[valid], margin[valid]
    gaps = mine(enc, queries, docs, q, p, n)
    first = np.flatnonzero(np.r_[True, np.diff(q) != 0])
    hard = best(q, margin, n, gaps)
    assert np.array_equal(q[first], q[hard])
    _, unique = np.unique(qhash[q[first]], return_index=True)
    first, hard = first[unique], hard[unique]
    train = ~dev[q[first]]
    output = {
        "candidates": len(gaps),
        "training_queries": int(train.sum()),
        "dev_queries": int((~train).sum()),
        "changed": int((first[train] != hard[train]).sum()),
    }
    for name, idx in (
        ("control", first[train]),
        ("hard", hard[train]),
        ("dev", first[~train]),
    ):
        groups = (
            np.column_stack([qhash[q[idx]], dhash[p[idx]], dhash[n[idx]]])
            .view("<i8")[:, ::2]
            .copy()
        )
        save(name, queries[q[idx]], docs[p[idx]], docs[n[idx]], groups, margin[idx])
        output[name] = {
            "fraction_wrong_or_tied": float((gaps[idx] <= 1e-6).mean()),
            "mean_gap": float(gaps[idx].mean()),
            "teacher_margin": float(margin[idx].mean()),
        }
    print(output, flush=True)
    (OUT / "mining.json").write_text(json.dumps(output, indent=2))
    auxiliaries(enc, blocked)


def auxiliaries(enc, blocked):
    for name, limit in (("nli", 150000), ("quora", 95000), ("nli_dev", 10000)):
        seen = set()
        keep = []
        for b in batches(name):
            for x in zip(b["anchor"], b["positive"], b["negative"], strict=True):
                h = tuple(map(key, x))
                if (
                    len(set(h)) != 3
                    or h[0] in seen
                    or (name != "nli_dev" and blocked.intersection(h))
                ):
                    continue
                seen.add(h[0])
                keep.append((*x, h))
                if len(keep) >= limit:
                    break
            if len(keep) >= limit:
                break
        a, b, c, groups = zip(*keep)
        groups = np.asarray(groups, "V16").view("<i8")[:, ::2].copy()
        save(
            name,
            *(tokenize(enc.tok, list(x), 64) for x in (a, b, c)),
            groups,
            np.zeros(len(a), np.float32),
        )
    for split in ("train", "validation", "test"):
        data = []
        for b in batches("paws_" + split):
            for a, c, label in zip(
                b["sentence1"], b["sentence2"], b["label"], strict=True
            ):
                if split != "train" or not blocked.intersection((key(a), key(c))):
                    data.append((a, c, label))
        a, c, labels = zip(*data)
        np.savez(
            OUT / ("paws_" + split + ".npz"),
            a=tokenize(enc.tok, list(a), 128),
            b=tokenize(enc.tok, list(c), 128),
            labels=labels,
        )
        print("PAWS", split, len(labels), flush=True)


if __name__ == "__main__":
    prepare()
