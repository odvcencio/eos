"""Build the independent retrieval data. Text from the test sets only enters the exclusion list."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import string
import zipfile

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers

from beir import ARCHIVES, load

OUT = Path("retrieval")
SEED = 81
LENGTHS = [32, 104, 104]
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
# name: (query, positive, optional negative, row limit)
PAIRS = {
    "nq": ("query", "answer", "", 100000),
    "nli": ("anchor", "positive", "negative", 235000),
    "stack": ("title1", "title2", "", 235000),
    "quora": ("anchor", "positive", "negative", 85000),
    "goo": ("question", "answer", "", 580000),
    "titles": ("title", "abstract", "", 315000),
    "csn": ("comment", "code", "", 220000),
    "amazon": ("query", "answer", "", 125000),
}


def digest(text):
    return hashlib.blake2b(" ".join(text.lower().split()).encode(), digest_size=16).digest()


def excluded():
    blocked = set()
    for key in ARCHIVES:
        queries, docs, _ = load(key)
        blocked.update(map(digest, queries.values()))
        blocked.update(map(digest, docs.values()))
        with zipfile.ZipFile(Path("public") / (key + ".zip")) as archive:
            for row in archive.open(key + "/corpus.jsonl"):
                blocked.add(digest(json.loads(row)["text"]))
    return blocked


def batches(name, columns):
    file = pq.ParquetFile(f"public/{name}.parquet")
    for batch in file.iter_batches(8192, columns=columns):
        yield batch.to_pydict()


def marco():
    # Select one close, positively scored BERT-ensemble negative per query.
    table = pq.read_table("public/pairs.parquet")
    q, p, n = [table[key].cast("int32").to_numpy() for key in ("query_id", "positive_id", "negative_id")]
    scores = np.asarray(table["score"], np.float32)
    candidates = np.flatnonzero((scores > 2) & (p != n))
    priority = np.lexsort((np.abs(scores[candidates] - 5), q[candidates]))
    ordered = candidates[priority]
    idx = ordered[np.r_[True, q[ordered[1:]] != q[ordered[:-1]]]]
    wanted = set(np.concatenate([p[idx], n[idx]]).tolist())
    passages = {}
    for shard in range(7):
        for batch in batches("passages" + str(shard), ["passage_id", "passage"]):
            for raw, text in zip(batch["passage_id"], batch["passage"]):
                if int(raw) in wanted:
                    passages[int(raw)] = text
    queries = {}
    for batch in batches("queries", ["query_id", "query"]):
        queries.update((int(k), s) for k, s in zip(batch["query_id"], batch["query"]))
    for i in idx:
        yield queries[q[i]], passages[p[i]], passages[n[i]], float(scores[i])


def pairs(name, keys):
    a, b, c = keys
    for batch in batches(name, [a, b] + ([c] if c else [])):
        for s, p, n in zip(batch[a], batch[b], batch[c] if c else [""] * len(batch[a])):
            if s and p and (not c or n):
                yield s, p, n, 0.0


def prepare():
    blocked = excluded()
    seen = set()
    rows = []
    dev = []
    # Reserve matched development triples and block their entire text across training sources.
    for s, p, n, v in pairs("nli_dev", ("anchor", "positive", "negative")):
        group = {digest(t) for t in (s, p, n)}
        if len(group) == 3 and not blocked.intersection(group):
            dev.append(("nli", s, p, n, v))
            blocked.update(group)
    for name in ["marco", *PAIRS]:
        source = marco() if name == "marco" else pairs(name, PAIRS[name][:3])
        cap = 450000 if name == "marco" else PAIRS[name][3]
        used = 0
        for s, p, n, v in source:
            s, p, n = (t.strip() for t in (s, p, n))
            if min(len(s), len(p)) < 5 or max(len(s), len(p), len(n)) > 30000:
                continue
            group = [digest(t) for t in (s, p, n) if t]
            if group[0] in seen or len(set(group)) < len(group) or blocked.intersection(group):
                continue
            if name == "marco" and len(dev) < 12000 and int.from_bytes(group[0][:2], "little") % 64 == 0:
                dev.append((name, s, p, n, v))
                blocked.update(group)
                continue
            seen.add(group[0])
            rows.append((name, s[:800], p[:2500], n[:2500], v))
            used += 1
            if used == cap:
                break
        print("selected", name, used)
    # Remove training examples with a passage subsequently reserved for development.
    rows = [r for r in rows if not any(digest(x) in blocked for x in r[1:4] if x)]
    np.random.default_rng(SEED).shuffle(rows)
    for key, collection in [("train", rows), ("dev", dev)]:
        hasher = hashlib.sha256()
        with (OUT / f"{key}.jsonl").open("wb") as f:
            for row in collection:
                s = (json.dumps(row, ensure_ascii=False) + "\n").encode()
                f.write(s)
                hasher.update(s)
        stats = {
            "length": len(collection),
            "counts": dict(Counter(r[0] for r in collection)),
            "sha256": hasher.hexdigest(),
        }
        print(key, stats)
        (OUT / f"{key}.json").write_text(json.dumps(stats, indent=2))


def rows(split):
    with (OUT / f"{split}.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


def tokenizer(vocab):
    tok = Tokenizer(models.WordPiece({w: i for i, w in enumerate(vocab)}, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True, strip_accents=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return tok


def fit_vocab(size):
    from itertools import islice

    tok = tokenizer([])
    alphabet = sorted(set(string.ascii_lowercase + string.digits + string.punctuation))
    trainer = trainers.WordPieceTrainer(
        vocab_size=size,
        min_frequency=3,
        show_progress=False,
        initial_alphabet=alphabet,
        limit_alphabet=1100,
        special_tokens=SPECIALS,
    )
    tok.train_from_iterator(
        (s[:450] for row in islice(rows("train"), 180000) for s in row[1:4] if s), trainer=trainer
    )
    vocab = SPECIALS + sorted(set(tok.get_vocab()) - set(SPECIALS))
    if len(vocab) != size or not set(alphabet) <= set(vocab):
        raise ValueError("invalid vocabulary")
    return vocab


def encode(split, folder, vocab):
    from itertools import islice

    count = json.loads((OUT / (split + ".json")).read_text())["length"]
    tok = tokenizer(vocab)
    data = np.lib.format.open_memmap(folder / f"{split}.npy", "w+", "<u2", (count, sum(LENGTHS)))
    margins = np.zeros(count, np.float32)
    groups = np.zeros((count, 3), np.int64)
    df = np.zeros(len(vocab), np.int64)
    total = 0
    iterator = rows(split)
    pos = 0
    while batch := list(islice(iterator, 2048)):
        texts = [s for row in batch for s in row[1:4]]
        enc = tok.encode_batch_fast(texts, add_special_tokens=False)
        offsets = np.cumsum([0] + LENGTHS)
        for i, ex in enumerate(enc):
            j, col = divmod(i, 3)
            ids = ex.ids[: LENGTHS[col]]
            if ids:
                data[pos + j, offsets[col] : offsets[col] + len(ids)] = ids
                groups[pos + j, col] = int.from_bytes(digest(texts[i])[:8], "little", signed=True)
                total += 1
        # Exact DF for truncated inputs, with one unique key per (example, column, word).
        for lo, hi in zip(offsets, offsets[1:]):
            b = data[pos : pos + len(batch), lo:hi].astype(np.int64)
            active = np.unique(b + len(vocab) * np.arange(len(batch))[:, None]) % len(vocab)
            df += np.bincount(active, minlength=len(vocab))
        margins[pos : pos + len(batch)] = [row[4] for row in batch]
        pos += len(batch)
        if pos % 262144 == 0:
            print("encoded", pos)
    assert pos == count
    data.flush()
    np.save(folder / (split + "-groups.npy"), groups)
    np.save(folder / (split + "-margins.npy"), margins)
    if split == "train":
        np.save(folder / "df.npy", df)
        (folder / "total.txt").write_text(str(total))


def run(size):
    if not 256 <= size <= 65535:
        raise ValueError("expected a uint16 vocabulary")
    folder = OUT / str(size)
    folder.mkdir(exist_ok=True)
    path = folder / "vocab.txt"
    if not path.exists():
        path.write_text("\n".join(fit_vocab(size)) + "\n")
    vocab = path.read_text().splitlines()
    assert len(vocab) == size
    print("vocab", len(vocab), hashlib.sha256(path.read_bytes()).hexdigest())
    encode("dev", folder, vocab)
    encode("train", folder, vocab)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=32768)
    parser.add_argument("--reuse-data", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.reuse_data:
        prepare()
    run(args.vocab)
