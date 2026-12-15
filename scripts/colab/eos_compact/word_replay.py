"""Stratified replay of the published first-stage training inputs."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from word_lineage import SPLITS
from word_prepare import OUT, exclude, key, reference, texts, tokenize


def replay(cap=43008):
    blocked = exclude()
    for name in ("neg_queries", "neg_corpus"):
        blocked.update(key(v) for _, v in texts(name))
    with np.load(OUT / "dev.npz") as f:
        dev = set(f["groups"].ravel())
    rows = defaultdict(list)
    dataset = Path("lineage/retrieval/train.jsonl")
    with dataset.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SPLITS["train"]:
            raise ValueError("original training data changed")
    tok = reference().tok
    # The original corpus is already shuffled with seed 81.
    with dataset.open(encoding="utf-8") as f:
        for line in f:
            source, q, p, _, _ = json.loads(line)
            if len(rows[source]) >= cap:
                if len(rows) == 9 and all(len(v) == cap for v in rows.values()):
                    break
                continue
            names = (key(q), key(p))
            if blocked.intersection(names):
                continue
            hashes = tuple(int.from_bytes(v[:8], "little", signed=True) for v in names)
            if dev.intersection(hashes):
                continue
            rows[source].append((q, p, hashes))
    if len(rows) != 9 or not all(len(t) == cap for t in rows.values()):
        raise ValueError("not enough source examples")
    for name, items in sorted(rows.items()):
        a, b, g = zip(*items)
        q = tokenize(tok, list(a), 48)
        p = tokenize(tok, list(b), 160)
        np.savez(
            OUT / ("replay-" + name + ".npz"),
            q=q,
            p=p,
            groups=np.asarray(g, dtype=np.int64),
        )
        print(name, len(q), int((p != 0).sum()), flush=True)


if __name__ == "__main__":
    replay()
