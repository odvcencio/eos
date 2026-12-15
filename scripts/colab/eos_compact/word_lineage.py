"""Recreate the original public text split to audit later evaluation sets."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from prepare_retrieval import digest, prepare, ARCHIVES


SPLITS = {
    "train": "3704639da5fce798dd13571696e3d56ef275cc7d88fc9e40b5793c43d7b730bc",
    "dev": "7f738df1967e10489bfc81d77bf51676451728eba6fee905022666e7360f428d",
}


def link(root):
    """Reuse only the exact same public bytes for the original run."""
    root.mkdir(exist_ok=True)
    public = root / "public"
    public.mkdir(exist_ok=True)
    original = json.loads(Path("retrieval_data.json").read_text())
    study = json.loads(Path("word_data.json").read_text())
    reuse = [f"{k}.parquet" for k, item in original.items() if item == study.get(k)]
    for name in reuse + [d + ".zip" for d in ARCHIVES]:
        path = public / name
        if not path.exists():
            os.link(Path("public") / name, path)


def reconstruct():
    from concurrent.futures import ThreadPoolExecutor
    from fetch import fetch

    # Run this in a dedicated process. The original preparation code
    # expects a different MS MARCO shard at public/pairs.parquet.
    root = Path("lineage")
    link(root)
    source = json.loads(Path("retrieval_data.json").read_text())
    os.chdir(root)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, source.items()))
    Path("retrieval").mkdir(exist_ok=True)
    prepare()
    for split, expected in SPLITS.items():
        data = Path(f"retrieval/{split}.jsonl")
        with data.open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == expected

        def identifiers():
            with data.open(encoding="utf-8") as f:
                for line in f:
                    for text in json.loads(line)[1:4]:
                        if text:
                            yield int.from_bytes(
                                digest(text)[:8], "little", signed=True
                            )

        ids = np.unique(np.fromiter(identifiers(), dtype=np.int64))
        np.save(split + ".npy", ids)
        print("verified", split, expected, len(ids), flush=True)


if __name__ == "__main__":
    reconstruct()
