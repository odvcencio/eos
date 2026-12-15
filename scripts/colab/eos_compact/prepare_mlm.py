"""Pack an independent, document-split masked language modelling corpus for the encoder."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from prepare_retrieval import OUT, SPECIALS, digest, excluded, rows, tokenizer

ROOT = OUT / "32768"
DEST = ROOT / "mlm"
# Source fields and maximum millions of tokens. No benchmark text is added.
CORPUS = {
    "simple": (["text"], 80),
    "wiki": (["text"], 155),
    "edu": (["text"], 300),
    "cosmo": (["text"], 200),
    "titles": (["title", "abstract"], 80),
    "goo": (["question", "answer"], 65),
    "csn": (["comment", "code"], 35),
}


def prepare():
    vocab = (ROOT / "vocab.txt").read_text().splitlines()
    assert len(vocab) == 32768 and vocab[: len(SPECIALS)] == SPECIALS
    tok = tokenizer(vocab)
    blocked = excluded()
    for row in rows("dev"):
        blocked.update(digest(text) for text in row[1:4] if text)
    seen = set()
    DEST.mkdir(exist_ok=True)
    report = {"sources": {}, "vocab_sha256": hashlib.sha256((ROOT / "vocab.txt").read_bytes()).hexdigest()}
    with (DEST / "train.bin").open("wb") as train, (DEST / "dev.bin").open("wb") as dev:
        for name, (cols, millions) in CORPUS.items():
            start, hold = train.tell(), dev.tell()
            n = 0
            source = pq.ParquetFile(Path("public") / (name + ".parquet"))
            for batch in source.iter_batches(batch_size=256, columns=cols):
                raw, split = [], []
                for parts in zip(*[batch.column(col).to_pylist() for col in cols]):
                    parts = [p.strip() for p in parts if p]
                    text = "\n".join(parts)[:24000]
                    if len(text) < 50:
                        continue
                    h = digest(text)
                    if (
                        h in blocked
                        or h in seen
                        or (len(parts) > 1 and any(digest(p) in blocked for p in parts))
                    ):
                        continue
                    seen.add(h)
                    n += 1
                    raw.append(text)
                    split.append(int.from_bytes(h[:4], "little") % 512 == 0)
                flat = [[], []]
                for enc, reserved in zip(tok.encode_batch_fast(raw, add_special_tokens=False), split):
                    flat[reserved].extend(enc.ids)
                    flat[reserved].append(3)
                for seq, stream in zip(flat, [train, dev]):
                    stream.write(np.asarray(seq, dtype="<u2").tobytes())
                if (train.tell() - start) // 2 >= millions * 1_000_000:
                    break
            stats = {"docs": n, "train": (train.tell() - start) // 2, "dev": (dev.tell() - hold) // 2}
            report["sources"][name] = stats
            print(name, stats)
    for name in ["train", "dev"]:
        with (DEST / f"{name}.bin").open("rb") as stream:
            report[name + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    (DEST / "sizes.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    prepare()
