"""Check the data-only Go loader and Python portable encoder on the same compact file."""

import argparse
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np

from portable import Encoder
from verify_portable import PROBES


EXTRA = [
    "",
    "   ",
    "un\x00known",
    "👩‍💻🌐",
    "Café Cafe\u0301 / über / Æsir",
    "[CLS]café[SEP] [PAD][UNK][MASK]",
    "İstanbul 東京 韓国語 [mask]",
    "x" * 101,
    "naïve Ａ άβγ",
    "keep: beta, 90%+5",
    "test\twords",
    "abc\u200bdef",
    "Q4 arithmetic (#456)",
    "the same text " * 1025,
    "a [ABC [CLS] c",
    "one\ufffdtwo",
]


def verify(cli, archive, extra=()):
    texts = [*PROBES, *EXTRA, *extra]
    if any("\n" in s or "\r" in s for s in texts):
        raise ValueError("expected one text per line")
    raw = "".join(s + "\n" for s in texts).encode()

    def output(*opts):
        data = subprocess.check_output([cli, "--model", archive, *opts], input=raw)
        return [json.loads(s) for s in data.splitlines()]

    with zipfile.ZipFile(archive) as data:
        ordered = "pool.bin" in data.namelist()
    if ordered:
        from word_portable import Encoder as OrderedEncoder

        model = OrderedEncoder(archive)
    else:
        model = Encoder(archive)
    expected = [model.tok.encode(s, add_special_tokens=False).ids for s in texts]
    for i, (ids, want) in enumerate(zip(output("--tokens"), expected, strict=True)):
        if ids != want:
            raise ValueError(f"token mismatch at {i} on {texts[i][:80]!r}: {ids[:30]} vs {want[:30]}")
    vectors = np.asarray(output(), dtype=np.float64)
    reference = np.stack([model.embed(s) for s in texts]).astype(np.float64)
    np.testing.assert_allclose(vectors, reference, atol=2.0e-5, rtol=1.0e-5)
    mask = np.linalg.norm(reference, axis=1) > 0
    a, b = vectors[mask], reference[mask]
    cosine = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return {
        "model": str(archive),
        "dimension": vectors.shape[1],
        "cases": len(texts),
        "max_abs": float(np.max(abs(vectors - reference))),
        "min_cosine": float(cosine.min()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", type=Path, required=True)
    ap.add_argument("archives", nargs="+", type=Path)
    ap.add_argument("--lines", type=Path)
    args = ap.parse_args()
    extra = args.lines.read_text().splitlines() if args.lines else []
    for archive in args.archives:
        print(json.dumps(verify(args.cli.resolve(), archive, extra), allow_nan=False), flush=True)
