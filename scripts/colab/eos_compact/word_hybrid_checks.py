"""Generate public synthetic hybrid search checks or replay them on a Linux kit."""

import argparse
import json
from pathlib import Path
import random
import subprocess
import tempfile


def samples():
    rng = random.Random(18372)
    vocab = (
        "How is the system able to recover from corrupted storage data structures "
        "where can a battery powered electric car find solar panel energy in summer "
        "common words dog chased cat house water warm cold avoid unexpected "
        "programming languages search indexing R2D2 12903 multiple-tokens "
        "Naïve café XYZ_55 interstellar something Washington air pollution "
        "learning prevention known unknown vacuum refund tax utility phone "
        "workflows biological topology gardens plants snow flower power light"
    ).split()
    docs = ["", "a", "x " * 64, "interest in music", "the café opened at 08:23"]
    docs += [" ".join(rng.choices(vocab, k=rng.randint(6, 96))) for _ in range(251)]
    queries = ["", "a", "café", "solar energy", "refund problems", "unknown structure"]
    queries += [" ".join(rng.sample(vocab, 6)) for _ in range(50)]
    return docs, queries


def reference():
    import torch
    from word_bench import packed, chunks
    from word_gain import write_json
    from word_rotate import Center
    from word_sketch import features, rerank

    torch.set_float32_matmul_precision("highest")
    with torch.inference_mode():
        enc = Center()
        docs, queries = samples()

        def encode(text):
            return features(
                enc, ((ids, n) for _, _, ids, n in chunks(packed(enc.tok, text)))
            )

        a, b = encode(queries), encode(docs)
        ranks = rerank(a, b, lambda sub, top: top, [0.2])["3"][0.2]
        write_json(
            "sketch-fixture.json",
            dict(
                tags=[sorted(x for x in row if x) for row in b[1].tolist()],
                top=ranks.tolist(),
            ),
        )


def check(cli, model, fixture):
    expected = json.loads(fixture.read_text())
    docs, queries = samples()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.h3"

        def call(flags, text):
            return subprocess.check_output(
                [cli.resolve(), "--model", model, *flags],
                input="".join(x + "\n" for x in text).encode(),
            )

        call(["--write-index", path, "--hybrid"], docs)
        index = path.read_bytes()
        assert index[:8] == b"EOSOH3v1" and len(index) == 76 + 256 * len(docs)
        tags = []
        for i in range(len(docs)):
            pos = 44 + i * 256 + 192
            words = [
                int.from_bytes(index[j : j + 2], "little")
                for j in range(pos, pos + 64, 2)
            ]
            tags.append([w for w in words if w])
        hits = call(["--search-index", path, "--top", "10"], queries)
        top = [[r["row"] for r in json.loads(line)] for line in hits.splitlines()]
        result = dict(tags=tags, top=top)
        for name, values in result.items():
            diff = [
                i
                for i, (x, y) in enumerate(zip(values, expected[name], strict=True))
                if x != y
            ]
            print(name, len(values), "differences", len(diff), diff[:10])
        if result != expected:
            raise ValueError("synthetic reference mismatch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args()
    if args.cli:
        check(args.cli, args.model, args.fixture)
    else:
        reference()
