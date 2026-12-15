"""Check the packed CPU index against independent NumPy rankings and Linux timing."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import time
import zipfile

import numpy as np

from time_cpu import proc_kib
from time_omni import percentile


def vectors(x):
    # Go emits the shortest JSON spelling that round-trips to float32.
    x = np.asarray(x, dtype=np.float32).astype(float)
    if x.ndim != 2 or x.shape[1] != 512 or not np.isfinite(x).all():
        raise ValueError("incorrect vector width or values")
    return x


def reference(x):
    maximum = np.abs(x).max(axis=1, keepdims=True)
    scale = np.minimum(maximum, 3 * np.sqrt(np.mean(x * x, axis=1, keepdims=True))) / 7
    scaled = np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)
    codes = np.rint(scaled).clip(-7, 7)
    nibble = codes.astype(np.int8).view(np.uint8) & 15
    packed = nibble[:, ::2] | (nibble[:, 1::2] << 4)
    norm = np.linalg.norm(codes, axis=1, keepdims=True)
    return packed.tobytes(), codes / np.maximum(1, norm)


def lines(xs):
    return "".join(x + "\n" for x in xs)


def run(cmd, texts, fail=False):
    p = subprocess.run(cmd, input=lines(texts), capture_output=True, text=True)
    if fail:
        if p.returncode != 1 or p.stdout or not p.stderr:
            raise AssertionError("expected diagnostic and clean failure")
        return
    p.check_returncode()
    return [json.loads(x) for x in p.stdout.splitlines()]


def verify(binary, model, path, docs, queries, top=10):
    cmd = [binary, "--model", model]
    expected = 76 + len(docs) * 256
    d = vectors(run(cmd, docs))
    q = vectors(run(cmd, queries))
    assert (len(d), len(q)) == (len(docs), len(queries))
    packed, dequant = reference(d)
    with zipfile.ZipFile(model) as z:
        meta = hashlib.sha256(z.read("meta.json")).digest()
    data = struct.pack("<8sI32s", b"EOSOQ4v1", 512, meta) + packed
    digest = hashlib.sha256(data).digest()
    assert run([*cmd, "--write-index", path], docs) == []
    assert path.stat().st_size == expected and path.read_bytes() == data + digest
    rows = run([*cmd, "--search-index", path, "--top", str(top)], queries)
    scores = (q @ dequant.T).clip(-1, 1)
    rank = np.argsort(-scores, axis=1, kind="stable")[:, :top]
    for hits, want, sc in zip(rows, rank, scores, strict=True):
        actual = [x["row"] for x in hits]
        if (
            len(actual) != len(want)
            or len(set(actual)) != len(want)
            or any(i < 0 or i >= len(d) for i in actual)
        ):
            raise ValueError("invalid ranking")
        np.testing.assert_allclose(
            [x["score"] for x in hits], sc[actual], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(sc[actual], sc[want], rtol=0, atol=1e-12)
        if actual != list(want):
            raise ValueError("unexpected tie order")
    result = dict(
        index_bytes=expected, index_sha256=sha(path), documents=len(d), queries=len(q)
    )
    return result, rank, np.argsort(-(q @ d.T), axis=1, kind="stable")[:, :top]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def smoke(binary, models, folder):
    model = models / "omni-563k-focus.omni"
    path = folder / "smoke.q4"
    docs = [
        "a cat chased the dog",
        "a dog chased the cat",
        "",
        "a cat chased the dog",
        "we cannot open this file",
        "we can open this file",
        "東 Café 👋 2031",
    ]
    queries = ["a cat chased the dog", "", "we cannot open this file"]
    record, rank, _ = verify(binary, model, path, docs, queries)
    assert rank[0, :2].tolist() == [0, 3] and rank[1].tolist() == list(range(len(docs)))
    read = ["--search-index", path]
    cmd = [binary, "--model", model]
    run([*cmd, "--write-index", path], docs, fail=True)
    pyz = run([binary, "--model", model.with_suffix(".pyz"), *read], queries)
    assert pyz == run([*cmd, *read], queries)
    run([binary, "--model", models / "omni-563k-sense.omni", *read], queries, fail=True)
    damaged = bytearray(path.read_bytes())
    damaged[-1] ^= 1
    path.write_bytes(damaged)
    run([*cmd, *read], queries, fail=True)
    fail = folder / "partial.q4"
    run([*cmd, "--write-index", fail], ["first", "x" * (4 << 20)], fail=True)
    assert not fail.exists() and not list(folder.glob(".eos-omni-*"))
    return record


def dataset(path):
    def load(p):
        result = {}
        for line in p.read_text().splitlines():
            row = json.loads(line)
            key = str(row["_id"])
            if key in result:
                raise ValueError("duplicate text")
            result[key] = " ".join(
                ((row.get("title") or "") + " " + row["text"]).split()
            )
        return result

    docs = load(path / "corpus.jsonl")
    queries = load(path / "queries.jsonl")
    lookup = {v: i for i, v in enumerate(docs)}
    expected = {}
    with (path / "qrels/test.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            q = row["query-id"]
            if float(row["score"]) > 0:
                if q in expected:
                    raise ValueError("multiple positives")
                expected[q] = lookup[row["corpus-id"]]
    if set(expected) != set(queries):
        raise ValueError("missing judgments")
    return docs, queries, expected


def measure(binary, model, path, root):
    docs, queries, expected = dataset(root)
    r, packed, full = verify(
        binary, model, path, list(docs.values()), list(queries.values())
    )
    r.update(
        model=sha(model),
        data={
            name: sha(root / name)
            for name in ("corpus.jsonl", "queries.jsonl", "qrels/test.tsv")
        },
    )
    for k, rank in (("float", full), ("q4", packed)):
        scores = {}
        for q, hits in zip(queries, rank, strict=True):
            ids = list(hits)
            scores[q] = (
                1 / math.log2(2 + ids.index(expected[q])) if expected[q] in ids else 0.0
            )
        r[k] = dict(ndcg=math.fsum(scores.values()) / len(scores), per_query=scores)
    print(root.name, model.name, r["float"]["ndcg"], r["q4"]["ndcg"], flush=True)
    return r


def timed(binary, model, path, n=10000, repeats=200, *, hybrid=False):
    rng = random.Random(12345)
    vocab = "solar panel electric gas power house grow garden light winter room day new save long week farm water field math class day apple bridge store adult window open sleep reader brown work game".split()
    docs = [" ".join(rng.choices(vocab, k=rng.randint(12, 40))) for _ in range(n)]
    queries = [" ".join(rng.sample(doc.split(), 5)) for doc in docs[: repeats + 1]]
    cmd = [binary, "--model", model]
    t = time.perf_counter()
    mode = ["--hybrid"] if hybrid else []
    assert run([*cmd, "--write-index", path, *mode], docs) == []
    build = time.perf_counter() - t
    assert path.stat().st_size == 76 + 256 * n
    lat = []
    t = time.perf_counter()
    with subprocess.Popen(
        [*cmd, "--search-index", path, "--top", "5"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as p:
        for i, question in enumerate(queries):
            if i:
                t = time.perf_counter()
            p.stdin.write(question + "\n")
            p.stdin.flush()
            line = p.stdout.readline()
            lat.append((time.perf_counter() - t) * 1000)
            hit = json.loads(line)
            assert len(hit) == 5 and len({x["row"] for x in hit}) == 5
            assert all(0 <= x["row"] < n and -1 <= x["score"] <= (1.200001 if hybrid else 1) for x in hit)
        hwm = proc_kib(p.pid, "VmHWM")
        p.stdin.close()
        assert p.wait() == 0
    first = lat.pop(0)
    return dict(
        documents=n,
        queries=len(lat),
        peak_kib=hwm,
        build_seconds=build,
        bytes=path.stat().st_size,
        index_sha256=sha(path),
        cold_ms=first,
        median_ms=percentile(lat, 0.50),
        p95_ms=percentile(lat, 0.95),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", type=Path, required=True)
    ap.add_argument("--arm-wrapper", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    binary = args.cli.resolve()
    os.environ.update(GOMAXPROCS="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        report = dict(
            executable=sha(binary),
            version=subprocess.check_output([binary, "--version"], text=True).strip(),
        )
        for name, cli in (("native", binary), ("arm", args.arm_wrapper)):
            if cli:
                sub = folder / name
                sub.mkdir()
                report[name] = smoke(cli.resolve(), args.models, sub)
                assert report[name] == report["native"]
                print(name, "verified", flush=True)
        report["tasks"] = {}
        if args.fixtures:
            for task in ("eos-code", "eos-code-semantic"):
                report["tasks"][task] = {}
                for model in sorted(args.models.glob("omni-563k-*.omni")):
                    path = folder / (task + "-" + model.stem + ".q4")
                    record = measure(binary, model, path, args.fixtures / task)
                    report["tasks"][task][model.name] = record
        report["speed"] = timed(
            binary, args.models / "omni-563k-focus.omni", folder / "speed.q4"
        )
        print(report["speed"], flush=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
