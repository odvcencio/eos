"""Check native hybrid scoring, task quality and speed without uploading any fixtures."""

import argparse
import json
import math
import os
from pathlib import Path
import tempfile

from verify_omni_index import dataset, run, sha, timed, vectors
import numpy as np
from word_portable import Encoder
from word_hybrid_checks import check, samples
from word_report import balanced


def reference_terms(enc, text):
    ids = enc.tok.encode(text, add_special_tokens=False).ids
    n = len(ids)
    if n == 0:
        return {}
    front, repeat, length = enc.params[:3]
    lead = min(1, max(0, (n - 8) / 24))
    pos = (n - 1 - 2 * np.arange(n)) / max(1, n - 1)
    counts = np.bincount(ids, minlength=8192)
    tf = 1 / (1 + (n / length) ** 2)
    mult = 1 / np.sqrt(counts[ids]) - 1
    padded = np.array([0, 0, *ids, 0])
    weights = enc.w[ids] * (1 + repeat * tf * mult + front * pos * lead)
    weights *= enc.adjust(
        enc.signs(padded),
        padded,
        pos,
        lead,
        tf,
        mult,
        np.arange(n),
        n,
        enc.coherence(counts),
    )

    def mix(v):
        v &= 0xFFFFFFFF
        for shift, factor in ((16, 0x85EBCA6B), (13, 0xC2B2AE35)):
            v = ((v ^ (v >> shift)) * factor) & 0xFFFFFFFF
        return v ^ (v >> 16)

    bins = {}
    boundaries = [0, *[j for j in range(1, n) if not enc.cont[ids[j]]], n]
    for a, b in zip(boundaries, boundaries[1:]):
        raw = sum(mix(tok ^ (i * 0x9E3779B1)) for i, tok in enumerate(ids[a:b], 1))
        key = mix(raw) % 65535 + 1
        weight = np.linalg.norm(weights[a:b]) * (1 + 0.6 * np.mean(enc.idf[ids[a:b]]))
        if weight > 0:
            bins[key] = bins.get(key, 0) + weight
    top = sorted(bins, key=lambda v: (-bins[v], v))[:32]
    total = sum(bins[k] for k in top)
    return {k: bins[k] / total for k in top}


def verify_scores(binary, model):
    docs, queries = samples()
    enc = Encoder(model)
    prefix = [binary, "--model", model]
    x = vectors(run(prefix, docs))
    q = vectors(run(prefix, queries))
    scale = np.minimum(np.abs(x).max(1), 3 * np.sqrt((x * x).mean(1)))[:, None] / 3
    codes = np.rint(np.divide(x, scale, out=np.zeros_like(x), where=scale > 0)).clip(
        -3, 3
    )
    bits = (codes.astype(np.int8)[:, :, None] >> np.arange(3)) & 1
    body = np.packbits(bits.reshape(len(docs), -1), axis=1, bitorder="little")
    tags = np.zeros((len(docs), 32), dtype="<u2")
    for i, doc in enumerate(docs):
        keys = sorted(reference_terms(enc, doc))
        tags[i, : len(keys)] = keys
    ref = b"".join(a.tobytes() + b.tobytes() for a, b in zip(body, tags, strict=True))
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "reference.h3"
        run([*prefix, "--hybrid", "--write-index", path], docs)
        if path.read_bytes()[44:-32] != ref:
            raise ValueError("native hybrid encoding disagrees with NumPy")
        actual = run([*prefix, "--search-index", path, "--top", "100"], queries)
    # Compute the integer-code dot product before dividing by its norm.
    # Normalizing coordinates first can turn exact ties into epsilon gaps.
    distances = (q @ codes.T) / np.linalg.norm(codes, axis=1).clip(1)
    ranks = np.argsort(-distances, axis=1, kind="stable")[:, :100]
    error = 0.0
    for i, items in enumerate(actual):
        tokens = reference_terms(enc, queries[i])
        predicted = {
            int(d): distances[i, d] + 0.2 * sum(tokens.get(int(t), 0) for t in tags[d])
            for d in ranks[i]
        }
        if sorted(predicted, key=lambda d: (-predicted[d], d)) != [
            r["row"] for r in items
        ]:
            raise ValueError("incorrect reranking")
        error = max(error, max(abs(predicted[h["row"]] - h["score"]) for h in items))
    if error > 1e-9:
        raise ValueError("score mismatch")
    return dict(bytes=len(ref), hits=len(actual) * 100, max_error=error)


def evaluate(cli, models, task, tmp):
    docs, queries, expected = dataset(task)
    results = {}
    hashes = {}
    for name, model in models.items():
        for mode, flags in (("q4", []), ("hybrid", ["--hybrid"])):
            prefix = [cli, "--model", model]
            key = name + "-" + mode
            file = tmp / (task.name + "-" + key)
            run([*prefix, "--write-index", file, *flags], docs.values())
            assert file.stat().st_size == 76 + 256 * len(docs)
            hashes[key] = sha(file)
            hits = run(
                [*prefix, "--search-index", file, "--top", "10"], queries.values()
            )
            scores = {}
            for q, items in zip(queries, hits, strict=True):
                ids = [v["row"] for v in items]
                assert len(set(ids)) == len(ids) == 10
                assert all(0 <= i < len(docs) for i in ids)
                assert sorted(items, key=lambda v: (-v["score"], v["row"])) == items
                scores[q] = (
                    1 / math.log2(2 + ids.index(expected[q]))
                    if expected[q] in ids
                    else 0.0
                )
            results[key] = {task.name: scores}
    report = balanced(results, reference="focus-q4")
    if "refined-q4" in results:
        extra = balanced(
            {k: v for k, v in results.items() if k.startswith("refined-")},
            reference="refined-q4",
        )
        report["comparisons"].update(extra["comparisons"])
    print(task.name, report["macro"], flush=True)
    return dict(scores=results, comparison=report, index_sha256=hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("cli", "models", "fixtures", "reference", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm-wrapper", type=Path)
    p.add_argument("--trials", type=Path)
    args = p.parse_args()
    os.environ.update(GOMAXPROCS="1", CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="")
    models = {
        k: args.models / ("omni-563k-" + k + ".omni")
        for k in ("focus", "refined", "sense")
    }
    if args.trials:
        for f in args.trials.glob("omni-563k-*.omni"):
            models[f.stem.removeprefix("omni-563k-")] = f
    for binary in [args.cli, args.arm_wrapper]:
        if binary:
            check(binary, models["focus"], args.reference)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        report = dict(
            runtime=sha(args.cli),
            parity=verify_scores(args.cli, models["focus"]),
            models={k: sha(v) for k, v in models.items()},
            timings=[],
            code={},
        )
        for task in ("eos-code", "eos-code-semantic"):
            report["code"][task] = evaluate(
                args.cli, models, args.fixtures / task, root
            )
        for i in range(4):
            for hybrid in [False, True][:: (-1) ** i]:
                stats = timed(
                    args.cli,
                    models["focus"],
                    root / f"timed-{i}-{hybrid}",
                    hybrid=hybrid,
                )
                report["timings"].append(dict(hybrid=hybrid, **stats))
                print("timed", i, hybrid, stats["median_ms"], flush=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
