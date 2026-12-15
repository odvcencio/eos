"""A second retrieval suite. Freeze comparisons before inspecting any of its scores."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from beir import HELD_OUT, load, measure
from bench_encoders import evaluate as contextual
from bench_static import bench
from bench_tiny import evaluate as static
from prepare_retrieval import OUT, digest
from publicref import refs
from run import SECONDARY as STUDENTS, NANO_MODELS, SMALL_VOCABS


RESULTS = Path("held_out")
ROOT = OUT / "32768"

STATIC = ("potion2", "potion8", "staticmrl")
CONTEXTUAL = ("minilm", "bge", "qwen")


def identifier(text):
    # The training pipeline saves the same signed 64-bit digest for every
    # nonempty query and document before truncation, including hard negatives.
    return int.from_bytes(digest(text)[:8], "little", signed=True)


def overlap():
    known = np.unique(
        np.concatenate([np.load(ROOT / f"{s}-groups.npy", mmap_mode="r").ravel() for s in ("train", "dev")])
    )

    def matches(items):
        ids = list(items)
        key = np.fromiter((identifier(items[i]) for i in ids), dtype=np.int64)
        found = np.isin(key, known, kind="sort")
        return {k for k, seen in zip(ids, found, strict=True) if seen}

    output = {}
    for name in HELD_OUT:
        q, docs, rel = load(name)
        queries = matches({qid: q[qid] for qid in rel})
        hits = matches(docs)
        with zipfile.ZipFile(Path("public") / (name + ".zip")) as z:
            plain = {str(r["_id"]): r["text"] for r in map(json.loads, z.open(name + "/corpus.jsonl"))}
        hits.update(matches(plain))
        missing = [qid for qid, row in rel.items() if any(key not in docs for key in row)]
        affected = queries | {qid for qid, row in rel.items() if hits.intersection(row)}
        output[name] = {
            "queries": len(rel),
            "documents": len(docs),
            "queries_seen": len(queries),
            "docs_seen": len(hits),
            "missing_positive_queries": missing,
            "exclude_from_clean": sorted(affected),
            "identical_ids_masked": len(set(rel).intersection(docs)),
        }
        print(name, len(rel), len(queries), len(hits), len(affected))
        del q, docs, rel, plain
    return output


def test_mask():
    q = torch.tensor([[1.0, 0.0]])
    docs = dict.fromkeys(["self", "first", "gold", *map(str, range(12))])
    d = torch.tensor([[1.0, 0.0], [0.8, 0.6], [0.8, 0.6]] + [[0.0, 1.0]] * 12)
    rel = {"self": {"gold": 1.0}}
    result = measure(q, d, docs, rel, mask_self=True)
    assert np.isclose(result["ndcg@10"], 1 / np.log2(3)) and result["recall@10"] == 1.0
    absent = measure(q, d, docs, {"self": {"absent": 1.0}}, mask_self=True)
    assert absent["ndcg@10"] == 0 and absent["recall@10"] == 0 and absent["missing_positives"] == 1
    try:
        measure(q, d, docs, {"self": {"self": 1.0}}, mask_self=True)
    except ValueError:
        return
    raise AssertionError("unexpected self judgment")


def run(mode):
    RESULTS.mkdir(exist_ok=True)
    protocol = {
        "students": list(STUDENTS),
        "archives": HELD_OUT,
        "controls": {name: refs()[name]["revision"] for name in STATIC + CONTEXTUAL},
        "metric": "linear nDCG@10, mask identical document id, stable corpus order",
    }
    path = RESULTS / "protocol.json"
    if mode == "audit":
        test_mask()
        if not path.exists():
            path.write_text(json.dumps(protocol, indent=2))
    if json.loads(path.read_text()) != protocol:
        raise ValueError("changed evaluation protocol")
    if mode == "audit":
        (RESULTS / "overlap.json").write_text(json.dumps(overlap(), indent=2))
        return
    options = {"archives": HELD_OUT, "out": RESULTS, "mask_self": True}
    if mode == "smaller":
        # Later exploratory comparisons are recorded separately. Their
        # inclusion cannot change the initial, frozen evaluation protocol.
        for vocab in SMALL_VOCABS:
            folder = RESULTS / str(vocab)
            folder.mkdir(exist_ok=True)
            bench(
                OUT / str(vocab),
                NANO_MODELS[2:],
                archives=HELD_OUT,
                out=folder,
                refs=RESULTS,
                mask_self=True,
            )
        return
    if mode == "students":
        checksums = {}
        for name in STUDENTS:
            files = ("eos_static_embedder.safetensors", "tokenizer.json", "vocab.json")
            checksums[name] = {p: hashlib.sha256((ROOT / name / p).read_bytes()).hexdigest() for p in files}
        (RESULTS / "exports.json").write_text(json.dumps(checksums, indent=2))
        bench(ROOT, STUDENTS, refs=RESULTS, **options)
        return
    for name in STATIC if mode == "static" else (mode,):
        metric = static if name in STATIC else contextual
        metric(name, **options)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["audit", "static", *CONTEXTUAL, "students", "smaller"])
    run(ap.parse_args().mode)
