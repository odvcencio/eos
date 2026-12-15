"""Evaluate frozen Q4 student exports and compare the same queries with larger encoders."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from beir import ARCHIVES, load, measure
from prepare_retrieval import OUT, tokenizer

REFS = ("minilm", "bge", "qwen")


def encode_raw(tokenizer, texts):
    lengths, items = [], []
    for start in range(0, len(texts), 1024):
        batch = tokenizer.encode_batch_fast(texts[start : start + 1024], add_special_tokens=False)
        for enc in batch:
            ids = enc.ids
            lengths.append(len(ids))
            items.extend(ids)
    return (
        torch.tensor(items, device="cuda", dtype=torch.int32),
        torch.tensor(np.cumsum([0] + lengths[:-1]), device="cuda", dtype=torch.int32),
    )


def student_table(folder):
    values = load_file(folder / "eos_static_embedder.safetensors", device="cuda")
    m = values["token_embeddings.weight"]
    assert torch.allclose(m.abs().max(), m.new_tensor(1.0))
    matrix = (m * 7).round().clamp(-7, 7) / 7.0
    return matrix * values["token_weights"][:, None]


def paired(current, control):
    if set(current) != set(control):
        raise ValueError("different query sets")
    delta = np.array([current[k] - control[k] for k in sorted(current)], dtype=np.float64)
    boot = np.random.default_rng(1042).choice(delta, (5000, len(delta))).mean(axis=1)
    return {"delta": float(delta.mean()), "ci95": np.quantile(boot, [0.025, 0.975]).tolist()}


@torch.inference_mode()
def bench(
    folder, names, *, archives=ARCHIVES, out=None, refs=Path("."), mask_self=False, reader=student_table
):
    vocab = (folder / "vocab.txt").read_text().splitlines()
    tok = tokenizer(vocab)
    report = {name: {} for name in names}
    controls = {ref: json.loads((refs / f"ref-{ref}.json").read_text()) for ref in REFS}
    for ds in archives:
        queries, docs, rel = load(ds)
        qin = encode_raw(tok, [queries[k] for k in rel])
        din = encode_raw(tok, list(docs.values()))
        for name in names:
            table = reader(folder / name)

            def encode(x):
                return F.normalize(F.embedding_bag(x[0], table, x[1], mode="sum"))

            scores = measure(encode(qin), encode(din), docs, rel, mask_self=mask_self)
            scores["paired"] = {
                ref: paired(scores["per_query"], ctl["scores"][ds]["per_query"])
                for ref, ctl in controls.items()
            }
            report[name][ds] = scores
            print(ds, name, round(scores["ndcg@10"], 5), round(scores["recall@10"], 5))
    for name, results in report.items():
        ((out or folder) / f"bench-{name}.json").write_text(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--vocab", type=int, default=32768)
    parser.add_argument("students", nargs="+")
    args = parser.parse_args()
    bench(OUT / str(args.vocab), args.students)
