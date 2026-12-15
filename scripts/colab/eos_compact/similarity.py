"""Symmetric cosine transfer. All models are frozen before loading either test set."""

import gc
import gzip
import json
from pathlib import Path

import numpy as np

from run import digest

SIZES = {"stsb": 1379, "sickr": 9927}


def spearman(gold, predictions, keep):
    from scipy.stats import spearmanr

    y = np.asarray(gold, dtype=np.float64)
    x = np.asarray(predictions, dtype=np.float64)
    mask = np.asarray(keep)
    if y.ndim != 1 or x.shape != y.shape or mask.shape != y.shape or mask.dtype != bool:
        raise ValueError("invalid similarity inputs")
    if (
        not (np.isfinite(x).all() and np.isfinite(y).all())
        or min(np.unique(x[mask]).size, np.unique(y[mask]).size) < 2
    ):
        raise ValueError("need finite, nonconstant observations")
    return float(spearmanr(x[mask], y[mask]).statistic)


def corpus():
    from held_out import identifier

    groups = np.load("retrieval/32768/train-groups.npy", mmap_mode="r")
    known = np.unique(groups)
    tasks = {}
    for name, count in SIZES.items():
        with gzip.open(f"public/{name}.jsonl.gz", "rt", encoding="utf-8") as f:
            pairs = [json.loads(line) for line in f]
        if len(pairs) != count:
            raise ValueError(f"changed test split for {name}")
        texts = list(dict.fromkeys(x[key] for x in pairs for key in ("sentence1", "sentence2")))
        ids = {s: i for i, s in enumerate(texts)}
        left, right = ([ids[x[k]] for x in pairs] for k in ("sentence1", "sentence2"))
        overlap = np.isin([identifier(s) for s in texts], known, kind="sort")
        keep = ~(overlap[left] | overlap[right])
        tasks[name] = (texts, left, right, [float(x["score"]) for x in pairs], keep)
        print(name, len(keep), int(keep.sum()))
    return tasks


def score(encode, task):
    texts, left, right, labels, keep = task
    output = encode(texts)
    if output.ndim != 2 or output.shape[0] != len(texts):
        raise ValueError("incomplete embeddings")
    predictions = (output[left] * output[right]).sum(1).cpu().numpy()
    return {
        "n": len(labels),
        "clean_n": int(keep.sum()),
        "spearman": spearman(labels, predictions, np.ones_like(keep)),
        "clean_spearman": spearman(labels, predictions, keep),
    }


def run():
    import torch
    import torch.nn.functional as F
    from bench_encoders import frozen_encoder as contextual
    from bench_tiny import frozen_encoder as static
    from bench_static import encode_raw
    from calibrate_scales import MODELS, original
    from low_bits import read_table
    from portable import Encoder

    def tables(path):
        rows = read_table(path)
        tok = Encoder(path).tok

        def encode(texts):
            tokens, offsets = encode_raw(tok, texts)
            return F.normalize(F.embedding_bag(tokens, rows, offsets, mode="sum"))

        return encode, {"sha256": digest(path), "bytes": path.stat().st_size}

    tasks = corpus()
    results = {}

    def record(name, encoder):
        encode, meta = encoder
        results[name] = {**meta, "scores": {k: score(encode, v) for k, v in tasks.items()}}
        print(name, results[name]["scores"])

    with torch.inference_mode():
        for v, d in MODELS:
            record(f"{v}/{d}", tables(original(v, d)))
        for key in ("potion2", "potion8", "staticmrl", "minilm", "bge", "qwen"):
            record(key, (static if key in ("potion2", "potion8", "staticmrl") else contextual)(key))
            gc.collect()
            torch.cuda.empty_cache()
    Path("similarity.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
