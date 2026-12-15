"""Frozen public static controls. Compare complete texts, cosine and identical qrels."""

import json
from pathlib import Path

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from beir import ARCHIVES, load, measure
from bench_static import encode_raw
from publicref import refs, snapshot


@torch.inference_mode()
def frozen_encoder(name):
    root = snapshot(name)
    folder = root / "0_StaticEmbedding" if name == "staticmrl" else root
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    path = folder / "model.safetensors"
    tensors = load_file(path, device="cuda")
    print(name, {key: list(t.shape) for key, t in tensors.items()}, tok.get_vocab_size())
    (matrix,) = [v.float() for v in tensors.values() if v.ndim == 2]
    if matrix.shape[0] != tok.get_vocab_size() or not torch.isfinite(matrix).all():
        raise ValueError("unexpected model geometry")

    # Compare all static encoders on full sequences. Neither runtime adds
    # control tokens. Tokenization and casing come from each pinned tokenizer.
    def encode(texts):
        ids, offsets = encode_raw(tok, texts)
        vec = F.embedding_bag(ids, matrix, offsets, mode="sum")
        return F.normalize(vec)

    report = {
        "model": refs()[name]["repo"],
        "revision": refs()[name]["revision"],
        "parameters": matrix.numel(),
        "dim": matrix.shape[1],
        "safetensors_bytes": path.stat().st_size,
        "max_tokens": None,
        "scores": {},
    }
    return encode, report


@torch.inference_mode()
def evaluate(name, *, archives=ARCHIVES, out=Path("."), mask_self=False):
    encode, report = frozen_encoder(name)
    for dataset in archives:
        q, docs, rel = load(dataset)
        metrics = measure(
            encode([q[k] for k in rel]), encode(list(docs.values())), docs, rel, mask_self=mask_self
        )
        report["scores"][dataset] = metrics
        print(name, dataset, metrics["ndcg@10"], metrics["recall@10"])
    (out / f"ref-{name}.json").write_text(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    for key in ["potion2", "potion8", "staticmrl"]:
        evaluate(key)
