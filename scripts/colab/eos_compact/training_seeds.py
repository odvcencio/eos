"""Make static training seeds for the existing EOS --static-init interface.

The deployment table has zero-scale padding and control tokens. The static
trainer parametrizes scales by softplus, whose inverse is finite only at
positive values. Only those special rows may change representation.
"""

import json
from pathlib import Path
import shutil

from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from run import SEEDS, digest

DATA = "eos_static_embedder.safetensors"
META = "eos_static_embedder_weights.json"


def convert_weights(emb, weights, special):
    if (
        emb.ndim != 2
        or weights.shape != (len(emb),)
        or min(emb.shape) < 1
        or not torch.isfinite(emb).all()
        or not torch.isfinite(weights).all()
        or (weights < 0).any()
    ):
        raise ValueError("invalid static seed")
    zero = weights == 0
    indices = zero.nonzero().flatten().tolist()
    if not set(indices) <= set(special) or torch.count_nonzero(emb[zero]):
        raise ValueError("only zero special token rows may have zero scale")
    positive = weights.masked_fill(zero, 1.0)
    if not torch.equal(emb * positive[:, None], emb * weights[:, None]):
        raise ValueError("effective token vectors changed")
    return positive, indices


def convert(source, out):
    meta = json.loads((source / META).read_text())
    vocab = json.loads((source / "vocab.json").read_text())
    if (
        digest(source / DATA) != meta["safetensors_sha256"]
        or digest(source / "vocab.json") != meta["vocab_sha256"]
        or set(vocab.values()) != set(range(len(vocab)))
        or len(vocab) != meta["vocab_size"]
    ):
        raise ValueError("invalid source identity")
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    if tokenizer.get_vocab() != vocab:
        raise ValueError("tokenizer vocabulary mismatch")
    state = load_file(source / DATA)
    table = state["token_embeddings.weight"]
    original = state["token_weights"]
    if table.shape != (len(vocab), meta["embedding_dim"]):
        raise ValueError("invalid table shape")
    scales, indices = convert_weights(table, original, tokenizer.all_special_ids)
    out.mkdir(exist_ok=True, parents=True)
    for file in ("vocab.json", "tokenizer_config.json", "tokenizer.json"):
        shutil.copyfile(source / file, out / file)
    save_file({**state, "token_weights": scales}, out / DATA)
    (out / META).write_text(json.dumps({**meta, "safetensors_sha256": digest(out / DATA)}, indent=2) + "\n")
    loaded = load_file(out / DATA)
    tok = AutoTokenizer.from_pretrained(out, local_files_only=True, trust_remote_code=False)
    if (
        tok.get_vocab() != vocab
        or not torch.equal(loaded["token_weights"], scales)
        or not torch.equal(loaded["token_embeddings.weight"], table)
    ):
        raise ValueError("inconsistent seed reload")
    raw = scales + torch.log(-torch.expm1(-scales))
    if not torch.isfinite(raw).all():
        raise ValueError("invalid inverse softplus")
    torch.testing.assert_close(F.softplus(raw), scales, atol=1.0e-7, rtol=2.0e-6)
    return {
        "source": str(source),
        "source_sha256": meta["safetensors_sha256"],
        "converted_ids": indices,
        "seed_sha256": digest(out / DATA),
        "width": table.shape[1],
    }


def check():
    table = torch.tensor([[0.0, 0.0], [1.0, 2.0], [2.0, 1.0]])
    scales = torch.tensor([0.0, 0.5, 1.2])
    repaired, indices = convert_weights(table, scales, [0])
    assert indices == [0] and repaired.min() > 0 and scales[0] == 0
    for bad in [[0.0, 0.0, 1.0], [0.0, -0.1, 0.2], [float("inf"), 0.2, 1.0]]:
        try:
            convert_weights(table, torch.tensor(bad), [0])
        except ValueError:
            continue
        raise AssertionError("invalid seed scales accepted")


if __name__ == "__main__":
    check()
    report = {}
    for name, source in SEEDS.items():
        report[name] = convert(Path(source), Path("seeds") / name)
        print(name, report[name])
    Path("seeds/conversions.json").write_text(json.dumps(report, indent=2) + "\n")
