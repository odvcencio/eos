"""Training and generation helpers shared only by the causal LM and its needles."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from check_gates import rows
from lm import Config, LlamaModel, hf_config_dict
from prepare import EOT
from tasks import QA, render


def read_cases(name):
    return rows(QA / f"{name}.jsonl")


def source_id(base):
    key = hashlib.sha256()
    for file in ["config.json", "tokenizer.json", "model.safetensors"]:
        with (base / file).open("rb") as f:
            key.update(hashlib.file_digest(f, "sha256").digest())
    return "sha256:" + key.hexdigest()


def q4(x, group=64):
    """Match the symmetric per-row groups of the CPU decoder's quantizer."""
    if x.ndim != 2:
        return x
    data = x.reshape(x.shape[0], -1, group)
    scale = (data.abs().amax(-1, keepdim=True) / 7.0).clamp_min(1e-12)
    code = torch.floor(data.abs() / scale + 0.5).clamp_max(7) * data.sign()
    return (code * scale).view_as(x)


def load_base(path, quantize=False):
    path = Path(path)
    meta = json.loads((path / "config.json").read_text())
    config = Config(
        num_layers=meta["num_hidden_layers"],
        loop_start=meta.get("loop_start", 0),
        loop_end=meta.get("loop_end", 0),
        loop_passes=meta.get("loop_passes", 1),
    )
    expected = hf_config_dict(config)
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("expected an EOS compact decoder export")
    model = LlamaModel(config).cuda()
    weights = load_file(path / "model.safetensors")
    weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    model.load_state_dict(weights, strict=True)
    if quantize:
        with torch.no_grad():
            for p in model.parameters():
                if p.ndim == 2:
                    p.copy_(q4(p))
    return model, Tokenizer.from_file(str(path / "tokenizer.json"))


def tokenize_supervised(entries, tok, max_length):
    """Every record has separate causal attention. Mask prompt and padding."""
    for start in range(0, len(entries), 2048):
        batch = entries[start : start + 2048]
        asks = tok.encode_batch_fast([render(ex) for ex in batch])
        replies = tok.encode_batch_fast([ex["answer"] + EOT for ex in batch])
        for case, a, b in zip(batch, asks, replies):
            if len(a.ids) + len(b.ids) <= max_length + 1:
                yield case, a.ids, b.ids


def tensors(rows, length):
    xs = np.zeros((len(rows), length), dtype=np.int32)
    ys = np.full((len(rows), length), -100, dtype=np.int64)
    for i, (q, a) in enumerate(rows):
        x = q + a[:-1]
        xs[i, : len(x)] = x
        ys[i, len(q) - 1 : len(x)] = a
    return torch.from_numpy(xs), torch.from_numpy(ys)


def buckets(entries, tok, limits):
    groups = defaultdict(list)
    for _, q, a in tokenize_supervised(entries, tok, limits[-1]):
        width = next(v for v in limits if len(q) + len(a) - 1 <= v)
        groups[width].append((q, a))
    return {k: tuple(v.cuda() for v in tensors(rows, k)) for k, rows in groups.items()}


def answer_loss(model, x, y):
    with torch.autocast("cuda", torch.bfloat16):
        # Project only positions that contribute to the loss.
        h = model(x, hidden_only=True)
        mask = y.ne(-100)
        logits = model.lm_head(h[mask])
        return F.cross_entropy(logits, y[mask])


@torch.inference_mode()
def generate(model, tok, prompts, max_new=16, batch_size=64):
    """Greedy teacher-independent generation, including independent per-row stops."""
    ids = [r.ids for r in tok.encode_batch_fast(prompts)]
    result = [""] * len(ids)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    for start in range(0, len(ids), batch_size):
        idx = order[start : start + batch_size]
        lengths = [len(ids[i]) for i in idx]
        longest = max(lengths)
        if longest + max_new > model.config.max_seq_len:
            raise ValueError("context too long")
        x = np.zeros((len(idx), longest + max_new), dtype=np.int32)
        for i, j in enumerate(idx):
            x[i, : len(ids[j])] = ids[j]
        x = torch.from_numpy(x).cuda()
        pos = torch.tensor(lengths, device=x.device)
        rows = torch.arange(len(idx), device=x.device)
        active = torch.ones(len(idx), dtype=torch.bool, device=x.device)
        with torch.autocast("cuda", torch.bfloat16):
            for k in range(max_new):
                h = model(x[:, : longest + k], hidden_only=True)
                nxt = model.lm_head(h[rows, pos - 1]).argmax(-1).int()
                active &= nxt > 2  # IDs 0, 1, 2 are the three reserved markers.
                x[rows, pos] = torch.where(active, nxt, 0)
                pos += active.long()
                if not active.any():
                    break
        data = x.cpu().tolist()
        for i, stop in enumerate(pos.tolist()):
            result[idx[i]] = tok.decode(data[i][lengths[i] : stop]).strip()
    return result
