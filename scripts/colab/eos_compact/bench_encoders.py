"""Public retrieval reference encoders. Run on Colab."""

from pathlib import Path
import gc
import json
import time

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from beir import ARCHIVES, load, measure
from publicref import refs, snapshot

PREFIX = {
    "minilm": "",
    "bge": "Represent this sentence for searching relevant passages: ",
    "qwen": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
}


@torch.inference_mode()
def frozen_encoder(key):
    path = snapshot(key)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if key == "qwen":
        tok.padding_side = "left"
    model = (
        AutoModel.from_pretrained(
            path, use_safetensors=True, dtype=torch.bfloat16, local_files_only=True, trust_remote_code=False
        )
        .cuda()
        .eval()
    )
    cap = 256 if key == "minilm" else 512

    def encode(texts, prefix=""):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        out = torch.empty(len(order), model.config.hidden_size, device="cuda")
        for start in range(0, len(order), 96):
            idx = order[start : start + 96]
            inputs = tok(
                [prefix + texts[i] for i in idx],
                padding=True,
                truncation=True,
                max_length=cap,
                pad_to_multiple_of=8,
                return_tensors="pt",
            ).to("cuda")
            z = model(**inputs).last_hidden_state
            if key == "qwen":
                emb = z[:, -1].float()
            elif key == "bge":
                emb = z[:, 0].float()
            else:
                emb = (z.float() * inputs.attention_mask[:, :, None]).sum(1)
            out[idx] = F.normalize(emb)
        return out

    stats = {
        "model": refs()[key]["repo"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "max_tokens": cap,
        "dim": model.config.hidden_size,
        "scores": {},
    }
    return encode, stats


@torch.inference_mode()
def evaluate(key, *, archives=ARCHIVES, out=Path("."), mask_self=False):
    encode, stats = frozen_encoder(key)
    for name in archives:
        queries, docs, rel = load(name)
        t0 = time.monotonic()
        q = encode([queries[k] for k in rel], PREFIX[key])
        d = encode(list(docs.values()))
        score = measure(q, d, docs, rel, mask_self=mask_self)
        stats["scores"][name] = score
        print(
            key,
            name,
            round(score["ndcg@10"], 5),
            round(score["recall@10"], 5),
            round(time.monotonic() - t0, 1),
        )
    (out / f"ref-{key}.json").write_text(json.dumps(stats, allow_nan=False))


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:] or list(PREFIX):
        evaluate(key)
        gc.collect()
        torch.cuda.empty_cache()
