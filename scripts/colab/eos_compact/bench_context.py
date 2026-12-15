"""Measure contextual retrieval, plus fixed probes for CPU quantization parity."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from beir import ARCHIVES, load, measure
from bench_static import REFS, paired
from encoder import LIMIT, quantized, restore
from prepare_retrieval import tokenizer
from train_encoder import ROOT

PROBES = [
    "Which city is the capital of France? Paris is the capital of France.",
    "why is the sky blue?",
    "normalize an array in Python",
    "A loan with a fixed interest rate.",
    "Metabolism and exercise.",
    "Where is the library?",
    "Café prices, 1996-2001.",
    "test " * 300,
]


def tokenize(tok, texts):
    examples = []
    for i in range(0, len(texts), 512):
        for item in tok.encode_batch_fast(texts[i : i + 512], add_special_tokens=False):
            examples.append([2] + item.ids[: LIMIT - 2] + [3])
    return examples


@torch.inference_mode()
def encode(model, data, batch=192):
    n = len(data)
    order = sorted(range(n), key=lambda i: len(data[i]))
    out = torch.empty((n, 256), device="cuda")
    for offset in range(0, n, batch):
        idx = order[offset : offset + batch]
        length = (len(data[idx[-1]]) + 7) // 8 * 8
        ids = torch.tensor([data[i] + [0] * (length - len(data[i])) for i in idx], device="cuda")
        out[idx] = model(ids)
    return out


@torch.inference_mode()
def bench(folder, precisions, probes_only):
    tok = tokenizer((ROOT / "vocab.txt").read_text().splitlines())
    controls = {ref: json.loads(Path(f"ref-{ref}.json").read_text())["scores"] for ref in REFS}
    models = {}
    for bits in precisions:
        net = restore(folder / "encoder.safetensors").eval()
        for p in net.parameters():
            if p.ndim == 2:
                p.copy_(quantized(p, bits))
        key = f"q{bits}" if bits else "fp"
        models[key] = net
        probes = encode(net, tokenize(tok, PROBES))
        (folder / f"probes-{key}.json").write_text(json.dumps(dict(zip(PROBES, probes.tolist()))))
        print("probes", key, probes.shape)
    if probes_only:
        return
    scores = {}
    for name in ARCHIVES:
        queries, docs, rel = load(name)
        q = tokenize(tok, [queries[k] for k in rel])
        d = tokenize(tok, list(docs.values()))
        for key, model in models.items():
            qv, dv = encode(model, q), encode(model, d)
            for dim in (128, 256):
                metrics = measure(F.normalize(qv[:, :dim]), F.normalize(dv[:, :dim]), docs, rel)
                metrics["paired"] = {
                    ref: paired(metrics["per_query"], report[name]["per_query"])
                    for ref, report in controls.items()
                }
                tag = key + "-" + str(dim)
                scores.setdefault(tag, {})[name] = metrics
                print(name, tag, round(metrics["ndcg@10"], 5), round(metrics["recall@10"], 5))
                (folder / f"bench-{tag}.json").write_text(json.dumps(scores[tag], allow_nan=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", type=Path, default=Path("context"))
    ap.add_argument("--bits", nargs="+", type=int, choices=[0, 4, 8], default=[0, 4, 8])
    ap.add_argument("--probes-only", action="store_true")
    args = ap.parse_args()
    bench(args.folder, args.bits, args.probes_only)
