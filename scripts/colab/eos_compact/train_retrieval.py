"""Independent retrieval training. This program imports no language model or routing code."""

import argparse
import hashlib
import json
import math
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
import torch.nn.functional as F

from prepare_retrieval import LENGTHS, OUT, SEED

WIDTHS = (128, 256, 512)
SMALL = (64, 128)


def blocks(folder, split, host=False):
    def tensor(key):
        arr = np.load(folder / f"{split}{key}.npy", mmap_mode="c")
        dst_type = torch.int32 if key == "" else None
        return torch.as_tensor(arr, device="cpu" if host else "cuda", dtype=dst_type)

    return tensor(""), tensor("-groups"), tensor("-margins")


def gather(tables, indices):
    """Keep the same shuffled order and repeated indices with either storage mode."""
    if tables[0].device == indices.device:
        return tuple(table[indices] for table in tables)
    if any(table.device.type != "cpu" for table in tables):
        raise ValueError("mixed training table devices")
    ids = indices.cpu()
    return tuple(table.index_select(0, ids).to(indices.device) for table in tables)


def pooled(table, ids):
    # Sum and mean are equivalent after L2 normalization. Row zero is padding.
    return F.embedding_bag(ids.contiguous(), table, mode="sum", padding_idx=0)


def fake_q4(w):
    # The native static format stores one scalar weight per word. Normalize
    # each row before global quantization and move the magnitude into the scalar.
    step = w.detach().abs().amax(1, keepdim=True).clamp_min(1e-9) / 7.0
    approx = (w.detach() / step).round().clamp(-7, 7) * step
    return w + (approx - w.detach())


def retrieval_loss(vectors, groups, margins, teacher, tau=0.04, widths=WIDTHS, weights=(0.2, 0.3, 0.5)):
    # Every retained training query is unique. Ignore repeated positives and
    # competing passages that duplicate a known positive in the same batch.
    size = len(groups)
    y = torch.arange(size, device=groups.device)
    qid, pid, nid = groups.T
    repeat = (qid[:, None] == qid) | (pid[:, None] == pid)
    repeat.fill_diagonal_(False)
    valid = (nid != 0) & (nid != pid) & (nid != qid)
    loss = 0.0
    for width, importance in zip(widths, weights, strict=True):
        q, p, n = [F.normalize(z[:, :width]) for z in vectors]
        batch = ((q @ p.T) / tau).masked_fill(repeat, -1e4)
        neg = ((q * n).sum(-1) / tau).masked_fill(~valid, -1e4)
        logits = torch.cat([batch, neg[:, None]], 1)
        term = F.cross_entropy(logits, y) + 0.25 * F.cross_entropy(batch.T, y)
        if teacher:
            # Public ensemble margin is s(positive) - s(negative). Zero marks
            # datasets without a teacher. Those still contribute supervised CE.
            mask = valid & (margins > 0)
            gap = (q * (p - n)).sum(-1) / 0.055
            label = torch.sigmoid(margins / 3.0)
            distill = F.binary_cross_entropy_with_logits(gap, label, reduction="none")
            term = term + 0.3 * (distill * mask).sum() / mask.sum().clamp(min=1)
        loss = loss + importance * term
    return loss


def encode_parts(rows, table, batch_size=1024):
    return [torch.cat([pooled(table, b) for b in x.split(batch_size)]) for x in rows.split(LENGTHS, dim=1)]


@torch.inference_mode()
def validate(dev, table, width):
    rows, groups, margins = dev
    q, p, n = [F.normalize(v) for v in encode_parts(rows, table[:, :width].contiguous())]
    return vector_metrics(q, p, n, groups, margins)


@torch.inference_mode()
def vector_metrics(q, p, n, groups, margins):
    gap = (q * (p - n)).sum(1)
    pref = (gap > 0).float() + 0.5 * (gap == 0).float()
    marco = margins > 0
    a, b, c = q[marco], p[marco], n[marco]
    doc = torch.cat([b, c])
    keys = torch.cat([groups[marco, 1], groups[marco, 2]])
    # Each positive passage is relevant even if duplicated. Keep just one
    # candidate per ID to avoid duplicate negatives occupying several ranks.
    unique, inverse = keys.unique(return_inverse=True)
    first = torch.full_like(unique, len(doc)).scatter_reduce_(
        0, inverse, torch.arange(len(doc), device=q.device), reduce="amin"
    )
    corpus = doc[first]
    rr = []
    for x, answer in zip(a.split(384), groups[marco, 1].split(384)):
        top = (x @ corpus.T).topk(10).indices
        rank = torch.arange(1, 11, device=q.device)
        rr.append(((unique[top] == answer[:, None]).float() / rank).sum(1))
    return {
        "nli_accuracy": round(pref[~marco].mean().item(), 6),
        "marco_accuracy": round(pref[marco].mean().item(), 6),
        "marco_mrr10": round(torch.cat(rr).mean().item(), 6),
    }


def score(v):
    return 0.60 * v["marco_mrr10"] + 0.25 * v["marco_accuracy"] + 0.15 * v["nli_accuracy"]


def write_json(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(folder, name, matrix, scalar, width):
    from transformers import BertTokenizerFast

    dest = folder / name
    dest.mkdir(exist_ok=True)
    vocab = (folder / "vocab.txt").read_text().splitlines()
    tok = BertTokenizerFast(str(folder / "vocab.txt"), do_lower_case=True, model_max_length=512)
    mapping = {v: i for i, v in enumerate(vocab)}
    assert tok.get_vocab() == mapping and tok.pad_token_id == 0 and tok.unk_token_id == 1
    tok.save_pretrained(dest)
    path = dest / "vocab.json"
    path.write_text(json.dumps(mapping, ensure_ascii=False, sort_keys=True) + "\n")
    w = matrix[:, :width].detach().clone()
    scale = w.abs().amax(1).clamp_min(1e-9)
    weights = dest / "eos_static_embedder.safetensors"
    save_file(
        {
            "token_embeddings.weight": (w / scale[:, None]).contiguous().cpu(),
            "token_weights": (scalar * scale).cpu(),
        },
        weights,
    )
    write_json(
        dest / "eos_static_embedder_weights.json",
        {
            "schema": "eos.static_embedder.v1",
            "model_name": "eos-omni-retrieval-" + name,
            "vocab_size": len(vocab),
            "embedding_dim": width,
            "pooling": "weighted_mean",
            "normalization": "l2",
            "vocab_sha256": sha(path),
            "safetensors_sha256": sha(weights),
        },
    )


def initial(folder):
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    df = torch.tensor(np.load(folder / "df.npy"), device="cuda").float()
    total = int((folder / "total.txt").read_text())
    idf = torch.log((1.0 + total) / (1.0 + df)).clamp(0.1, 11.0)
    scale = (idf / 6.0).pow(0.85)
    scale[:5] = 0
    w = F.normalize(torch.randn(len(df), WIDTHS[-1], device="cuda", generator=generator))
    w[:5] = 0
    return w, scale


def train(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Run on Colab")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    folder = OUT / str(args.vocab)
    data = blocks(folder, "train", args.host_data)
    dev = blocks(folder, "dev")
    w, scalar = initial(folder)
    if args.init:
        with safe_open(folder / f"{args.init}-init.safetensors", framework="pt", device="cuda") as seed:
            if seed.metadata()["vocab_sha256"] != sha(folder / "vocab.txt"):
                raise ValueError("different student vocabulary")
            anchor = seed.get_tensor("w")
        if anchor.shape != w.shape or not torch.isfinite(anchor).all() or anchor[:5].count_nonzero():
            raise ValueError("invalid lexical seed")
        w = anchor
    widths, weights = (SMALL, (0.5, 0.5)) if args.tiny else (WIDTHS, (0.2, 0.3, 0.5))
    w = torch.nn.Parameter(w[:, : max(widths)].contiguous())
    opt = torch.optim.AdamW([w], lr=args.lr, weight_decay=0.01, fused=True)
    gen = torch.Generator(device="cuda").manual_seed(SEED + 1)
    steps = len(data[0]) // args.batch
    tag = "labels" if args.no_teacher else "margins"
    if args.init:
        tag = args.init + "-" + tag
    if args.tiny:
        tag = "tiny-" + tag
    report = {
        "args": vars(args),
        "vocab_sha256": sha(folder / "vocab.txt"),
        "train": json.loads((OUT / "train.json").read_text()),
        "dev": json.loads((OUT / "dev.json").read_text()),
        "epochs": [],
    }
    best = {k: -math.inf for k in widths}
    for epoch in range(args.epochs):
        order = torch.randperm(len(data[0]), device="cuda", generator=gen)
        start = time.monotonic()
        losses = []
        for i in range(steps):
            take = order[i * args.batch : (i + 1) * args.batch]
            rows, groups, margins = gather(data, take)
            t = (i + steps * epoch + 1) / (steps * args.epochs)
            lr = args.lr * min(1.0, t / 0.035) * (0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * t)))
            opt.param_groups[0]["lr"] = lr
            table = (fake_q4(w) if t > 0.75 else w) * scalar[:, None]
            vecs = [pooled(table, x) for x in rows.split(LENGTHS, dim=1)]
            loss = retrieval_loss(
                vecs,
                groups,
                margins,
                not args.no_teacher,
                tau=0.06 if args.tiny else 0.04,
                widths=widths,
                weights=weights,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([w], 1.0)
            opt.step()
            losses.append(loss.detach())
            if i in (0, 49) or (i + 1) % 500 == 0:
                elapsed = time.monotonic() - start
                print(
                    tag,
                    epoch + 1,
                    i + 1,
                    "loss",
                    round(torch.stack(losses[-500:]).mean().item(), 4),
                    "rows/s",
                    round((i + 1) * args.batch / elapsed),
                )
        loss = torch.stack(losses).mean().item()
        if not math.isfinite(loss) or not torch.isfinite(w).all():
            raise FloatingPointError("nonfinite training")
        record = {"epoch": epoch + 1, "loss": loss, "dev_q4": {}}
        for width in widths:
            matrix = w.detach()[:, :width].contiguous()
            metrics = validate(dev, fake_q4(matrix) * scalar[:, None], width)
            record["dev_q4"][width] = metrics
            if score(metrics) > best[width]:
                best[width] = score(metrics)
                prefix = folder / f"{tag}-{width}.safetensors"
                save_file({"w": matrix.cpu(), "scalar": scalar.cpu()}, prefix)
                report.setdefault("selected", {})[width] = epoch + 1
        print(record)
        report["epochs"].append(record)
        write_json(folder / f"{tag}-dev.json", report)
    for width in widths:
        key = f"{tag}-{width}"
        state = load_file(folder / (key + ".safetensors"))
        export(folder, key, state["w"], state["scalar"], width)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=0.0015)
    ap.add_argument("--init", choices=["inkling", "qwen4", "both"])
    ap.add_argument("--tiny", action="store_true", help="train directly for 64 and 128 dimensions")
    ap.add_argument("--host-data", action="store_true", help="keep training rows in host RAM")
    ap.add_argument("--no-teacher", action="store_true")
    train(ap.parse_args())
