"""Fine-tune a sign table against frozen, unquantized training-batch embeddings.

The deployable table still has a single bit per component and a single
binary16 multiplier per word. Only training uses floating point masters.
"""

import argparse
import math
from pathlib import Path
import tempfile

from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from bench_static import bench
from beir import ARCHIVES, HELD_OUT
from distill_vectors import geometry_loss
from low_bits import compress, read_table
from portable import write_planes
from run import digest
from train_retrieval import (
    LENGTHS,
    OUT,
    SEED,
    blocks,
    gather,
    pooled,
    retrieval_loss,
    score,
    validate,
    write_json,
)


class SignTable(torch.nn.Module):
    def __init__(self, rotated, scales):
        super().__init__()
        self.register_buffer("initial", scales.float())
        normalized = rotated / scales.float()[:, None].clamp_min(1e-9)
        self.master = torch.nn.Parameter(normalized.clamp(-3, 3))
        self.log_gain = torch.nn.Parameter(torch.zeros_like(self.initial))

    def scales(self):
        # The installed Q1 format rounds row scales to binary16.
        return (self.initial * self.log_gain.clamp(-0.6, 0.6).exp()).half()

    def forward(self):
        signs = (self.master >= 0).float() * 2 - 1
        # Hard sign in the forward pass and clipped identity in the backward pass.
        clipped = self.master.clamp(-2, 2)
        straight = signs + (clipped - clipped.detach())
        return straight * self.scales().float()[:, None]


def test():
    x = torch.tensor([[1.0, -2.0, 0.0, 3.0], [0.0, 0.0, 0.0, 0.0]])
    net = SignTable(x, torch.tensor([1.5, 0.0]))
    out = net()
    torch.testing.assert_close(out, torch.tensor([[1.5, -1.5, 1.5, 1.5], [0.0, 0.0, 0.0, 0.0]]))
    out.square().sum().backward()
    for p in net.parameters():
        if not torch.isfinite(p.grad).all() or p.grad[1].any() or not p.grad[0].abs().sum():
            raise ValueError("invalid straight-through gradient")


def fit(vocab, dim, epochs):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("highest")
    source = OUT / str(vocab)
    stem = ("full-tiny-vectors-" if dim == 128 else "full-vectors-") + str(dim)
    weight = source / stem / "eos_static_embedder.safetensors"
    params = load_file(weight, device="cuda")
    dense = params["token_embeddings.weight"] * params["token_weights"][:, None]
    codes, scales, rotation, _, _ = compress(dense, 1)
    # Use the identical frame and starting decisions as the post-training export.
    rotated = F.normalize(dense, dim=1) @ rotation
    fixed = rotated * dense.norm(dim=1)[:, None]
    net = SignTable(fixed, scales)
    torch.testing.assert_close(
        net().detach(), (codes.float() * 2 - 1) * scales.float()[:, None], atol=0, rtol=0
    )
    data = blocks(source, "train", True)
    dev = blocks(source, "dev")
    dest = Path("sign") / str(vocab)
    dest.mkdir(parents=True, exist_ok=True)
    name = f"trained-{dim}-q1"
    path = dest / (name + ".pyz")
    tok = (source / stem / "tokenizer.json").read_bytes()
    best = -math.inf
    log = {"input": digest(weight), "history": []}

    @torch.no_grad()
    def consider(epoch):
        nonlocal best
        matrix = net()
        stats = validate(dev, matrix, dim)
        objective = score(stats)
        print(vocab, dim, epoch, stats)
        log["history"].append({"epoch": epoch, "dev": stats})
        if objective > best:
            best = objective
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                p = Path(tmp) / path.name
                write_planes(tok, (net.master >= 0).byte().cpu().numpy(), net.scales().cpu().numpy(), 1, p)
                torch.testing.assert_close(read_table(p), matrix, atol=0, rtol=0)
                p.replace(path)
            log.update(epoch=epoch, sha256=digest(path), bytes=path.stat().st_size)
        write_json(dest / (name + ".json"), log)

    consider(0)
    opt = torch.optim.AdamW([net.master, net.log_gain], fused=True, weight_decay=0.0)
    torch.set_float32_matmul_precision("high")
    size = 1024
    n = len(data[0]) // size
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(data[0]))
        losses = []
        for step, idx in enumerate(order[: n * size].split(size)):
            rows, groups, margins = [a.cuda() for a in gather(data, idx)]
            parts = rows.split(LENGTHS, dim=1)
            v = net()
            estimates = [pooled(v, p) for p in parts]
            refs = torch.stack([F.normalize(pooled(fixed, p)) for p in parts], 1)
            rank = retrieval_loss(
                estimates,
                groups,
                margins,
                True,
                tau=0.06 if dim == 128 else 0.04,
                widths=(dim,),
                weights=(1.0,),
            )
            aligned, kl = geometry_loss(estimates, refs)
            loss = 0.55 * rank + 3 * aligned + kl
            progress = ((epoch - 1) * n + step + 1) / (epochs * n)
            opt.param_groups[0]["lr"] = (
                0.008 * min(1, progress / 0.05) * (0.08 + 0.92 * math.cos(0.5 * math.pi * progress) ** 2)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.detach())
            if step % 500 == 0:
                print(epoch, step, round(float(torch.stack(losses[-500:]).mean()), 4))
        if not torch.isfinite(torch.stack(losses)).all():
            raise ValueError("non-finite training loss")
        torch.set_float32_matmul_precision("highest")
        consider(epoch)
        torch.set_float32_matmul_precision("high")
    return path


def evaluate(path, vocab, second):
    torch.set_float32_matmul_precision("highest")
    dest = path.parent / ("second" if second else "main")
    dest.mkdir(exist_ok=True)
    bench(
        OUT / str(vocab),
        [path.stem],
        archives=HELD_OUT if second else ARCHIVES,
        mask_self=second,
        out=dest,
        refs=Path("held_out") if second else Path("."),
        reader=lambda _: read_table(path),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("vocab", type=int, choices=(8192, 16384, 32768))
    ap.add_argument("dim", type=int, choices=(128, 256, 512))
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    if args.epochs < 1:
        ap.error("need at least one epoch")
    test()
    path = fit(args.vocab, args.dim, args.epochs)
    for secondary in (False, True):
        evaluate(path, args.vocab, secondary)
