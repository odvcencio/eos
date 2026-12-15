"""Compress static text encoders using row scales and an orthogonal change of basis."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from beir import HELD_OUT, ARCHIVES
from bench_static import bench
from portable import Encoder, decode_planes, write_planes
from run import LOW_BIT_SOURCES, WIDE_VOCABS, digest, low_bit_choices
from train_retrieval import OUT, blocks, validate


def fit_rows(y, bits, steps=5):
    """Assign nearest odd levels, solving for the scale given assignments."""
    if bits not in (1, 2, 3):
        raise ValueError("expected one to three bits")
    if bits == 1:
        return (y >= 0).byte(), y.abs().mean(1)
    cap = (1 << bits) - 1
    peak = y.abs().amax(1, keepdim=True) / cap
    rms = y.square().mean(1, keepdim=True).sqrt()
    # The odd integer codebook extends from -cap to cap, in steps of two.
    best_error = torch.full_like(peak, float("inf"))
    best_scale = torch.zeros_like(peak)
    best_codes = torch.zeros_like(y, dtype=torch.uint8)
    for start in (peak, rms * (1.5 if bits == 2 else 2.4) / cap):
        scale = start
        for _ in range(steps):
            codes = (0.5 * (y / scale.clamp_min(1e-12) + cap)).round().clamp_(0, cap)
            levels = codes * 2.0 - cap
            scale = ((levels * y).sum(1, keepdim=True) / levels.square().sum(1, keepdim=True)).clamp_min(0)
        err = (levels * scale - y).square().sum(1, keepdim=True)
        take = err < best_error
        best_scale = torch.where(take, scale, best_scale)
        best_codes = torch.where(take, codes.byte(), best_codes)
        best_error = torch.minimum(err, best_error)
    return best_codes, best_scale[:, 0]


@torch.no_grad()
def compress(table, bits, steps=12):
    """Minimize mean relative reconstruction error without reading evaluation data.

    Encoder outputs stay in the learned frame. As long as both sides use this
    encoder, a shared orthogonal rotation preserves the unquantized cosine.
    """
    if (
        table.ndim != 2
        or min(table.shape) < 1
        or table.shape[1] % 8
        or steps < 1
        or not torch.isfinite(table).all()
    ):
        raise ValueError("invalid input table or iteration count")
    weights = table.float()
    norms = weights.norm(dim=1)
    x = F.normalize(weights, dim=-1)
    rotation = torch.eye(x.shape[1], device=x.device)
    history = []
    best = float("inf")
    for step in range(steps):
        y = x @ rotation
        codes, s = fit_rows(y, bits)
        levels = 2.0 * codes.float() - ((1 << bits) - 1)
        scales = (s * norms).half()
        restored = levels * (scales.float() / norms.clamp_min(1e-12))[:, None]
        error = (y - restored).square().sum() / torch.count_nonzero(norms).clamp_min(1)
        history.append(float(error))
        if history[-1] < best:
            best = history[-1]
            selected = (codes, scales, rotation, step)
        if step + 1 < steps:
            u, _, vh = torch.linalg.svd(x.T @ restored, full_matrices=False)
            rotation = u @ vh
    if not np.isfinite(history).all():
        raise ValueError("non-finite quantization loss")
    return (*selected, history)


def read_table(model):
    packed = Encoder(model)
    if packed.codes.ndim != 3:
        raise ValueError("expected bit planes")
    return torch.from_numpy(decode_planes(packed.codes) * packed.weights[:, None]).cuda()


@torch.inference_mode()
def fit(vocab, source, dest, wide):
    dev = blocks(source, "dev")
    report = {}
    torch.set_float32_matmul_precision("highest")
    for name, stem, bits in low_bit_choices(vocab, wide):
        path = source / stem / "eos_static_embedder.safetensors"
        params = load_file(path, device="cuda")
        table = params["token_embeddings.weight"] * params["token_weights"][:, None]
        codes, scales, _, selected, errors = compress(table, bits)
        tok = (source / stem / "tokenizer.json").read_bytes()
        out = dest / (name + ".pyz")
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            p = Path(tmp) / out.name
            write_planes(tok, codes.cpu().numpy(), scales.cpu().numpy(), bits, p)
            restored = read_table(p)
            expected = (codes.float() * 2.0 - ((1 << bits) - 1)) * scales.float()[:, None]
            torch.testing.assert_close(expected, restored, atol=0, rtol=0)
            p.replace(out)
        metrics = validate(dev, restored, table.shape[1])
        report[name] = {
            "source": digest(path),
            "bits": bits,
            "step": selected,
            "loss": errors,
            "dev": metrics,
            "sha256": digest(out),
            "bytes": out.stat().st_size,
        }
        print(name, report[name]["bytes"], round(errors[selected], 5), metrics)
    (dest / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run(vocab, mode, wide=False):
    source = OUT / str(vocab)
    dest = Path("wide_planes" if wide else "planes") / str(vocab)
    dest.mkdir(exist_ok=True, parents=True)
    if mode == "fit":
        fit(vocab, source, dest, wide)
        return
    fitted = json.loads((dest / "fit.json").read_text())
    names = [key for key, _, _ in low_bit_choices(vocab, wide)]
    if set(names) != set(fitted):
        raise ValueError("different frozen set of encoders")
    expected = {token: i for i, token in enumerate((source / "vocab.txt").read_text().splitlines())}
    for name in names:
        file = dest / (name + ".pyz")
        if digest(file) != fitted[name]["sha256"] or Encoder(file).tok.get_vocab() != expected:
            raise ValueError("model or vocabulary mismatch")
    out = dest / mode
    out.mkdir(exist_ok=True)
    second = mode == "second"
    bench(
        source,
        names,
        archives=HELD_OUT if second else ARCHIVES,
        mask_self=second,
        out=out,
        refs=Path("held_out") if second else Path("."),
        reader=lambda stem: read_table(dest / (stem.name + ".pyz")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("vocab", type=int)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("mode", choices=["fit", "main", "second"])
    args = parser.parse_args()
    if args.vocab not in ((*WIDE_VOCABS, 32768) if args.wide else LOW_BIT_SOURCES):
        parser.error("unsupported vocabulary")
    run(args.vocab, args.mode, args.wide)
