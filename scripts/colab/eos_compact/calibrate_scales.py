"""Select one-bit pooling weights on training data and development triplets only."""

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np

from compare_retrieval import compare, read
from portable import Encoder, decode_planes, write_planes
from run import digest

MODELS = ((8192, 128), (8192, 256), (8192, 512), (32768, 512))
METRICS = {"nli_accuracy": 0.15, "marco_accuracy": 0.20, "marco_mrr10": 0.65}


def scales(old, df, n, idf_power, scale_power):
    old = np.asarray(old, dtype=np.float64)
    df = np.asarray(df, dtype=np.float64)
    # Padding is counted in empty triplet slots as well as real documents.
    # The total counts nonempty texts. Padding never participates in pooling.
    mask = old > 0
    if (
        n <= 0
        or not mask.any()
        or old.shape != df.shape
        or mask[:5].any()
        or not ((df >= 0).all() and (df[1:] <= n).all() and (old >= 0).all() and np.isfinite(old).all())
    ):
        raise ValueError("invalid frequency or scale")
    idf = np.log((1 + n) / (1 + df[mask])).clip(0.1, 11.0)
    out = np.zeros_like(old)
    values = old[mask]
    out[mask] = values * (values / np.median(values)) ** scale_power * (idf / np.median(idf)) ** idf_power
    half = out.astype(np.float16)
    if not np.isfinite(half).all() or not np.array_equal(half > 0, mask):
        raise ValueError("unrepresentable scale")
    return half


def choose(candidates):
    ref = candidates[(0, 0)]

    def quality(k):
        score = sum(weight * (candidates[k][name] - ref[name]) for name, weight in METRICS.items())
        return score, -sum(map(abs, k)), k

    valid = [k for k, c in candidates.items() if all(c[m] >= ref[m] - 0.005 for m in METRICS)]
    best = max(valid, key=quality)
    return best if quality(best)[0] >= 0.001 else (0, 0)


def original(v, d):
    name = "full-tiny-vectors-" if d == 128 else "full-vectors-"
    return Path("planes" if d == 128 else "wide_planes") / str(v) / (name + str(d) + "-q1.pyz")


def calibrate(v, d, out):
    import torch
    from train_retrieval import blocks, validate

    source = Path("retrieval") / str(v)
    df = np.load(source / "df.npy")
    total = int((source / "total.txt").read_text())
    inp = original(v, d)
    enc = Encoder(inp)
    codes = decode_planes(enc.codes)
    y = torch.from_numpy(codes).float().cuda()
    dev = blocks(source, "dev")
    scores = {}
    for a in (-0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0):
        for b in (-0.5, -0.25, 0, 0.25, 0.5):
            w = scales(enc.weights, df, total, a, b)
            scores[a, b] = validate(dev, y * torch.from_numpy(w).cuda().float()[:, None], d)
    best = choose(scores)
    path = out / (str(d) + ".pyz")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        dest = Path(tmp) / path.name
        if best == (0, 0):
            shutil.copyfile(inp, dest)
        else:
            w = scales(enc.weights, df, total, *best)
            write_planes(enc.tok.to_str().encode(), (codes > 0).astype(np.uint8), w, 1, dest)
            packed = Encoder(dest)
            if not np.array_equal(packed.codes, enc.codes) or not np.array_equal(packed.weights, w):
                raise ValueError("export changed the codes or weights")
        dest.replace(path)
    print(v, d, best, scores[0, 0], scores[best])
    return {
        "selected": best,
        "dev": [[a, b, c] for (a, b), c in scores.items()],
        "input": digest(inp),
        "output": digest(path),
    }


def check(v, d, out):
    src = original(v, d)
    table = {}
    for role in ("main", "second"):
        ref = read(src.parent / role / ("bench-" + src.stem + ".json"))
        actual = read(out / role / ("bench-" + str(d) + ".json"))
        table[role] = (actual, ref)
    return compare({**table["main"][0], **table["second"][0]}, {**table["main"][1], **table["second"][1]})


def run():
    import torch
    from beir import ARCHIVES, HELD_OUT
    from bench_static import bench
    from low_bits import read_table

    torch.set_float32_matmul_precision("highest")
    root = Path("rescale")
    log = {}
    # Freeze all four selections before opening any test corpus.
    for v, d in MODELS:
        folder = root / str(v)
        folder.mkdir(parents=True, exist_ok=True)
        log[f"{v}/{d}"] = calibrate(v, d, folder)
    (root / "dev.json").write_text(json.dumps(log, allow_nan=False, indent=2))
    for v in sorted({p[0] for p in MODELS}):
        folder = root / str(v)
        names = [str(d) for size, d in MODELS if size == v]
        for mode, archives in (("main", ARCHIVES), ("second", HELD_OUT)):
            dest = folder / mode
            dest.mkdir(exist_ok=True)
            bench(
                Path("retrieval") / str(v),
                names,
                archives=archives,
                out=dest,
                mask_self=mode == "second",
                refs=Path("held_out" if mode == "second" else "."),
                reader=lambda path: read_table(folder / (path.name + ".pyz")),
            )
    report = {f"{v}/{d}": check(v, d, root / str(v)) for v, d in MODELS}
    print(report)
    (root / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    run()
