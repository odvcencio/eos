#!/usr/bin/env python3
"""Calibrate a spatial residual gain for the frozen native Eos SIDD denoiser."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile
import time

import numpy as np
from PIL import Image
from scipy.ndimage import convolve1d
from scipy.optimize import lsq_linear


PATCH = 256
TILE = 16
CROPS = 16
TEST_SCENES = {"007", "008"}
MODES = ("native", "global_blend", "spatial_blend", "global_gain", "spatial_gain", "oracle_tile_blend")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def calibration_images(path, identifiers):
    """Extract fixed 256px crops using the same grid as the held-out split."""
    with tarfile.open(path, "r:") as archive:
        pairs = {identifier: {} for identifier in identifiers}
        for member in archive:
            if not member.isfile():
                continue
            name = PurePosixPath(member.name)
            match = re.fullmatch(r"(NOISY|GT)_SRGB_(\d+)\.PNG", name.name, flags=re.I)
            if match:
                identifier = f"{name.parent.name}/{match[2]}"
                if identifier in pairs:
                    pairs[identifier][match[1].upper()] = member
        for identifier, pair in pairs.items():
            if set(pair) != {"NOISY", "GT"}:
                raise ValueError(f"Missing paired calibration capture {identifier}")
            crops = []
            for kind in ("NOISY", "GT"):
                with archive.extractfile(pair[kind]) as stream, Image.open(stream) as image:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
                height, width = rgb.shape[:2]
                if min(height, width) < PATCH:
                    raise ValueError(f"Calibration capture is smaller than a patch: {identifier}")
                crops.append(np.stack([
                    rgb[row:row+PATCH, col:col+PATCH] for row in np.linspace(0, height-PATCH, 4, dtype=int)
                    for col in np.linspace(0, width-PATCH, 4, dtype=int)
                ]))
            identifiers[identifier] = crops


def native_predict(binary, model, noisy, temp, flags=()):
    source, result = temp / "input.rgb", temp / "output.f32"
    noisy.tofile(source)
    report = json.loads(subprocess.check_output([
        str(binary), "bench-denoiser", "--width", str(PATCH), "--height", str(PATCH),
        "--predictions", str(result), *flags, str(model), str(source),
    ], text=True))
    if report["frames"] != len(noisy) or report["backend"] != "cuda":
        raise ValueError(f"Unexpected denoiser benchmark result: {report}")
    try:
        return np.fromfile(result, dtype="<f4").reshape(noisy.shape), report
    finally:
        result.unlink()


def scale_rgb(rgb8):
    return rgb8.astype(np.float32) / 255


def interpolate_tiles(tiles, tile_size=TILE):
    """Interpolate from tile centers and extend the outer centers to the image edges."""
    pos = (np.arange(PATCH, dtype=np.float32) + .5) / tile_size - .5
    lo = np.floor(pos).astype(np.int32)
    mix = (pos - lo).astype(np.float32)[:, None, None]
    low = lo.clip(0, PATCH // tile_size - 1)
    high = (lo + 1).clip(0, PATCH // tile_size - 1)
    rows = tiles[low] * (1 - mix) + tiles[high] * mix
    return rows[:, low] * (1 - mix.swapaxes(0, 1)) + rows[:, high] * mix.swapaxes(0, 1)


def tile_basis(rgb, residual=None):
    """Convex weights from local image statistics and optional correction strength."""
    n = PATCH // TILE
    y = (rgb[..., 0] + 2 * rgb[..., 1] + rgb[..., 2]) * .25
    down = (y[::2, ::2] + y[1::2, ::2] + y[::2, 1::2] + y[1::2, 1::2]) * .25
    checker = np.abs(y[::2, ::2] - y[1::2, ::2] - y[::2, 1::2] + y[1::2, 1::2]) * .5
    tiles = down.reshape(n, TILE // 2, n, TILE // 2).transpose(0, 2, 1, 3)
    light = tiles.mean(axis=(2, 3))
    activity = .5 * sum(np.abs(np.diff(tiles, axis=axis)).mean(axis=(2, 3)) for axis in (2, 3))
    noise = checker.reshape(n, TILE // 2, n, TILE // 2).mean(axis=(1, 3))
    # Averaging 2x2 pixels cuts independent noise by two. The difference of
    # two such averages has 1/sqrt(2) of the checkerboard noise amplitude.
    texture = np.clip((activity - .70710678 * noise) / .08, 0, 1)
    basis = np.stack([
        (1 - light) * (1 - texture), light * (1 - texture), (1 - light) * texture, light * texture
    ], axis=-1)
    if residual is not None:
        energy = (residual[..., 0]**2 + residual[..., 1]**2 + residual[..., 2]**2) / 3
        tile_energy = energy.reshape(n, TILE, n, TILE).mean(axis=(1, 3))
        correction = np.sqrt(tile_energy)
        fraction = (correction / (correction + noise + 1 / 255))[..., None]
        basis = np.concatenate((basis * (1 - fraction), basis * fraction), axis=-1)
    return basis


def capture_statistics(noisy, clean, native, correction_feature):
    columns = 8 if correction_feature else 4
    hessian, target = np.zeros((columns, columns)), np.zeros(columns)
    for x, truth, denoised in zip(noisy, clean, native, strict=True):
        x, truth = scale_rgb(x), scale_rgb(truth)
        residual = denoised - x
        tiles = tile_basis(x, residual if correction_feature else None)
        basis = interpolate_tiles(tiles).reshape(-1, columns)
        energy = np.sum(residual * residual, axis=-1).reshape(-1)
        goal = np.sum(residual * (truth - x), axis=-1).reshape(-1)
        # Weight frames by inverse baseline MSE to approximate mean log-MSE.
        scale = 1 / max(float(np.mean((denoised - truth) ** 2)), 1e-5)
        hessian += scale * (basis.T @ (energy[:, None] * basis))
        target += scale * (basis.T @ goal)
    return hessian, target


def fit_policy(hessian, target, cap, ridge):
    total = float(hessian.sum())
    if total <= 1e-12:
        return 1.0, np.ones_like(target)
    scalar = float(np.clip(target.sum() / total, 0, cap))
    # Factor the regularized normal equations into a small least-squares
    # problem. BVLS solves the box bounds without a gradient line search.
    gram = (hessian + hessian.T) / (2 * total) + ridge * np.eye(len(target))
    design = np.linalg.cholesky(gram).T
    response = np.linalg.solve(design.T, target / total + ridge * scalar)
    best = lsq_linear(design, response, bounds=(0., cap), method="bvls", tol=1e-12)
    if not best.success:
        raise RuntimeError(best.message)
    return scalar, np.clip(best.x, 0, cap)


def calibrate(noisy, clean, native, correction_feature):
    stats = [capture_statistics(x, y, d, correction_feature) for x, y, d in zip(noisy, clean, native, strict=True)]
    hessian = sum(stat[0] for stat in stats)
    target = sum(stat[1] for stat in stats)
    policies = {}
    for key, cap in (("blend", 1.0), ("gain", 1.25)):
        def holdout_loss(ridge):
            losses = []
            for h, t in stats:
                _, weights = fit_policy(hessian - h, target - t, cap, ridge)
                losses.append(float((weights @ h @ weights - 2 * t @ weights) / max(h.sum(), 1)))
            return np.mean(losses)

        ridge = min((.1, .025, .005), key=holdout_loss)
        scalar, strength = fit_policy(hessian, target, cap, ridge)
        policies[key] = {"global": scalar, "corners": strength.tolist(), "ridge": ridge, "cap": cap}
    return policies


def oracle_blend(rgb, truth, residual, tile_size=TILE):
    """Diagnostic fit using held-out clean pixels, with a constant strength per tile."""
    shape = (PATCH // tile_size, tile_size, PATCH // tile_size, tile_size, 3)
    dot = (residual * (truth - rgb)).reshape(shape).sum(axis=(1, 3, 4))
    energy = (residual * residual).reshape(shape).sum(axis=(1, 3, 4))
    strength = np.clip(dot / np.maximum(energy, 1e-12), 0, 1)
    return rgb + np.repeat(np.repeat(strength, tile_size, axis=0), tile_size, axis=1)[..., None] * residual


def clean_regions(truth):
    ticks = np.arange(-5, 6, dtype=np.float32)
    kernel = np.exp(-.5 * (ticks / 1.5)**2)
    kernel /= kernel.sum()

    def smooth(array):
        return convolve1d(convolve1d(array, kernel, axis=0, mode="constant"), kernel, axis=1, mode="constant")[5:-5, 5:-5]

    flat = smooth(truth * truth) - smooth(truth)**2 < .015**2
    gradients = [np.diff(truth, axis=axis) for axis in (0, 1)]
    return flat, [(gradient, np.abs(gradient) > .08) for gradient in gradients]


def quality(output, truth, flat, edges):
    output = np.rint(np.clip(output, 0, 1) * 255) / 255
    squared = (output - truth)**2
    edge_error, edge_count = 0.0, 0
    for axis, (gradient, mask) in enumerate(edges):
        edge_error += float(np.abs(np.diff(output, axis=axis) - gradient)[mask].sum(dtype=np.float64))
        edge_count += int(mask.sum())
    return [-10 * np.log10(max(float(squared.mean()), 1e-12)),
            squared[5:-5, 5:-5][flat].sum(dtype=np.float64), int(flat.sum()), edge_error, edge_count]


def measure(noisy, clean, native, policies, correction_feature):
    scores = {mode: [] for mode in MODES}
    latency = {mode: [] for mode in ("global_blend", "spatial_blend")}
    coeffs = {key: np.array(policy["corners"], dtype=np.float32) for key, policy in policies.items()}
    for x, y, denoised in zip(noisy, clean, native, strict=True):
        truth = scale_rgb(y)
        flat, edges = clean_regions(truth)
        outputs = {"native": denoised}
        start = time.perf_counter()
        x = scale_rgb(x)
        residual = denoised - x
        preparation = time.perf_counter() - start
        start = time.perf_counter()
        outputs["global_blend"] = x + policies["blend"]["global"] * residual
        latency["global_blend"].append((preparation + time.perf_counter() - start) * 1000)
        start = time.perf_counter()
        tiles = tile_basis(x, residual if correction_feature else None)
        strength = interpolate_tiles((tiles @ coeffs["blend"])[..., None])
        outputs["spatial_blend"] = x + strength * residual
        latency["spatial_blend"].append((preparation + time.perf_counter() - start) * 1000)
        outputs["global_gain"] = x + policies["gain"]["global"] * residual
        strength = interpolate_tiles((tiles @ coeffs["gain"])[..., None])
        outputs["spatial_gain"] = x + strength * residual
        outputs["oracle_tile_blend"] = oracle_blend(x, truth, residual)
        for mode, values in outputs.items():
            scores[mode].append(quality(values, truth, flat, edges))
    return scores, latency


def summarize(scores):
    a = np.array(scores, dtype=np.float64)
    psnr, flat_error, flat_count, edge_error, edge_count = a.sum(axis=0)
    return {"psnr_db": psnr / len(a), "flat_rmse": np.sqrt(flat_error / flat_count),
            "edge_gradient_mae": edge_error / edge_count,
            "psnr_by_capture_db": a[:, 0].reshape(-1, CROPS).mean(axis=1).tolist()}


def paired_psnr_range(cameras, mode, control):
    """Capture bootstrap stratified by device, conditional on the two test scenes."""
    rng = np.random.default_rng(17)
    replicates = np.zeros(4000)
    count = 0
    for modes in cameras.values():
        delta = np.array(modes[mode]["psnr_by_capture_db"]) - modes[control]["psnr_by_capture_db"]
        count += len(delta)
        replicates += delta[rng.integers(len(delta), size=(len(replicates), len(delta)))].sum(axis=1)
    return np.quantile(replicates / count, [.025, .975]).tolist()


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    metadata = load(args.cache / "captures.json")
    training = load(args.folds / "training.json")
    reference = load(args.folds / "benchmark.json")
    archive_sha = digest(args.archive)
    if not archive_sha == metadata["archive_sha256"] == training["archive_sha256"] == reference["archive_sha256"]:
        raise ValueError("SIDD archive, cache, and frozen models have different hashes")
    if digest(args.eos) != reference["eos_binary_sha256"]:
        raise ValueError("Expected the existing native binary used for the camera holdout")
    test_ids = {entry["id"]: index for index, entry in enumerate(metadata["test"])}
    calibration = {}
    for fold in training["folds"].values():
        if len(fold["calibration"]) != 8 or any(entry["scene"] in TEST_SCENES for entry in fold["calibration"]):
            raise ValueError("Expected eight calibration captures outside the held-out scenes")
        if any(entry["scene"] not in TEST_SCENES or entry["id"] not in test_ids for entry in fold["test"]):
            raise ValueError("Unexpected held-out capture")
        for entry in fold["calibration"]:
            calibration[entry["id"]] = None
    calibration_images(args.archive, calibration)
    print(f"Decoded {len(calibration)} calibration captures at the test crop size", flush=True)
    tests = tuple(np.load(args.cache / f"test-{name}.npy", mmap_mode="r") for name in ("x", "y"))
    profiles, cameras, timing = {}, {}, {}
    rollup = {mode: [] for mode in MODES}
    with tempfile.TemporaryDirectory(prefix="eos-sidd-strength-") as folder:
        temp = Path(folder)
        for camera, fold in training["folds"].items():
            cal_ids = [entry["id"] for entry in fold["calibration"]]
            noisy, clean = [np.stack([calibration[identifier][i] for identifier in cal_ids]) for i in (0, 1)]
            model = args.folds / camera / "io.mll"
            model_sha = digest(model)
            if model_sha != reference["results"][camera]["io"]["model_sha256"]:
                raise ValueError(f"Frozen model has changed for {camera}")
            result, _ = native_predict(args.eos, model, noisy.reshape(-1, PATCH, PATCH, 3), temp)
            profiles[camera] = {"model_sha256": model_sha, "calibration_captures": cal_ids,
                                "policies": calibrate(noisy, clean, result.reshape(noisy.shape), args.correction_feature)}
            print(f"Locked {camera} policy on calibration captures", flush=True)
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out / "profiles.json", {"tile_px": TILE, "correction_feature": args.correction_feature, "cameras": profiles})
        for camera, fold in training["folds"].items():
            indices = [test_ids[entry["id"]] for entry in fold["test"]]
            noisy, clean = [array[indices].reshape(-1, PATCH, PATCH, 3) for array in tests]
            result, native = native_predict(args.eos, args.folds / camera / "io.mll", noisy, temp)
            scores, cpu_times = measure(noisy, clean, result, profiles[camera]["policies"], args.correction_feature)
            cameras[camera] = {mode: summarize(rows) for mode, rows in scores.items()}
            expected = reference["results"][camera]["io"]["psnr_db"]
            if abs(cameras[camera]["native"]["psnr_db"] - expected) > .005:
                raise ValueError(f"Native {camera} did not reproduce the original holdout PSNR")
            for mode, rows in scores.items():
                rollup[mode].extend(rows)
            timing[camera] = {"native": native, "prototype_cpu_ms": {
                key: {"p50": float(np.median(v)), "p95": float(np.quantile(v, .95))} for key, v in cpu_times.items()}}
            print(camera, {mode: round(float(values["psnr_db"]), 4) for mode, values in cameras[camera].items()}, flush=True)
    overall = {mode: summarize(rows) for mode, rows in rollup.items()}
    ranges = {mode: paired_psnr_range(cameras, mode, control) for mode, control in (
        ("spatial_blend", "native"), ("spatial_blend", "global_blend"),
        ("spatial_gain", "native"), ("spatial_gain", "global_gain"))}
    save(args.out / "benchmark.json", {"archive_sha256": archive_sha, "test_scenes": sorted(TEST_SCENES),
         "calibration_captures_per_camera": 8, "test_captures": len(rollup["native"]) // CROPS,
         "patches": len(rollup["native"]), "patch_px": PATCH, "tile_px": TILE,
         "correction_feature": args.correction_feature, "eos_binary_sha256": reference["eos_binary_sha256"], "results": overall,
         "cameras": cameras, "paired_capture_bootstrap_95_db": ranges,
         "timing_protocol": {"native": "Eos batch-one host RGB8 to host RGB float32",
                             "prototype_cpu_ms": "NumPy host normalization and blend, including feature computation for the spatial map"},
         "timing": timing})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("archive", "cache", "folds", "eos", "out"):
        parser.add_argument(f"--{flag}", type=lambda raw: Path(raw).resolve(), required=True)
    parser.add_argument("--correction-feature", action="store_true", help="include local correction-to-noise ratio in the spatial model")
    run(parser.parse_args())
