#!/usr/bin/env python3
"""Distill SIDD tile oracle strengths into an Eos CUDA controller."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import block_diag, csr_matrix, kron

from bench_sidd_strength_map import (
    CROPS, PATCH, TEST_SCENES, TILE, calibration_images, clean_regions, digest, interpolate_tiles, load,
    native_predict, oracle_blend, paired_psnr_range, quality, save, scale_rgb, summarize,
)


FEATURES = 13
HIDDEN = 8
CONTEXT_FEATURES = 33
CONTEXT_HIDDEN = 12
TILES = PATCH // TILE
FINE_TILE = 8
PIXEL_MSE_INTERPOLATION = .75
FORMAT = "eos-denoiser-strength-v1"
CONTEXT_FORMAT = "eos-denoiser-strength-v2"
FINE_FORMAT = "eos-denoiser-strength-v3"
CONTEXT_FORMATS = (CONTEXT_FORMAT, FINE_FORMAT)


def haar(rgb):
    a, b, c, d = rgb[::2, ::2], rgb[::2, 1::2], rgb[1::2, ::2], rgb[1::2, 1::2]
    return tuple(x * .25 for x in (a + b + c + d, a + b - c - d, a - b + c - d, a - b - c + d))


def local_features(bands, residual_bands, extended, tile_size):
    low, hori, vert, diag = bands
    rl, rh, rv, rd = residual_bands
    tiles = PATCH // tile_size

    def mean_tile(values):
        return values.reshape(tiles, tile_size // 2, tiles, tile_size // 2, -1).mean(axis=(1, 3))

    def mean_rgb(values):
        return mean_tile(values).mean(axis=-1)

    light = (low[..., 0] + 2 * low[..., 1] + low[..., 2]) * .25
    mean = mean_tile(light)[..., 0]
    light_var = (mean_tile(light * light)[..., 0] - mean * mean).clip(0)
    checker = mean_rgb(diag * diag)
    activity = mean_rgb(hori * hori + vert * vert)
    low_energy = mean_rgb(rl * rl)
    hv_energy = mean_rgb(rh * rh + rv * rv)
    diag_energy = mean_rgb(rd * rd)
    energy = low_energy + hv_energy + diag_energy
    drift = mean_tile(rl)
    hv_dot = mean_rgb(-rh * hori - rv * vert)
    diag_dot = mean_rgb(-rd * diag)
    rms = np.sqrt(energy)
    eps = 1e-6
    components = [mean, np.sqrt(light_var), np.sqrt(checker), np.sqrt(activity), rms,
                  np.sqrt(low_energy), low_energy / (energy + eps), np.sqrt((drift * drift).mean(axis=-1)),
                  np.clip(hv_dot / (hv_energy + eps), -3, 3), np.clip(diag_dot / (diag_energy + eps), -3, 3),
                  np.clip((hv_dot + diag_dot) / (energy + eps), -3, 3),
                  rms / (rms + 2 * np.sqrt(checker) + 1 / 255)]
    if not extended:
        return np.stack(components, axis=-1)

    def mid_tile(values):
        return values.reshape(tiles, tile_size // 4, tiles, tile_size // 4, 3).mean(axis=(1, 3, 4))

    _, h4, v4, d4 = haar(low)
    _, rh4, rv4, rd4 = haar(rl)
    mid_energy = mid_tile(rh4 * rh4 + rv4 * rv4 + rd4 * rd4)
    mid_dot = mid_tile(-rh4 * h4 - rv4 * v4 - rd4 * d4)
    components.extend((np.sqrt(mid_tile(h4*h4 + v4*v4 + d4*d4)), np.sqrt(mid_energy),
                       np.clip(mid_dot / (mid_energy + eps), -3, 3), mid_energy / (energy + eps)))
    return np.stack(components, axis=-1)


def tile_features(rgb, residual, context=False, tile_size=TILE):
    """Use the same 3x3 neighborhood of 16px parents for both control grids."""
    bands, residual_bands = haar(rgb), haar(residual)
    local = local_features(bands, residual_bands, context, tile_size)
    if not context:
        return local
    coarse = local if tile_size == TILE else local_features(bands, residual_bands, True, TILE)
    padded = np.pad(coarse, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neighborhood = sum(padded[y:y+TILES, x:x+TILES] for y in range(3) for x in range(3)) / 9
    if tile_size != TILE:
        subdivisions = TILE // tile_size
        neighborhood = np.repeat(np.repeat(neighborhood, subdivisions, axis=0), subdivisions, axis=1)
    return np.concatenate((local, neighborhood), axis=-1)


def tile_training(noisy, clean, native, context=False, tile_size=TILE):
    features, energy, dots, pixel_risk = [], [], [], []
    tiles = PATCH // tile_size
    for x, y, d in zip(noisy, clean, native, strict=True):
        x, y = scale_rgb(x), scale_rgb(y)
        r = d - x
        features.append(tile_features(x, r, context, tile_size).reshape(tiles*tiles, -1))
        scale = 1 / max(float(np.mean((d - y)**2)), 1e-5)
        residual_energy = np.sum(r * r, axis=-1) * scale
        residual_dot = np.sum(r * (y - x), axis=-1) * scale
        shape = (tiles, tile_size, tiles, tile_size)
        energy.append(residual_energy.reshape(shape).sum(axis=(1, 3)).reshape(-1))
        dots.append(residual_dot.reshape(shape).sum(axis=(1, 3)).reshape(-1))
        if context:
            pixel_risk.append((residual_energy, residual_dot))
    return (*[np.concatenate(x).astype(np.float64) for x in (features, energy, dots)], pixel_risk)


def camera_scalars(records):
    by_camera = {}
    for camera, _, _, energy, dots, _ in records:
        total = by_camera.setdefault(camera, np.zeros(2))
        total += [energy.sum(), dots.sum()]
    return {camera: float(np.clip(dot / max(energy, 1e-12), 0, 1)) for camera, (energy, dot) in by_camera.items()}


def assemble(records, scalars):
    features, energy, dots = [], [], []
    for camera, _, x, e, d, _ in records:
        features.append(np.column_stack((x, np.full(len(x), scalars[camera]))))
        energy.append(e)
        dots.append(d)
    return tuple(np.concatenate(x) for x in (features, energy, dots))


def unpack(params, inputs, hidden):
    first = inputs * hidden
    return params[:first].reshape(inputs, hidden), params[first:first+hidden], params[first+hidden:-1], params[-1]


def interpolated_pixel_risk(records, tile_size, interpolation):
    """Reduce the pixel reconstruction objective to sparse tile coefficients."""
    pixels = np.arange(PATCH)
    tiles = PATCH // tile_size
    position = (pixels + .5) / tile_size - .5
    left = np.floor(position).astype(int)
    fraction = position - left
    columns = np.column_stack((left, left + 1)).clip(0, tiles - 1)
    coefficients = np.column_stack((1 - fraction, fraction))
    linear = csr_matrix((coefficients.ravel(), (np.repeat(pixels, 2), columns.ravel())), shape=(PATCH, tiles))
    nearest = csr_matrix((np.ones(PATCH), (pixels, pixels // tile_size)), shape=(PATCH, tiles))
    basis = interpolation * kron(linear, linear, format="csr") + (1 - interpolation) * kron(nearest, nearest, format="csr")
    transpose = basis.T.tocsr()
    matrices, targets = [], []
    for record in records:
        for energy, dot in record[5]:
            matrices.append(transpose @ basis.multiply(energy.reshape(-1, 1)).tocsr())
            targets.append(transpose @ dot.ravel())
    return block_diag(matrices, format="csr"), np.concatenate(targets)


def fit(total, hidden_size, pixel_risk=None):
    x, energy, dot = total
    inputs = x.shape[1]
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(.001)
    norm = (x - mean) / scale
    labels = np.clip(dot / np.maximum(energy, 1e-12), 0, 1) - x[:, -1]
    inverse_energy = 1 / energy.sum()
    weights = energy * inverse_energy
    rng = np.random.default_rng(41)
    initial = rng.normal(0, .06, (inputs + 2) * hidden_size + 1)
    initial[-1] = 0

    def loss(params, pixel_risk=None):
        w, b, v, c = unpack(params, inputs, hidden_size)
        hidden = np.tanh(norm @ w + b)
        deviation = hidden @ v + c
        if pixel_risk is None:
            error = deviation - labels
            error_loss = weights @ (error * error)
            delta = 2 * weights * error
        else:
            hessian, target = pixel_risk
            raw_strength = x[:, -1] + deviation
            strength = raw_strength.clip(0, 1)
            response = hessian @ strength
            error_loss = (strength @ (response - 2 * target)) * inverse_energy
            delta = 2 * inverse_energy * (response - target) * ((raw_strength > 0) & (raw_strength < 1))
        dh = delta[:, None] * v * (1 - hidden * hidden)
        grad = np.concatenate(((norm.T @ dh).ravel(), dh.sum(axis=0), hidden.T @ delta, [delta.sum()]))
        ridge = 4e-5
        return float(error_loss + ridge * (params @ params)), grad + 2 * ridge * params

    def optimize(start, objective, steps):
        result = minimize(loss, start, args=(objective,), jac=True, method="L-BFGS-B",
                          options={"maxiter": steps, "ftol": 1e-9})
        if not np.isfinite(result.fun) or result.fun > loss(start, objective)[0]:
            raise RuntimeError(f"Unusable controller fit: {result.message}")
        return result.x

    params = optimize(initial, None, 72)
    if pixel_risk is not None:
        params = optimize(params, pixel_risk, 72)
    w, b, v, c = unpack(params, inputs, hidden_size)
    w = w / scale[:, None]
    b = b - mean @ w
    return w, b, v, c


def predict(network, data):
    w, b, v, c = network
    return np.tanh(data @ w + b) @ v + c


def interpolation_terms(strengths, validation, tile_size=TILE):
    linear, quadratic = 0., 0.
    tiles = PATCH // tile_size
    for gains, (energy, dot) in zip(strengths.reshape(-1, tiles, tiles),
                                   (risk for record in validation for risk in record[5]), strict=True):
        nearest = np.repeat(np.repeat(gains, tile_size, axis=0), tile_size, axis=1)
        smooth = interpolate_tiles(gains[..., None], tile_size)[..., 0]
        delta = smooth - nearest
        linear += 2 * float(np.sum((nearest * energy - dot) * delta, dtype=np.float64))
        quadratic += float(np.sum(energy * delta * delta, dtype=np.float64))
    return linear, quadratic


def cross_validate(records, context, tile_size=TILE, objective="oracle"):
    scenes = sorted({row[1] for row in records})
    choices = (0., .25, .5, .75, 1.)
    mixes = (0., .25, .5, .75, 1.) if context else (1.,)
    if objective == "pixel-mse":
        mixes = (PIXEL_MSE_INTERPOLATION,)
    interpolation = np.array(mixes)
    delta = np.zeros((len(choices), len(interpolation)))
    pixels = 0
    for held in (set(scenes[i::3]) for i in range(3)):
        training = [row for row in records if row[1] not in held]
        validation = [row for row in records if row[1] in held]
        scalars = camera_scalars(training)
        risk = interpolated_pixel_risk(training, tile_size, mixes[0]) if objective == "pixel-mse" else None
        network = fit(assemble(training, scalars), CONTEXT_HIDDEN if context else HIDDEN, risk)
        del risk
        x, energy, dot = assemble(validation, scalars)
        scalar = x[:, -1]
        residual = predict(network, x)
        for i, blend in enumerate(choices):
            strengths = np.clip(scalar + blend * residual, 0, 1)
            delta[i] += np.sum((strengths * strengths - scalar * scalar) * energy - 2 * (strengths - scalar) * dot)
            if context and blend != 0:
                linear, quadratic = interpolation_terms(strengths, validation, tile_size)
                delta[i] += linear * interpolation + quadratic * interpolation**2
        pixels += len(x) * tile_size * tile_size * 3
    # Each crop was weighted by inverse native MSE, so the delta is in
    # units of that crop's baseline MSE, pooled over all calibration pixels.
    delta /= pixels
    gain, interp = np.unravel_index(np.argmin(delta), delta.shape)
    if not context:
        return choices[gain], 1., {str(blend): float(row[0]) for blend, row in zip(choices, delta, strict=True)}
    return choices[gain], float(interpolation[interp]), {
        str(blend): {str(float(k)): float(v) for k, v in zip(interpolation, row, strict=True)}
        for blend, row in zip(choices, delta, strict=True)}


def controller_payload(model_sha, scalar, network, blend, interpolation, context, tile_size):
    w, b, v, c = network
    parameters = np.concatenate((np.column_stack((b, w.T)).ravel(), [c * blend], v * blend))
    profile_format = FINE_FORMAT if tile_size == FINE_TILE else (CONTEXT_FORMAT if context else FORMAT)
    obj = {"format": profile_format, "model_sha256": model_sha, "scalar": scalar,
           "parameters": [float(f"{value:.9g}") for value in parameters]}
    if context:
        obj["interpolation"] = interpolation
    return obj


def train(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.tile_size == FINE_TILE and not args.context:
        raise ValueError("8px strengths require the contextual features")
    if args.objective == "pixel-mse" and not args.context:
        raise ValueError("Interpolated pixel MSE requires the contextual controller")
    reference = load(args.folds / "benchmark.json")
    folds = load(args.folds / "training.json")
    archive_sha = digest(args.archive)
    if not archive_sha == reference["archive_sha256"] == folds["archive_sha256"]:
        raise ValueError("Expected the archived SIDD pairs used to fit the frozen models")
    if digest(args.eos) != reference["eos_binary_sha256"]:
        raise ValueError("Expected the original native Eos SIDD executable for calibration")
    identifiers = {}
    for fold in folds["folds"].values():
        captures = fold["calibration"]
        if len(captures) != 8 or any(entry["scene"] in TEST_SCENES for entry in captures):
            raise ValueError("A calibration capture overlaps the test scenes")
        for entry in captures:
            identifiers[entry["id"]] = None
    calibration_images(args.archive, identifiers)
    records = []
    with tempfile.TemporaryDirectory(prefix="eos-sidd-oracle-") as scratch:
        for camera, fold in folds["folds"].items():
            captures = fold["calibration"]
            input_rgb, clean_rgb = [np.stack([identifiers[entry["id"]][side] for entry in captures]) for side in (0, 1)]
            model = args.folds / camera / "io.mll"
            if digest(model) != reference["results"][camera]["io"]["model_sha256"]:
                raise ValueError(f"Unexpected model for camera {camera}")
            output, _ = native_predict(args.eos, model, input_rgb.reshape(-1, PATCH, PATCH, 3), Path(scratch))
            for entry, noisy, clean, native in zip(captures, input_rgb, clean_rgb, output.reshape(input_rgb.shape), strict=True):
                records.append((camera, entry["scene"], *tile_training(noisy, clean, native, args.context, args.tile_size)))
            print(f"Collected oracle strengths for {camera} on {len(captures)} calibration captures", flush=True)
    blend, interpolation, cv = cross_validate(records, args.context, args.tile_size, args.objective)
    print(f"Calibration scenes selected controller blend {blend:g} and interpolation {interpolation:g}: {cv}", flush=True)
    scalars = camera_scalars(records)
    risk = interpolated_pixel_risk(records, args.tile_size, interpolation) if args.objective == "pixel-mse" else None
    network = fit(assemble(records, scalars), CONTEXT_HIDDEN if args.context else HIDDEN, risk)
    args.out.mkdir(parents=True)
    for camera, scalar in scalars.items():
        model_sha = reference["results"][camera]["io"]["model_sha256"]
        save(args.out / f"{camera}.controller.json", controller_payload(model_sha, scalar, network, blend,
             interpolation, args.context, args.tile_size))
    save(args.out / "training.json", {"archive_sha256": archive_sha, "test_scenes": sorted(TEST_SCENES),
         "calibration": {camera: [row["id"] for row in fold["calibration"]] for camera, fold in folds["folds"].items()},
         "oracle_tiles": sum(len(row[2]) for row in records), "tile_px": args.tile_size,
         "feature_count": CONTEXT_FEATURES if args.context else FEATURES,
         "hidden_width": CONTEXT_HIDDEN if args.context else HIDDEN, "objective": args.objective,
         "scalars": scalars, "selected_blend": blend, "selected_interpolation": interpolation,
         "cv_relative_mse_delta": cv})


def host_controller(rgb, native, profile):
    scalar = profile["scalar"]
    context = profile["format"] in CONTEXT_FORMATS
    tile_size = FINE_TILE if profile["format"] == FINE_FORMAT else TILE
    features, hidden = (CONTEXT_FEATURES, CONTEXT_HIDDEN) if context else (FEATURES, HIDDEN)
    params = np.asarray(profile["parameters"], dtype=np.float64)
    rows = params[:hidden*(features+1)].reshape(hidden, features+1)
    bias, projection = params[hidden*(features+1)], params[-hidden:]
    residual = native - rgb
    inputs = tile_features(rgb, residual, context, tile_size)
    inputs = np.concatenate((inputs, np.full((*inputs.shape[:2], 1), scalar)), axis=-1)
    strengths = np.clip(scalar + np.tanh(inputs @ rows[:, 1:].T + rows[:, 0]) @ projection + bias, 0, 1)
    interpolation = profile.get("interpolation", 1)
    if interpolation == 1:
        gain = interpolate_tiles(strengths[..., None], tile_size)
    else:
        nearest = np.repeat(np.repeat(strengths, tile_size, axis=0), tile_size, axis=1)[..., None]
        gain = nearest + interpolation * (interpolate_tiles(strengths[..., None], tile_size) - nearest)
    return rgb + gain * residual


def score(native, predictions, noisy, clean, scalar, profiles):
    by_mode = {mode: [] for mode in ("native", *predictions, "oracle_tile")}
    fine = any(profile["format"] == FINE_FORMAT for profile in profiles.values())
    if fine:
        by_mode["oracle_fine_tile"] = []
    parity = {mode: 0. for mode in predictions}
    for i, (x, y, d) in enumerate(zip(noisy, clean, native, strict=True)):
        rgb, truth = scale_rgb(x), scale_rgb(y)
        residual = d - rgb
        score_inputs = {"native": d, **{mode: data[i] for mode, data in predictions.items()},
                        "oracle_tile": oracle_blend(rgb, truth, residual)}
        if fine:
            score_inputs["oracle_fine_tile"] = oracle_blend(rgb, truth, residual, FINE_TILE)
        flat, edges = clean_regions(truth)
        for mode, prediction in score_inputs.items():
            if not np.isfinite(prediction).all() or prediction.min() < 0 or prediction.max() > 1:
                raise ValueError(f"Invalid RGB output for {mode}")
            by_mode[mode].append(quality(prediction, truth, flat, edges))
        parity["scalar"] = max(parity["scalar"], float(np.max(np.abs(predictions["scalar"][i] - (rgb + scalar * residual)))))
        for mode, profile in profiles.items():
            delta = float(np.max(np.abs(predictions[mode][i] - host_controller(rgb, d, profile))))
            parity[mode] = max(parity[mode], delta)
    if parity["scalar"] > 2e-5 or max(parity.values()) > 2e-4:
        raise ValueError(f"Eos disagrees with the reference: {parity}")
    return by_mode, {f"{mode}_max_abs": delta for mode, delta in parity.items()}


def timings(binary, model, frames, modes, first_mode, collect_samples, repeats):
    results = {mode: [] for mode in modes}
    sample_flag = ("--latency-samples",) if collect_samples else ()
    for i in range(repeats):
        order = list(modes)
        offset = (i + first_mode) % len(order)
        order = order[offset:] + order[:offset]
        for mode in order:
            report = json.loads(subprocess.check_output([
                str(binary), "bench-denoiser", "--warmup", "32", *sample_flag, *modes[mode], str(model), str(frames)
            ], text=True))
            if report["backend"] != "cuda" or report["strength_mode"] != ("constant" if mode == "scalar" else "controller"):
                raise ValueError("Native benchmark used an unexpected restoration backend")
            if collect_samples and len(report["latency_samples_ms"]) != report["frames"]:
                raise ValueError("Missing warm timing samples")
            results[mode].append(report)
    return results


def benchmark(args):
    report_path = args.report or args.out / "benchmark.json"
    if report_path.exists():
        raise FileExistsError(report_path)
    prepared = load(args.cache / "captures.json")
    folds = load(args.folds / "training.json")
    reference = load(args.folds / "benchmark.json")
    training = load(args.out / "training.json")
    if not prepared["archive_sha256"] == folds["archive_sha256"] == training["archive_sha256"]:
        raise ValueError("SIDD cache and profiles have different archive hashes")
    if args.timing_repeats < 1:
        raise ValueError("Expected at least one timing repeat")
    comparisons = {name: path for name, path in (("local_controller", args.local_profiles),
                                                  ("reference_controller", args.reference_profiles)) if path}
    for name, path in comparisons.items():
        other = load(path / "training.json")
        if other["calibration"] != training["calibration"] or other["archive_sha256"] != training["archive_sha256"]:
            raise ValueError(f"{name} used a different calibration split")
    test_ids = {entry["id"]: index for index, entry in enumerate(prepared["test"])}
    tests = [np.load(args.cache / f"test-{key}.npy", mmap_mode="r") for key in ("x", "y")]
    captures, latencies, parity, pooled = {}, {}, {}, {}
    device = subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    with tempfile.TemporaryDirectory(prefix="eos-sidd-controller-test-") as scratch:
        directory = Path(scratch)
        for i, (camera, fold) in enumerate(folds["folds"].items()):
            cal_ids = training["calibration"][camera]
            if cal_ids != [row["id"] for row in fold["calibration"]] or any(identifier in test_ids for identifier in cal_ids):
                raise ValueError(f"Calibration and held-out captures overlap for {camera}")
            heldout = fold["test"]
            if any(row["scene"] not in TEST_SCENES for row in heldout):
                raise ValueError(f"Unexpected test scene for {camera}")
            indices = [test_ids[entry["id"]] for entry in heldout]
            noisy, clean = [array[indices].reshape(-1, PATCH, PATCH, 3) for array in tests]
            model = args.folds / camera / "io.mll"
            profile_path = args.out / f"{camera}.controller.json"
            profile = load(profile_path)
            modes = {"scalar": ("--strength", str(profile["scalar"]))}
            profiles = {}
            for name, path in comparisons.items():
                other = path / f"{camera}.controller.json"
                modes[name] = ("--strength-controller", str(other))
                profiles[name] = load(other)
            modes["controller"] = ("--strength-controller", str(profile_path))
            profiles["controller"] = profile
            base, _ = native_predict(args.eos, model, noisy, directory)
            predictions = {mode: native_predict(args.eos, model, noisy, directory, flags)[0] for mode, flags in modes.items()}
            rows, parity[camera] = score(base, predictions, noisy, clean, profile["scalar"], profiles)
            captures[camera] = {mode: summarize(values) for mode, values in rows.items()}
            if abs(captures[camera]["native"]["psnr_db"] - reference["results"][camera]["io"]["psnr_db"]) > .005:
                raise ValueError(f"Native {camera} did not reproduce the original PSNR")
            collect_samples = profile["format"] in CONTEXT_FORMATS
            latencies[camera] = timings(args.eos, model, directory / "input.rgb", modes, i, collect_samples, args.timing_repeats)
            for mode, values in rows.items():
                pooled.setdefault(mode, []).extend(values)
            print(camera, {mode: round(float(values["psnr_db"]), 4) for mode, values in captures[camera].items()},
                  "CUDA/reference max", parity[camera]["controller_max_abs"], flush=True)
    report = {"hardware": device, "eos_binary_sha256": digest(args.eos), "training_sha256": digest(args.out / "training.json"),
              "archive_sha256": training["archive_sha256"], "test_scenes": sorted(TEST_SCENES),
              "controller_format": profile["format"],
              "patches": len(pooled["native"]), "test_captures": len(pooled["native"]) // CROPS,
              "controller_file_bytes": {camera: (args.out / f"{camera}.controller.json").stat().st_size for camera in captures},
              "results": {mode: summarize(rows) for mode, rows in pooled.items()}, "cameras": captures,
              "controller_vs_scalar_paired_capture_bootstrap_95_db": paired_psnr_range(captures, "controller", "scalar"),
              "native_reference_parity": parity, "latency": latencies}
    if collect_samples:
        pooled_latency = {}
        for mode in modes:
            samples = sorted(value for camera in latencies.values() for run in camera[mode] for value in run["latency_samples_ms"])
            pooled_latency[mode] = {f"p{pct}": samples[(len(samples)*pct + 99)//100 - 1] for pct in (50, 95, 99)}
            pooled_latency[mode]["samples"] = len(samples)
        report["pooled_warm_latency_ms"] = pooled_latency
    if args.local_profiles:
        report["local_training_sha256"] = digest(args.local_profiles / "training.json")
        report["controller_vs_local_paired_capture_bootstrap_95_db"] = paired_psnr_range(captures, "controller", "local_controller")
    if args.reference_profiles:
        report["reference_training_sha256"] = digest(args.reference_profiles / "training.json")
        report["controller_vs_reference_paired_capture_bootstrap_95_db"] = paired_psnr_range(captures, "controller", "reference_controller")
    save(report_path, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    phases = parser.add_subparsers(required=True)
    for action, dataset_arg in ((train, "archive"), (benchmark, "cache")):
        phase = phases.add_parser(action.__name__)
        for flag in (dataset_arg, "folds", "eos", "out"):
            phase.add_argument(f"--{flag}", type=lambda raw: Path(raw).resolve(), required=True)
        if action is train:
            phase.add_argument("--context", action="store_true", help="train with neighboring tiles and two Haar scales")
            phase.add_argument("--tile-size", type=int, choices=(TILE, FINE_TILE), default=TILE)
            phase.add_argument("--objective", choices=("oracle", "pixel-mse"), default="oracle",
                               help="fit tile oracle labels or refine the fit on interpolated pixel MSE")
        else:
            phase.add_argument("--local-profiles", type=lambda raw: Path(raw).resolve(), help="existing local-only controllers for an extra matched baseline")
            phase.add_argument("--reference-profiles", type=lambda raw: Path(raw).resolve(), help="existing wider-context controllers for a matched baseline")
            phase.add_argument("--timing-repeats", type=int, default=3, help="warm timing passes per camera and mode")
            phase.add_argument("--report", type=lambda raw: Path(raw).resolve(), help="optional separate report for a second native build")
        phase.set_defaults(run=action)
    args = parser.parse_args()
    args.run(args)
