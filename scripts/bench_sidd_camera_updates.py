#!/usr/bin/env python3
"""Compare sub-2 KiB camera updates with full W4 fine-tuning on SIDD Small."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench_sidd_denoiser import (
    BODY, Restorer, export_arrays, measure_quality, read_arrays, sha256, train_pairs,
    weight_payload, write_report,
)

CAMERAS = ("G4", "GP", "IP", "N6", "S6")
TEST_SCENES = ("007", "008")
TRAIN_PATCH = 64
TRAIN_CROPS = 48
TEST_PATCH = 256
TEST_CROPS = 16
UPDATE_BUDGET = 2048
QUALITY_GAP_DB = 0.5


class ChannelCalibration(nn.Module):
    """Keep Q4 coordinate codes fixed and learn scales and selected bias offsets."""

    def __init__(self, base, name):
        super().__init__()
        packed = base[f"{name}.q4"]
        codes = np.column_stack((packed & 15, packed >> 4)).reshape(16, 16, 3, 3)
        self.register_buffer("codes", torch.from_numpy(codes.astype(np.float32) - 8))
        self.register_buffer("scale", torch.from_numpy(base[f"{name}.scale"].astype(np.float32)))
        self.register_buffer("bias", torch.from_numpy(base[f"{name}.bias"].astype(np.float32)))
        self.log_gain = nn.Parameter(torch.zeros(16))
        self.bias_delta = nn.Parameter(torch.zeros(16)) if name in BODY[-2:] else None
        self.stride = 2 if name in BODY[:2] else 1

    @staticmethod
    def half_forward(value):
        return value.detach().half().float() + (value - value.detach())

    def gain(self):
        return self.half_forward(self.log_gain.clamp(-1.0, 1.0).exp())

    def offset_bias(self):
        if self.bias_delta is None:
            return self.bias
        return self.half_forward(self.bias + self.bias_delta)

    def forward(self, feature):
        weight = self.codes * (self.scale * self.gain())[:, None, None, None]
        return F.conv2d(feature, weight, self.offset_bias(), stride=self.stride, padding=1)


def prepare_images(archive, cache, seed):
    rng = np.random.default_rng(seed)
    train_x, train_y, test_x, test_y = [], [], [], []
    train_ids, test_ids = [], []
    for (scene, frame), noisy, clean in train_pairs(archive):
        _, physical, camera, *_ = scene.split("_")
        if noisy.shape != clean.shape:
            raise ValueError(f"Mismatched noisy/clean pair for {scene}")
        name = {"id": f"{scene}/{frame}", "camera": camera, "scene": physical}
        height, width, _ = noisy.shape
        if physical in TEST_SCENES:
            coords = [(int(row), int(col)) for row in np.linspace(0, height-TEST_PATCH, 4)
                      for col in np.linspace(0, width-TEST_PATCH, 4)]
            test_x.append(np.stack([noisy[r:r+TEST_PATCH, c:c+TEST_PATCH] for r, c in coords]))
            test_y.append(np.stack([clean[r:r+TEST_PATCH, c:c+TEST_PATCH] for r, c in coords]))
            test_ids.append(name)
        else:
            crops_x, crops_y = [], []
            for _ in range(TRAIN_CROPS):
                row = rng.integers(0, height-TRAIN_PATCH+1)
                col = rng.integers(0, width-TRAIN_PATCH+1)
                sy, sx = rng.choice((-1, 1), size=2)
                crops_x.append(noisy[row:row+TRAIN_PATCH, col:col+TRAIN_PATCH][::sy, ::sx])
                crops_y.append(clean[row:row+TRAIN_PATCH, col:col+TRAIN_PATCH][::sy, ::sx])
            train_x.append(np.stack(crops_x))
            train_y.append(np.stack(crops_y))
            train_ids.append(name)
    for name, data in (("train-x", train_x), ("train-y", train_y), ("test-x", test_x), ("test-y", test_y)):
        np.save(cache / f"{name}.npy", np.stack(data), allow_pickle=False)
    metadata = {"train": train_ids, "test": test_ids, "archive_sha256": sha256(archive), "patch_seed": seed}
    write_report(cache / "captures.json", metadata)
    print(f"Prepared {len(train_ids)} source/calibration and {len(test_ids)} test captures", flush=True)


def choose_calibration(captures, camera, count, seed):
    by_scene = {}
    for index, capture in enumerate(captures):
        if capture["camera"] == camera:
            by_scene.setdefault(capture["scene"], []).append(index)
    rng = np.random.default_rng(seed)
    buckets = [list(rng.permutation(group)) for group in by_scene.values()]
    indices = []
    while len(indices) < count and any(buckets):
        for bucket in buckets:
            if bucket and len(indices) < count:
                indices.append(int(bucket.pop()))
    if len(indices) != count:
        raise ValueError(f"Only {len(indices)} calibration captures available for {camera}")
    return indices


def fit(base, data, ids, mode, seed, steps, batch, device):
    model = Restorer(base, train_all=mode == "full")
    if mode == "io-affine":
        for name in BODY:
            setattr(model, name, ChannelCalibration(base, name))
    model.to(device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00015)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        captures = rng.choice(ids, batch)
        patches = rng.integers(0, TRAIN_CROPS, size=batch)
        noisy, clean = [torch.from_numpy(pixels[captures, patches]).to(device).permute(0, 3, 1, 2).float() / 255
                        for pixels in data]
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(noisy), clean)
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 300 == 0 or step + 1 == steps:
            print(f"  {mode} {step+1}/{steps} batch MSE {loss.item():.6f}", flush=True)
    arrays = export_arrays(model, base, mode == "full")
    extension = b""
    if mode == "io-affine":
        gains, biases = [], []
        for name in BODY:
            layer = getattr(model, name)
            gain = layer.gain().detach().cpu().numpy().astype("<f2")
            gains.append(gain.tobytes())
            arrays[f"{name}.scale"] = base[f"{name}.scale"] * gain.astype(np.float32)
            if layer.bias_delta is not None:
                bias = layer.offset_bias().detach().cpu().numpy().astype("<f2")
                biases.append(bias.tobytes())
                arrays[f"{name}.bias"] = bias
        extension = b"".join(gains + biases)
    if mode != "full":
        for name in BODY:
            np.testing.assert_array_equal(arrays[f"{name}.q4"], base[f"{name}.q4"])
    return arrays, extension, sum(p.numel() for p in params)


def train_folds(args, metadata, device):
    starting = read_arrays(args.starting_weights)
    data = tuple(np.load(args.work_dir / f"train-{key}.npy", mmap_mode="r") for key in ("x", "y"))
    folds = {}
    for camera in CAMERAS:
        output = args.out_dir / camera
        output.mkdir(parents=True, exist_ok=True)
        source = [i for i, capture in enumerate(metadata["train"]) if capture["camera"] != camera]
        calibration = choose_calibration(metadata["train"], camera, args.calibration_captures, args.seed)
        test = [i for i, capture in enumerate(metadata["test"]) if capture["camera"] == camera]
        if not test:
            raise ValueError(f"No test captures for {camera}")
        print(f"{camera}: {len(source)} source, {len(calibration)} calibration, {len(test)} test captures", flush=True)
        base, _, _ = fit(starting, data, source, "full", args.seed, args.source_steps, args.batch, device)
        np.savez(output / "source.npz", **base)
        variants = {"source": {"trainable_parameters": 0}}
        for mode in ("io", "io-affine", "full"):
            arrays, extension, parameters = fit(base, data, calibration, mode, args.seed+1, args.adapt_steps, args.batch, device)
            np.savez(output / f"{mode}.npz", **arrays)
            if mode != "full":
                ends = [arrays[f"{name}.{field}"].tobytes() for name in ("stem", "head") for field in ("weight", "bias")]
                (output / f"{mode}.body").write_bytes(b"".join(ends) + extension)
            variants[mode] = {"trainable_parameters": parameters}
        folds[camera] = {
            "source_captures": len(source),
            "calibration": [metadata["train"][i] for i in calibration],
            "test": [metadata["test"][i] for i in test],
            "variants": variants,
        }
    write_report(args.out_dir / "training.json", {
        "dataset": "SIDD Small sRGB", "archive_sha256": metadata["archive_sha256"],
        "starting_weights_sha256": sha256(args.starting_weights), "source_steps": args.source_steps,
        "adapt_steps": args.adapt_steps, "batch": args.batch, "seed": args.seed,
        "test_scenes": TEST_SCENES, "test_crops_per_capture": TEST_CROPS, "train_crops_per_capture": TRAIN_CROPS,
        "folds": folds,
    })


def make_update(base_path, body, mode):
    version = {"io": 0, "io-affine": 1}[mode]
    content = b"EOSW4UP1" + bytes.fromhex(sha256(base_path)) + bytes([version]) + body
    update = content + hashlib.sha256(content).digest()
    if len(update) > UPDATE_BUDGET:
        raise ValueError(f"{mode} update is {len(update)} bytes")
    return update


def pack_model(eos, source, model, scratch):
    scratch.write_bytes(weight_payload(source))
    subprocess.run([str(eos), "pack-denoiser", str(scratch), str(model)], check=True)


def benchmark_folds(args, metadata, device):
    test_idx = [entry["id"] for entry in metadata["test"]]
    test_x, test_y = [np.load(args.work_dir / f"test-{name}.npy", mmap_mode="r") for name in ("x", "y")]
    training = json.loads((args.out_dir / "training.json").read_text())
    if training["archive_sha256"] != metadata["archive_sha256"]:
        raise ValueError("Benchmark cache and training use different SIDD data")
    folds = {}
    with tempfile.TemporaryDirectory(dir=args.work_dir, prefix="camera-native-") as temp:
        folder = Path(temp)
        for camera, fold in training["folds"].items():
            results = {}
            output = args.out_dir / camera
            indices = [test_idx.index(entry["id"]) for entry in fold["test"]]
            noisy = test_x[indices].reshape(-1, TEST_PATCH, TEST_PATCH, 3)
            clean = test_y[indices].reshape(noisy.shape)
            source = folder / "input.rgb"
            noisy.tofile(source)
            results["noisy"] = measure_quality(noisy, clean, device, blocks_per_capture=TEST_CROPS)
            base_path = output / "source.mll"
            for mode in ("source", "io", "io-affine", "full"):
                arrays = read_arrays(output / f"{mode}.npz")
                model_path = output / f"{mode}.mll"
                update_bytes = None
                if mode in ("io", "io-affine"):
                    update_path = output / f"{mode}.eos-update"
                    update = make_update(base_path, (output / f"{mode}.body").read_bytes(), mode)
                    update_path.write_bytes(update)
                    update_bytes = len(update)
                    subprocess.run([str(args.eos), "apply-denoiser-update", str(base_path), str(update_path), str(model_path)], check=True)
                    direct = folder / "direct.mll"
                    pack_model(args.eos, arrays, direct, folder / "weights.bin")
                    if direct.read_bytes() != model_path.read_bytes():
                        raise ValueError(f"Native update differs from Python merged export for {camera} {mode}")
                else:
                    pack_model(args.eos, arrays, model_path, folder / "weights.bin")
                predicted = folder / f"{camera}-{mode}.f32"
                bench = subprocess.run([str(args.eos), "bench-denoiser", "--predictions", str(predicted),
                                        str(model_path), str(source)], check=True, stdout=subprocess.PIPE, text=True)
                native = np.memmap(predicted, dtype="<f4", mode="r", shape=noisy.shape)
                reference = Restorer(arrays).to(device).eval()
                quality = measure_quality(native, clean, device, reference, noisy, blocks_per_capture=TEST_CROPS)
                results[mode] = {**quality, **json.loads(bench.stdout), **fold["variants"][mode],
                                 "update_bytes": update_bytes, "model_sha256": sha256(model_path)}
                print(f"{camera} {mode:10s} {quality['psnr_db']:.3f} dB  update={update_bytes}", flush=True)
                del native
                predicted.unlink()
            folds[camera] = results
    scores = {}
    for mode in ("io", "io-affine"):
        gaps = {camera: results["full"]["psnr_db"] - results[mode]["psnr_db"]
                for camera, results in folds.items()}
        scores[mode] = {"gap_to_full_db_by_camera": gaps, "worst_gap_db": max(gaps.values()),
                        "passes_all_cameras": all(gap <= QUALITY_GAP_DB and folds[camera][mode]["update_bytes"] <= UPDATE_BUDGET
                                                  for camera, gap in gaps.items())}
    write_report(args.out_dir / "benchmark.json", {
        "goal": {"max_update_bytes": UPDATE_BUDGET, "max_gap_to_full_db_per_camera": QUALITY_GAP_DB},
        "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU reference",
        "eos_binary_sha256": sha256(args.eos), "archive_sha256": metadata["archive_sha256"],
        "test_scenes": TEST_SCENES, "test_patches": len(test_idx) * TEST_CROPS,
        "results": folds, "gate": scores,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starting-weights", type=Path)
    parser.add_argument("--train-tar", type=Path)
    parser.add_argument("--eos", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "benchmark", "all"), default="all")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--source-steps", type=int, default=1200)
    parser.add_argument("--adapt-steps", type=int, default=480)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--calibration-captures", type=int, default=8)
    args = parser.parse_args()
    if min(args.source_steps, args.adapt_steps, args.batch, args.calibration_captures) < 1:
        parser.error("steps, batch, and calibration captures must be positive")
    if args.phase in ("train", "all") and not (args.train_tar and args.starting_weights):
        parser.error("training requires --train-tar and --starting-weights")
    if args.phase in ("benchmark", "all") and not args.eos:
        parser.error("benchmarking requires --eos")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.phase in ("train", "all"):
        prepare_images(args.train_tar, args.work_dir, args.seed)
    metadata = json.loads((args.work_dir / "captures.json").read_text())
    if args.phase in ("train", "all"):
        train_folds(args, metadata, device)
    if args.phase in ("benchmark", "all"):
        benchmark_folds(args, metadata, device)


if __name__ == "__main__":
    main()
