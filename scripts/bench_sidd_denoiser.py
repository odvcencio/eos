#!/usr/bin/env python3
"""Fine-tune the tiny W4 denoiser on SIDD Small and score native Eos on SIDD validation."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
from torch.nn import functional as F

LAYER_NAMES = ("stem", "down1", "down2", "body", "up", "head")
BODY = LAYER_NAMES[1:-1]
VALIDATION_SHAPE = (1280, 256, 256, 3)


def encode_weight(weight):
    scale = weight.detach().abs().flatten(1).amax(1).clamp_min(1e-12) / 7
    codes = (weight.detach() / scale[:, None, None, None]).round().clamp(-7, 7)
    return codes, scale


def decode_weight(packed, scale):
    values = np.column_stack((packed & 15, packed >> 4)).reshape(16, 16, 3, 3)
    return (values.astype(np.float32) - 8) * scale[:, None, None, None]


class PackedConv(nn.Conv2d):
    def forward(self, x):
        codes, scale = encode_weight(self.weight)
        snapped = codes * scale[:, None, None, None]
        weight = snapped + (self.weight - self.weight.detach())
        return self._conv_forward(x, weight, self.bias)


class Restorer(nn.Module):
    def __init__(self, arrays, train_all=False):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.head = nn.Conv2d(16, 3, 3, padding=1)
        conv_type = PackedConv if train_all else nn.Conv2d
        self.down1 = conv_type(16, 16, 3, stride=2, padding=1)
        self.down2 = conv_type(16, 16, 3, stride=2, padding=1)
        self.body = conv_type(16, 16, 3, padding=1)
        self.up = conv_type(16, 16, 3, padding=1)
        with torch.no_grad():
            for name in LAYER_NAMES:
                layer = getattr(self, name)
                if name in BODY:
                    weight = decode_weight(arrays[f"{name}.q4"], arrays[f"{name}.scale"])
                    layer.requires_grad_(train_all)
                else:
                    weight = arrays[f"{name}.weight"]
                layer.weight.copy_(torch.from_numpy(weight))
                layer.bias.copy_(torch.from_numpy(arrays[f"{name}.bias"]))

    def forward(self, rgb):
        detail = F.silu(self.stem(rgb))
        half = F.silu(self.down1(detail))
        body = F.silu(self.body(F.silu(self.down2(half))))
        half = half + F.silu(self.up(F.interpolate(body, size=half.shape[-2:], mode="nearest")))
        features = detail + F.interpolate(half, size=detail.shape[-2:], mode="nearest")
        return rgb + self.head(features)


def read_arrays(path):
    with np.load(path, allow_pickle=False) as checkpoint:
        return dict(checkpoint)


def export_arrays(model, base, train_all):
    result = dict(base)
    for name in LAYER_NAMES:
        layer = getattr(model, name)
        if name in BODY and not train_all:
            continue
        result[f"{name}.bias"] = layer.bias.detach().cpu().numpy().astype("<f2")
        if name in BODY:
            codes, scales = encode_weight(layer.weight)
            values = (codes.reshape(-1) + 8).cpu().numpy().astype(np.uint8)
            result[f"{name}.q4"] = values[::2] | (values[1::2] << 4)
            result[f"{name}.scale"] = scales.cpu().numpy().astype("<f4")
        else:
            result[f"{name}.weight"] = layer.weight.detach().cpu().numpy().astype("<f2")
    return result


def weight_payload(arrays):
    parts = []
    for name in LAYER_NAMES:
        dtype = "q4" if name in BODY else "weight"
        parts.append(arrays[f"{name}.{dtype}"].tobytes())
        parts.append(arrays[f"{name}.bias"].tobytes())
        if name in BODY:
            parts.append(arrays[f"{name}.scale"].tobytes())
    payload = b"".join(parts)
    if len(payload) != 6758:
        raise ValueError(f"Unexpected denoiser payload size: {len(payload)}")
    return payload


def read_png(archive, member):
    with archive.extractfile(member) as stream, Image.open(io.BytesIO(stream.read())) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def train_pairs(path):
    pairs = {}
    with tarfile.open(path, "r") as archive:
        for entry in archive:
            name = Path(entry.name)
            if entry.isfile() and re.fullmatch(r"\d{4}_\d{3}_(IP|GP|G4|N6|S6)_.*", name.parent.name):
                match = re.fullmatch(r"(NOISY|GT)_SRGB_(\d+)\.PNG", name.name, flags=re.I)
                if match:
                    key = (name.parent.name, match[2])
                    pairs.setdefault(key, {})[match[1].upper()] = entry
        if len(pairs) != 160 or any(set(pair) != {"NOISY", "GT"} for pair in pairs.values()):
            raise ValueError("Expected the paired 160-image SIDD Small sRGB training archive")
        for key, pair in sorted(pairs.items()):
            yield key, read_png(archive, pair["NOISY"]), read_png(archive, pair["GT"])


def training_crops(path, seed, patch=64, per_photo=48):
    rng = np.random.default_rng(seed)
    noisy = np.empty((160 * per_photo, patch, patch, 3), dtype=np.uint8)
    clean = np.empty_like(noisy)
    camera_counts = {}
    for i, ((scene, _), x, y) in enumerate(train_pairs(path)):
        camera = scene.split("_")[2]
        camera_counts[camera] = camera_counts.get(camera, 0) + 1
        if x.shape != y.shape:
            raise ValueError(f"Mismatched SIDD training pair: {scene}")
        for j in range(per_photo):
            row = rng.integers(0, x.shape[0] - patch + 1)
            col = rng.integers(0, x.shape[1] - patch + 1)
            idx = i * per_photo + j
            a, b = x[row:row + patch, col:col + patch], y[row:row + patch, col:col + patch]
            # Apply the same random horizontal and vertical reflection to both.
            sy, sx = rng.choice((-1, 1), size=2)
            noisy[idx], clean[idx] = a[::sy, ::sx], b[::sy, ::sx]
    return (torch.from_numpy(noisy), torch.from_numpy(clean)), camera_counts


def train_model(base, data, train_all, seed, steps, batch, device):
    torch.manual_seed(seed)
    model = Restorer(base, train_all=train_all).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.00015)
    rng = np.random.default_rng(seed)
    for step in range(steps):
        batch_ids = rng.integers(0, len(data[0]), size=batch)
        noisy, clean = (pixels[batch_ids].to(device).permute(0, 3, 1, 2).float() / 255 for pixels in data)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(noisy), clean)
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 200 == 0 or step == 0 or step + 1 == steps:
            print(f"{'full' if train_all else 'input/output'} step {step+1}/{steps} batch MSE {loss.item():.6f}", flush=True)
    arrays = export_arrays(model, base, train_all)
    if not train_all:
        for name in BODY:
            for field in ("q4", "bias", "scale"):
                name_key = f"{name}.{field}"
                np.testing.assert_array_equal(arrays[name_key], base[name_key])
    return arrays, sum(p.numel() for p in params)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_report(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def run_training(args, base, device):
    if args.train_tar is None:
        raise ValueError("--train-tar is required for training")
    pairs, cameras = training_crops(args.train_tar, args.seed)
    result = {}
    for variant in ("sidd-io", "sidd-full"):
        arrays, count = train_model(base, pairs, variant == "sidd-full", args.seed, args.steps, args.batch, device)
        path = args.out_dir / f"{variant}.npz"
        np.savez(path, **arrays)
        result[variant] = {"trainable_parameters": count, "sha256": sha256(path)}
    write_report(args.out_dir / "training.json", dict(seed=args.seed, steps=args.steps, batch=args.batch,
                 training_pairs=sum(cameras.values()), training_crops=len(pairs[0]), camera_pair_counts=cameras,
                 training_tar_sha256=sha256(args.train_tar), starting_weights_sha256=sha256(args.starting_weights),
                 recipe="RGB MSE, paired reflections, Adam, cosine 0.0015 to 0.00015", models=result))


def validation_data(path, work):
    if path is None:
        raise ValueError("--validation-tar is required for the benchmark")
    paths = {"input": work / "validation-noisy.rgb", "groundtruth": work / "validation-clean.rgb"}
    data = {name: np.memmap(target, dtype=np.uint8, mode="w+", shape=VALIDATION_SHAPE)
            for name, target in paths.items()}
    seen = {name: set() for name in paths}
    with tarfile.open(path, "r|gz") as archive:
        for entry in archive:
            match = re.fullmatch(r"validation/(input|groundtruth)/(\d{4})-(\d{4})\.png", entry.name)
            if not match:
                continue
            name, group, block = match[1], int(match[2]), int(match[3])
            idx = group * 32 + block
            if not 0 <= group < 40 or not 0 <= block < 32 or idx in seen[name]:
                raise ValueError(f"Unexpected SIDD validation entry {entry.name}")
            pixels = read_png(archive, entry)
            if pixels.shape != (256, 256, 3):
                raise ValueError(f"Unexpected shape for {entry.name}: {pixels.shape}")
            data[name][idx] = pixels
            seen[name].add(idx)
    if any(len(ids) != VALIDATION_SHAPE[0] for ids in seen.values()):
        raise ValueError(f"SIDD validation frame count: {[(k, len(v)) for k, v in seen.items()]}")
    for pixels in data.values():
        pixels.flush()
    return paths["input"], data["input"], data["groundtruth"]


def gaussian_window(device):
    x = torch.arange(-5, 6, device=device, dtype=torch.float32)
    taps = (-0.5 * (x / 1.5).square()).exp()
    taps /= taps.sum()
    return (taps[:, None] * taps).expand(3, 1, 11, 11).contiguous()


def quality(predicted, clean, kernel):
    predicted = (predicted.clamp(0, 1) * 255).round() / 255
    squared = (predicted - clean).square()
    mse = squared.mean((1, 2, 3))
    pool = lambda image: F.conv2d(image, kernel, groups=3)
    ux, uy = pool(predicted), pool(clean)
    vx = (pool(predicted.square()) - ux.square()).clamp_min(0)
    vy = (pool(clean.square()) - uy.square()).clamp_min(0)
    xy = pool(predicted * clean) - ux * uy
    ssim = (2 * ux * uy + 0.01**2) * (2 * xy + 0.03**2)
    ssim /= (ux.square() + uy.square() + 0.01**2) * (vx + vy + 0.03**2)
    flat = vy < 0.015**2
    edge_error, edge_count = 0.0, 0
    for axis in (2, 3):
        dc = clean.diff(dim=axis)
        edges = dc.abs() > 0.08
        edge_error += float(((predicted.diff(dim=axis) - dc).abs() * edges).sum())
        edge_count += int(edges.sum())
    return (-10 * mse.clamp_min(1e-12).log10(), ssim.mean((1, 2, 3)),
            float((squared[:, :, 5:-5, 5:-5] * flat).sum()), int(flat.sum()), edge_error, edge_count)


def rgb_f32(array, device, byte_pixels=True):
    tensor = torch.from_numpy(np.array(array)).to(device).permute(0, 3, 1, 2).float()
    return tensor / 255 if byte_pixels else tensor


@torch.inference_mode()
def measure_quality(pred, clean, device, reference=None, noisy=None, blocks_per_capture=32):
    kernel = gaussian_window(device)
    psnr, ssim, group_psnr = [], [], []
    flat_sum, flat_count, edge_sum, edge_count = 0.0, 0, 0.0, 0
    parity_max, parity_sse, parity_count = 0.0, 0.0, 0
    for pos in range(0, len(pred), 8):
        block = slice(pos, pos + 8)
        output = rgb_f32(pred[block], device, pred.dtype == np.uint8)
        expected = rgb_f32(clean[block], device)
        p, s, flat, flat_n, edge, edge_n = quality(output, expected, kernel)
        psnr.extend(p.tolist())
        ssim.extend(s.tolist())
        flat_sum += flat
        flat_count += flat_n
        edge_sum += edge
        edge_count += edge_n
        if reference is not None:
            delta = output - reference(rgb_f32(noisy[block], device)).clamp(0, 1)
            parity_max = max(parity_max, delta.abs().max().item())
            parity_sse += delta.square().sum().item()
            parity_count += delta.numel()
    for i in range(0, len(psnr), blocks_per_capture):
        group_psnr.append(float(np.mean(psnr[i:i+blocks_per_capture])))
    result = dict(psnr_db=float(np.mean(psnr)), ssim=float(np.mean(ssim)),
                  psnr_by_capture_db=group_psnr,
                  flat_rmse=math.sqrt(flat_sum / flat_count), edge_gradient_mae=edge_sum / edge_count)
    if reference is not None:
        result.update(reference_max_abs=parity_max, reference_rmse=math.sqrt(parity_sse / parity_count))
        if result["reference_max_abs"] > 0.01 or result["reference_rmse"] > 0.0005:
            raise ValueError(f"Native CUDA differs from the FP32 reference: {result}")
    return result


def save_comparison(panels, path):
    # Fixed capture indices and a fixed crop keep comparisons independent of scores.
    width, tile = 164, 152
    indices = (0, 12*32, 25*32)
    canvas = Image.new("RGB", (width*len(panels), tile*len(indices)+30), "#151919")
    draw = ImageDraw.Draw(canvas)
    for col, (name, pixels) in enumerate(panels.items()):
        draw.text((col*width+6, 9), name, fill="white")
        for row, idx in enumerate(indices):
            crop = np.array(pixels[idx, 90:154, 90:154])
            if crop.dtype != np.uint8:
                crop = (crop.clip(0, 1)*255).round().astype(np.uint8)
            image = Image.fromarray(crop).resize((tile-8, tile-8), Image.Resampling.NEAREST)
            canvas.paste(image, (col*width+6, row*tile+25))
    canvas.save(path)


def run_benchmark(args, base, device):
    if args.eos is None:
        raise ValueError("--eos is required for the benchmark")
    source, noisy, clean = validation_data(args.validation_tar, args.work_dir)
    results = {"noisy": measure_quality(noisy, clean, device)}
    panels = {"Clean target": clean, "Noisy input": noisy}
    variants = {"kodak-io": base, "sidd-io": read_arrays(args.out_dir / "sidd-io.npz"),
                "sidd-full": read_arrays(args.out_dir / "sidd-full.npz")}
    with tempfile.TemporaryDirectory(prefix="native-predictions-", dir=args.work_dir) as directory:
        score_variants(args, variants, source, noisy, clean, device, panels, results, Path(directory))
    write_report(args.out_dir / "benchmark.json", dict(
        hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU reference",
        validation="SIDD sRGB validation, 40 captures x 32 blocks x 256 x 256",
        validation_tar_sha256=sha256(args.validation_tar), eos_binary_sha256=sha256(args.eos),
        quality="Mean block PSNR and 11x11 Gaussian SSIM on rounded sRGB8 predictions",
        latency="Native batch-one host RGB8 to host RGB float32, excluding file IO and startup",
        memory="Peak explicitly allocated CUDA bytes, excluding driver/context and compiler caches",
        results=results))


def score_variants(args, variants, source, noisy, clean, device, panels, results, directory):
    for name, arrays in variants.items():
        payload = args.work_dir / f"{name}.bin"
        artifact = args.out_dir / f"{name}.mll"
        prediction = directory / f"{name}.f32"
        payload.write_bytes(weight_payload(arrays))
        subprocess.run([str(args.eos), "pack-denoiser", str(payload), str(artifact)], check=True)
        bench = subprocess.run([str(args.eos), "bench-denoiser", "--predictions", str(prediction),
                                str(artifact), str(source)], stdout=subprocess.PIPE, text=True, check=True)
        if prediction.stat().st_size != 4 * math.prod(VALIDATION_SHAPE):
            raise ValueError(f"Incomplete native prediction file for {name}")
        pixels = np.memmap(prediction, dtype="<f4", mode="r", shape=VALIDATION_SHAPE)
        reference = Restorer(arrays).to(device).eval()
        quality_result = measure_quality(pixels, clean, device, reference, noisy)
        results[name] = {**quality_result, **json.loads(bench.stdout), "model_sha256": sha256(artifact)}
        print(name, {k: v for k, v in results[name].items() if k not in {"psnr_by_capture_db", "model_sha256"}}, flush=True)
        panels[name] = pixels
    save_comparison(panels, args.out_dir / "comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starting-weights", type=Path, required=True)
    parser.add_argument("--train-tar", type=Path)
    parser.add_argument("--validation-tar", type=Path)
    parser.add_argument("--eos", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--phase", choices=("train", "benchmark", "all"), default="all")
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=12)
    args = parser.parse_args()
    if args.steps < 1 or args.batch < 1:
        parser.error("steps and batch must be positive")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = read_arrays(args.starting_weights)
    if args.phase in ("train", "all"):
        run_training(args, base, device)
    if args.phase in ("benchmark", "all"):
        run_benchmark(args, base, device)


if __name__ == "__main__":
    main()
