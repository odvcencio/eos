#!/usr/bin/env python3
"""Train 5 compact Scene3D ML shader networks on CUDA and seal as canonical MLL v1 Q8 files.

Models produced:
  1. scene3d-neural-denoise-q8.mll    (16 -> 32 -> 16 -> 4)  Temporal path-tracer denoiser & blend
  2. scene3d-splat-relight-q8.mll     (12 -> 24 -> 24 -> 4)  3DGS intrinsic albedo + roughness predictor
  3. scene3d-brdf-velvet-q8.mll       (6  -> 32 -> 32 -> 3)  Charlie sheen / anisotropic velvet BRDF
  4. scene3d-brdf-iridescent-q8.mll   (6  -> 32 -> 32 -> 3)  Thin-film iridescent clearcoat BRDF
  5. scene3d-sky-ibl-q8.mll           (16 -> 32 -> 32 -> 4)  Rayleigh+Mie Sky-to-IBL cubemap predictor
  6. scene3d-tatami-pbr-q8.mll        (12 -> 48 -> 32 -> 8)  Distilled Tatami PBR map estimator (L1 + gradient loss)
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

MLL_MAGIC = b"MLL\x00"
MLL_HEADER_SIZE = 24
MLL_DIR_ENTRY_SIZE = 64
MLL_DTYPE_Q8 = 13


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


class CompactMLP(nn.Module):
    def __init__(self, in_dim: int, h1: int, h2: int, out_dim: int) -> None:
        super().__init__()
        self.dims = [in_dim, h1, h2, out_dim]
        self.l1 = nn.Linear(in_dim, h1)
        self.l2 = nn.Linear(h1, h2)
        self.l3 = nn.Linear(h2, out_dim)
        for m in (self.l1, self.l2, self.l3):
            nn.init.xavier_uniform_(m.weight, gain=0.75)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = gelu_tanh(self.l1(x))
        h = gelu_tanh(self.l2(h))
        return self.l3(h)


def write_mll_q8(out_path: Path, model: CompactMLP, kind: str, metrics: dict[str, Any]) -> int:
    """Serialize CompactMLP into a canonical MLL v1 container with Q8 weights + XSHD + XWGT."""
    named: list[tuple[str, np.ndarray]] = [
        ("w1", model.l1.weight.detach().float().cpu().numpy()),
        ("b1", model.l1.bias.detach().float().cpu().numpy()),
        ("w2", model.l2.weight.detach().float().cpu().numpy()),
        ("b2", model.l2.bias.detach().float().cpu().numpy()),
        ("w3", model.l3.weight.detach().float().cpu().numpy()),
        ("b3", model.l3.bias.detach().float().cpu().numpy()),
    ]

    tensor_scales: dict[str, float] = {}
    tensor_row_scales: dict[str, list[float]] = {}
    q_bodies: list[tuple[str, list[int], bytes]] = []
    strings: list[str] = []

    for name, arr in named:
        assert np.all(np.isfinite(arr)), f"non-finite tensor {name}"
        strings.append(name)
        shape = list(arr.shape)
        if arr.ndim == 2:
            row_max = np.max(np.abs(arr), axis=1)
            scales = np.where(row_max > 0.0, row_max / 127.0, 0.0).astype(np.float64)
            inv = np.where(scales > 0.0, 1.0 / scales, 0.0)[:, None]
            q = np.clip(np.rint(arr * inv), -127, 127).astype(np.int8)
            tensor_row_scales[name] = [float(s) for s in scales]
            q_bodies.append((name, shape, q.tobytes()))
        else:
            tmax = float(np.max(np.abs(arr)))
            scale = tmax / 127.0 if tmax > 0.0 else 0.0
            if scale > 0.0:
                q = np.clip(np.rint(arr / scale), -127, 127).astype(np.int8)
            else:
                q = np.zeros_like(arr, dtype=np.int8)
            tensor_scales[name] = float(scale)
            q_bodies.append((name, shape, q.tobytes()))

    # Build STRG section
    strg_parts = [struct.pack("<I", len(strings))]
    for s in strings:
        sb = s.encode("utf-8")
        strg_parts.append(struct.pack("<I", len(sb)))
        strg_parts.append(sb)
    strg_bytes = b"".join(strg_parts)

    # Compute TNSR header size and pack bodies
    tnsr_hdr_len = 4
    for _, shape, _ in q_bodies:
        tnsr_hdr_len += 4 + 1 + 4 + len(shape) * 8 + 8 + 8 + 4

    cursor = tnsr_hdr_len
    tnsr_hdr_parts = [struct.pack("<I", len(q_bodies))]
    tnsr_body_parts: list[bytes] = []
    for idx, (_name, shape, body) in enumerate(q_bodies):
        tnsr_hdr_parts.append(struct.pack("<IBI", idx, MLL_DTYPE_Q8, len(shape)))
        for dim in shape:
            tnsr_hdr_parts.append(struct.pack("<Q", dim))
        tnsr_hdr_parts.append(struct.pack("<QQI", cursor, len(body), 0))
        tnsr_body_parts.append(body)
        cursor += len(body)
    tnsr_bytes = b"".join(tnsr_hdr_parts) + b"".join(tnsr_body_parts)

    xwgt_bytes = json.dumps(
        {"tensor_scales": tensor_scales, "tensor_row_scales": tensor_row_scales},
        separators=(",", ":"),
    ).encode("utf-8")
    xshd_bytes = json.dumps(
        {
            "arch": "scene3d_mlp_v1",
            "kind": kind,
            "dims": model.dims,
            "activation": "gelu_tanh",
            "metrics": metrics,
        },
        separators=(",", ":"),
    ).encode("utf-8")

    sections: list[tuple[bytes, bytes]] = [
        (b"STRG", strg_bytes),
        (b"TNSR", tnsr_bytes),
        (b"XWGT", xwgt_bytes),
        (b"XSHD", xshd_bytes),
    ]
    dir_start = MLL_HEADER_SIZE
    data_offset = dir_start + len(sections) * MLL_DIR_ENTRY_SIZE

    dir_entries: list[bytes] = []
    sec_payloads: list[bytes] = []
    off = data_offset
    for tag, payload in sections:
        # Match deformable-wgpu.ts parseMLLContainer offsets:
        # +0 tag(4), +4 offset(u64), +12 size(u64), +20..51 reserved(32), +52 flags(u16), +54..63 pad(10)
        entry = tag + struct.pack("<QQ", off, len(payload)) + (b"\x00" * 32) + struct.pack("<H", 0) + (b"\x00" * 10)
        assert len(entry) == MLL_DIR_ENTRY_SIZE
        dir_entries.append(entry)
        sec_payloads.append(payload)
        off += len(payload)

    # Header: magic(4) + ver16(u16 = (1<<8)|0 = 0x0100) + reserved(10) + sectionCount(u32) + minReaderMinor(u8=0) + pad(3)
    header = MLL_MAGIC + struct.pack("<H", 0x0100) + (b"\x00" * 10) + struct.pack("<IBBBB", len(sections), 0, 0, 0, 0)
    assert len(header) == MLL_HEADER_SIZE

    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = header + b"".join(dir_entries) + b"".join(sec_payloads)
    out_path.write_bytes(blob)
    return len(blob)


def train_model(model: CompactMLP, batch_fn, steps: int, lr: float, device: torch.device) -> float:
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)
    last_loss = 0.0
    for step in range(steps):
        x, y = batch_fn(2048, device)
        pred = model(x)
        loss = F.smooth_l1_loss(pred, y, beta=0.05)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())
    model.eval()
    return last_loss


def batch_neural_denoise(b: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    clean = torch.rand(b, 3, device=device) ** 1.4 * 2.0
    albedo = 0.15 + 0.85 * torch.rand(b, 3, device=device)
    rough = torch.rand(b, 1, device=device)
    normal = F.normalize(torch.randn(b, 3, device=device), dim=-1)
    depth = torch.rand(b, 1, device=device)
    disocc = (torch.rand(b, 1, device=device) < 0.22).float()
    motion = torch.rand(b, 1, device=device) * 0.15
    var_l = (0.02 + 0.45 * torch.rand(b, 1, device=device)) * (0.4 + 0.6 * rough)

    mc_noise = torch.randn(b, 3, device=device) * torch.sqrt(var_l) * 0.55
    firefly = ((torch.rand(b, 1, device=device) < 0.08).float()) * torch.rand(b, 3, device=device) * 3.5
    noisy = (clean + mc_noise + firefly).clamp(min=0.0)
    hist_drift = torch.randn(b, 3, device=device) * (0.02 + 0.25 * disocc)
    history = (clean + hist_drift).clamp(min=0.0)

    noisy_l = noisy.mean(dim=-1, keepdim=True)
    hist_l = history.mean(dim=-1, keepdim=True)
    luma_diff = (noisy_l - hist_l).abs() / (noisy_l + 0.1)
    alb_l = albedo.mean(dim=-1, keepdim=True)

    x = torch.cat(
        [noisy, history, normal, depth, var_l, rough, luma_diff, disocc, alb_l, motion],
        dim=-1,
    )
    assert x.shape[1] == 16

    # Target: residual correction over (noisy*w + history*(1-w)) and optimal blend logit
    blend_tgt = (0.85 * (1.0 - disocc) * torch.exp(-2.2 * luma_diff) * (1.0 - 0.5 * motion)).clamp(0.05, 0.92)
    base = history * blend_tgt + noisy.clamp(max=clean * 1.4 + 0.25) * (1.0 - blend_tgt)
    residual_tgt = (clean - base).clamp(-1.5, 1.5)
    logit_tgt = torch.logit(blend_tgt)
    y = torch.cat([residual_tgt, logit_tgt], dim=-1)
    return x, y


def batch_splat_relight(b: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    albedo = 0.08 + 0.87 * torch.rand(b, 3, device=device)
    rough = 0.08 + 0.87 * torch.rand(b, 1, device=device)
    n = F.normalize(torch.randn(b, 3, device=device), dim=-1)
    v = F.normalize(torch.randn(b, 3, device=device), dim=-1)
    # Keep N facing viewer
    flip = (n * v).sum(dim=-1, keepdim=True) < 0
    n = torch.where(flip, -n, n)
    l = F.normalize(torch.randn(b, 3, device=device) + torch.tensor([0.0, 0.6, 0.0], device=device), dim=-1)

    ndotl = (n * l).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
    h = F.normalize(l + v, dim=-1)
    ndoth = (n * h).sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
    spec_pow = 4.0 + 48.0 * (1.0 - rough) ** 2
    spec = (0.04 + 0.25 * (1.0 - rough)) * (ndoth ** spec_pow) * ndotl
    hemi_amb = 0.28 + 0.14 * n[:, 1:2]
    # Simulate baked studio capture RGB
    baked_rgb = (albedo * (hemi_amb + 0.78 * ndotl) + spec).clamp(0.0, 2.0)

    x = torch.cat([baked_rgb, n, v, l], dim=-1)
    assert x.shape[1] == 12
    y = torch.cat([albedo, torch.logit(rough.clamp(0.05, 0.95))], dim=-1)
    return x, y


def _brdf_angles(b: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    ndoth = torch.rand(b, 1, device=device)
    ndotv = 0.02 + 0.98 * torch.rand(b, 1, device=device)
    ndotl = 0.02 + 0.98 * torch.rand(b, 1, device=device)
    hdotl = (0.2 + 0.8 * torch.rand(b, 1, device=device)).clamp(0.02, 1.0)
    rough = 0.06 + 0.92 * torch.rand(b, 1, device=device)
    tint = torch.rand(b, 1, device=device)
    x = torch.cat([ndoth, ndotv, ndotl, hdotl, rough, tint], dim=-1)
    return x, ndoth, ndotv, ndotl, hdotl, rough, tint


def batch_brdf_velvet(b: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x, ndoth, ndotv, ndotl, _hdotl, rough, tint = _brdf_angles(b, device)
    # Estevez & Kulla Charlie sheen + silk grazing retro-reflection
    sin_theta = torch.sqrt((1.0 - ndoth * ndoth).clamp(min=1e-5))
    inv_r = 1.0 / rough.clamp(min=0.12)
    charlie = ((2.0 + inv_r) * (sin_theta ** inv_r)) / (2.0 * math.pi)
    grazing = ((1.0 - ndotv) ** 2.2) * ((1.0 - ndotl) ** 0.7)
    sheen_tint = torch.cat([0.85 + 0.15 * tint, 0.45 + 0.35 * tint, 0.65 + 0.25 * (1.0 - tint)], dim=-1)
    diffuse_base = 0.22 * (1.0 - 0.35 * grazing) * torch.tensor([[0.55, 0.18, 0.32]], device=device)
    brdf = (diffuse_base + 0.28 * charlie * sheen_tint + 0.35 * grazing * sheen_tint).clamp(0.0, 2.5)
    return x, brdf


def batch_brdf_iridescent(b: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    x, ndoth, ndotv, _ndotl, hdotl, rough, tint = _brdf_angles(b, device)
    # Thin-film phase shift (Belcour-inspired Airy interference over GGX clearcoat)
    a2 = (rough * rough).clamp(min=0.02)
    denom = (ndoth * ndoth * (a2 * a2 - 1.0) + 1.0).clamp(min=1e-4)
    d_ggx = (a2 * a2) / (math.pi * denom * denom)
    opd = 380.0 + 480.0 * tint + 240.0 * (1.0 - hdotl)
    phase = 2.0 * math.pi * opd / torch.tensor([[650.0, 510.0, 460.0]], device=device)
    film = 0.5 + 0.5 * torch.cos(phase)
    fresnel = 0.04 + 0.96 * ((1.0 - ndotv) ** 4.0)
    spec = (d_ggx.clamp(max=2.0) * (0.35 + 0.65 * fresnel) * (0.25 + 0.75 * film)).clamp(0.0, 2.5)
    return x, spec


def batch_sky_ibl(b: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    # Mix uniform sphere directions (60%) + horizon/sun-cone importance samples (40%)
    n_imp = b // 2
    n_uni = b - n_imp
    d_uni = F.normalize(torch.randn(n_uni, 3, device=device), dim=-1)

    sun_phi = torch.rand(b, 1, device=device) * (2.0 * math.pi)
    # Cover twilight (-0.08..0.05), golden hour (0.05..0.32), and daylight (0.32..1.42) evenly
    mode_u = torch.rand(b, 1, device=device)
    sun_elev = torch.where(
        mode_u < 0.34,
        -0.08 + 0.16 * torch.rand(b, 1, device=device),
        torch.where(
            mode_u < 0.68,
            0.08 + 0.28 * torch.rand(b, 1, device=device),
            0.36 + 1.06 * torch.rand(b, 1, device=device),
        ),
    )
    sun_cos_e = torch.cos(sun_elev)
    sun_sin_e = torch.sin(sun_elev)
    sun_dir = torch.cat([sun_cos_e * torch.cos(sun_phi), sun_sin_e, sun_cos_e * torch.sin(sun_phi)], dim=-1)

    # Importance rays near horizon & solar aureole so sunset glow and sun disc stay sharp
    d_hor = F.normalize(
        torch.stack([
            torch.randn(n_imp, device=device),
            torch.randn(n_imp, device=device) * 0.25 + 0.12,
            torch.randn(n_imp, device=device),
        ], dim=-1),
        dim=-1,
    )
    mix_sun = (torch.rand(n_imp, 1, device=device) < 0.45).float()
    d_sun = F.normalize(sun_dir[n_uni:] + torch.randn(n_imp, 3, device=device) * 0.22, dim=-1)
    d_imp = torch.where(mix_sun > 0.5, d_sun, d_hor)
    d = torch.cat([d_uni, d_imp], dim=0)

    turb = torch.rand(b, 1, device=device)  # 0 clear .. 1 hazy
    rough = torch.rand(b, 1, device=device)
    ground_alb = 0.1 + 0.45 * torch.rand(b, 3, device=device)
    clouds = torch.rand(b, 1, device=device) * 0.6

    cos_theta = d[:, 1:2]
    ray_y = cos_theta.clamp(-1.0, 1.0)
    up_mask = (cos_theta > 0.0).float()
    zenith = cos_theta.clamp(0.02, 1.0)
    horizon_f = torch.exp(-4.0 * zenith.abs())
    sun_dot = (d * sun_dir).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)

    # Physical Rayleigh sky + dramatic golden sunset + deep blue hour twilight
    sunset = torch.clamp(1.0 - torch.abs(sun_sin_e - 0.14) * 3.8, 0.0, 1.0)
    twilight = torch.clamp(1.0 - (sun_sin_e + 0.08) * 5.0, 0.0, 1.0)
    day_factor = torch.clamp(sun_sin_e * 2.2, 0.08, 1.0)
    rayleigh_rgb = torch.cat([
        (0.10 + 0.30 * horizon_f) * day_factor + 0.85 * sunset * horizon_f + 0.12 * twilight * horizon_f,
        (0.28 + 0.32 * horizon_f) * day_factor + 0.34 * sunset * horizon_f + 0.06 * twilight * horizon_f,
        (0.82 + 0.16 * (1.0 - horizon_f)) * day_factor + 0.16 * twilight * (1.0 - 0.4 * horizon_f) - 0.18 * sunset * horizon_f,
    ], dim=-1).clamp(0.02, 1.6)

    # Henyey-Greenstein Mie sun aureole + roughness softening across mip levels
    g = 0.78 - 0.40 * rough
    hg = (1.0 - g * g) / (4.0 * math.pi * ((1.0 + g * g - 2.0 * g * sun_dot).clamp(min=0.04) ** 1.5))
    sun_col = torch.cat([
        1.15 + 0.75 * sunset - 0.7 * twilight,
        0.95 - 0.35 * sunset - 0.7 * twilight,
        0.85 - 0.68 * sunset - 0.5 * twilight,
    ], dim=-1).clamp(min=0.0)
    sky_radiance = rayleigh_rgb + sun_col * (hg * (0.45 + 0.55 * turb) * (1.0 - 0.6 * rough) * (1.0 - 0.85 * twilight))
    sky_radiance = sky_radiance * (1.0 - 0.22 * clouds) + clouds * 0.28 * day_factor

    # Ground hemisphere bounce
    ground_radiance = ground_alb * (0.14 + 0.48 * sun_sin_e.clamp(min=0.0)) + torch.tensor([[0.22, 0.10, 0.03]], device=device) * sunset * 0.3
    hdr = up_mask * sky_radiance + (1.0 - up_mask) * ground_radiance
    hdr = hdr.clamp(0.0, 4.5)
    lum = (0.2126 * hdr[:, 0:1] + 0.7152 * hdr[:, 1:2] + 0.0722 * hdr[:, 2:3]).clamp(0.0, 4.5)

    x = torch.cat([d, sun_dir, sun_sin_e, turb, rough, ground_alb, clouds, ray_y, sun_dot, horizon_f], dim=-1)
    assert x.shape[1] == 16
    y = torch.cat([torch.log1p(hdr), torch.log1p(lum)], dim=-1)
    return x, y


def _extract_tatami_features(rgb_chw: torch.Tensor) -> torch.Tensor:
    """Extract 12-channel spatial micro-surface features (B, 12, H, W) from RGB [0, 1]."""
    luma = 0.2126 * rgb_chw[:, 0:1] + 0.7152 * rgb_chw[:, 1:2] + 0.0722 * rgb_chw[:, 2:3]
    dx = F.pad(luma[:, :, :, 1:] - luma[:, :, :, :-1], (0, 1, 0, 0))
    dy = F.pad(luma[:, :, 1:, :] - luma[:, :, :-1, :], (0, 0, 0, 1))
    blur3 = F.avg_pool2d(F.pad(rgb_chw, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    highpass = rgb_chw - blur3
    grad_mag = torch.sqrt(dx * dx + dy * dy + 1e-8)
    cmax = rgb_chw.max(dim=1, keepdim=True).values
    cmin = rgb_chw.min(dim=1, keepdim=True).values
    chroma = cmax - cmin
    blur5_luma = F.avg_pool2d(F.pad(luma, (2, 2, 2, 2), mode="replicate"), 5, stride=1)
    laplacian = luma - blur5_luma
    return torch.cat([rgb_chw, luma, dx * 4.0, dy * 4.0, highpass * 3.0, grad_mag * 4.0, chroma, laplacian * 4.0], dim=1)


def _normalize_log_height(h_1hw: torch.Tensor) -> torch.Tensor:
    """Tatami-style log-space per-sample height normalization in [0, 1]."""
    log_h = torch.log1p(h_1hw.clamp(min=0.0) * (math.e - 1.0))
    lo = log_h.amin(dim=(-2, -1), keepdim=True)
    hi = log_h.amax(dim=(-2, -1), keepdim=True)
    return (log_h - lo) / (hi - lo + 1e-5)


def load_tatami_teacher_dataset(tatami_dir: Path | None, device: torch.device) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Load real Comfy-Tatami PBR tuples into GPU feature/target tensors (N, 12, H, W), (N, 8, H, W)."""
    if tatami_dir is None or not tatami_dir.exists():
        return None
    feats_list: list[torch.Tensor] = []
    tgts_list: list[torch.Tensor] = []
    for manifest in sorted(tatami_dir.rglob("manifest.json")):
        folder = manifest.parent
        stem = folder.name
        req = {
            "in": folder / f"{stem}_input.png",
            "albedo": folder / f"{stem}_albedo.png",
            "normal": folder / f"{stem}_normal.png",
            "rough": folder / f"{stem}_rough.png",
            "ao": folder / f"{stem}_ao.png",
            "height": folder / f"{stem}_height.png",
        }
        if not all(p.is_file() for p in req.values()):
            continue

        def load_chw(p: Path, mode: str) -> torch.Tensor:
            im = Image.open(p).convert(mode).resize((256, 256), Image.Resampling.BILINEAR)
            arr = np.asarray(im, dtype=np.float32) / 255.0
            if arr.ndim == 2:
                arr = arr[:, :, None]
            return torch.from_numpy(arr).permute(2, 0, 1)

        rgb = load_chw(req["in"], "RGB")
        albedo = load_chw(req["albedo"], "RGB")
        nrm = load_chw(req["normal"], "RGB")[:2] * 2.0 - 1.0
        rough = load_chw(req["rough"], "L")
        ao = load_chw(req["ao"], "L")
        height = _normalize_log_height(load_chw(req["height"], "L"))

        x_map = _extract_tatami_features(rgb.unsqueeze(0)).squeeze(0)
        y_map = torch.cat([albedo, nrm, rough, ao, height], dim=0)
        feats_list.append(x_map)
        tgts_list.append(y_map)

    if not feats_list:
        return None
    return torch.stack(feats_list, dim=0).to(device), torch.stack(tgts_list, dim=0).to(device)


def tatami_image_gradient_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Comfy-Tatami recipe: L1 + per-map spatial gradient loss."""
    # Per-channel gradient weights matching Tatami: albedo(1.74), normal(0.75), rough(1.74), ao(1.74), height(5.0)
    w = torch.tensor([1.74, 1.74, 1.74, 0.75, 0.75, 1.74, 1.74, 5.0], device=pred.device).view(1, 8, 1, 1)
    l1 = F.l1_loss(pred, target)
    dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
    dx_t = target[:, :, :, 1:] - target[:, :, :, :-1]
    dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
    dy_t = target[:, :, 1:, :] - target[:, :, :-1, :]
    grad = ((dx_p - dx_t).abs() * w).mean() + ((dy_p - dy_t).abs() * w).mean()
    return l1 + 0.5 * grad


def train_tatami_pbr_distiller(
    model: CompactMLP,
    teacher: tuple[torch.Tensor, torch.Tensor] | None,
    steps: int,
    lr: float,
    device: torch.device,
) -> tuple[float, float, int]:
    """Distill Comfy-Tatami teacher maps into CompactMLP via 64x64 patches with L1 + gradient loss."""
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.02)
    sample_count = int(teacher[0].shape[0]) if teacher is not None else 0
    last_loss = 0.0

    def sample_patches(b_patches: int = 8, patch: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
        if teacher is not None:
            tx, ty = teacher
            n = tx.shape[0]
            h, w = tx.shape[2], tx.shape[3]
            idx = torch.randint(0, n, (b_patches,), device=device)
            xs, ys = [], []
            for k in range(b_patches):
                top = int(torch.randint(0, h - patch + 1, (1,)).item())
                left = int(torch.randint(0, w - patch + 1, (1,)).item())
                xs.append(tx[idx[k], :, top : top + patch, left : left + patch])
                ys.append(ty[idx[k], :, top : top + patch, left : left + patch])
            return torch.stack(xs, dim=0), torch.stack(ys, dim=0)

        # Fallback physically grounded surface generator if no teacher PNGs were provided.
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, patch, device=device),
            torch.linspace(-1.0, 1.0, patch, device=device),
            indexing="ij",
        )
        freq = (2.0 + 8.0 * torch.rand(b_patches, 1, 1, device=device))
        phase = torch.rand(b_patches, 1, 1, device=device) * math.pi * 2.0
        h_true = 0.5 + 0.35 * torch.sin(xx * freq + phase) * torch.cos(yy * freq * 0.8)
        h_log = _normalize_log_height(h_true.unsqueeze(1))
        dx = F.pad(h_log[:, :, :, 1:] - h_log[:, :, :, :-1], (0, 1, 0, 0)) * 3.0
        dy = F.pad(h_log[:, :, 1:, :] - h_log[:, :, :-1, :], (0, 0, 0, 1)) * 3.0
        n_xy = torch.cat([(-dx).clamp(-0.85, 0.85), (-dy).clamp(-0.85, 0.85)], dim=1)
        albedo = (0.15 + 0.7 * torch.rand(b_patches, 3, 1, 1, device=device)).expand(-1, -1, patch, patch) * (0.85 + 0.15 * h_log)
        rough = (0.25 + 0.55 * (1.0 - h_log)).clamp(0.05, 0.95)
        ao = (0.55 + 0.45 * h_log).clamp(0.15, 1.0)
        shaded_rgb = (albedo * (0.75 + 0.25 * ao - 0.15 * dx)).clamp(0.0, 1.0)
        return _extract_tatami_features(shaded_rgb), torch.cat([albedo, n_xy, rough, ao, h_log], dim=1)

    for _ in range(steps):
        xp, yp = sample_patches(b_patches=8, patch=64)
        b, _, hh, ww = xp.shape
        pred_flat = model(xp.permute(0, 2, 3, 1).reshape(-1, 12))
        pred_map = pred_flat.reshape(b, hh, ww, 8).permute(0, 3, 1, 2)
        loss = tatami_image_gradient_loss(pred_map, yp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(loss.item())

    model.eval()
    with torch.no_grad():
        xp, yp = sample_patches(b_patches=8, patch=64)
        b, _, hh, ww = xp.shape
        pred_map = model(xp.permute(0, 2, 3, 1).reshape(-1, 12)).reshape(b, hh, ww, 8).permute(0, 3, 1, 2)
        val_mse = float(F.mse_loss(pred_map, yp).item())
    return last_loss, val_mse, sample_count


def main() -> int:
    p = argparse.ArgumentParser(description="Train Scene3D ML Shader Suite models & export MLL v1 Q8")
    p.add_argument("--out-dir", default="runs/scene3d-ml-shaders")
    p.add_argument("--tatami-dir", default="", help="Directory of real Comfy-Tatami PBR outputs for teacher distillation")
    p.add_argument("--steps-scale", type=float, default=1.0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Training Scene3D ML Shader Suite on {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    specs = [
        ("scene3d-neural-denoise-q8.mll", "neural_denoise", (16, 32, 16, 4), batch_neural_denoise, 1400, 3e-3),
        ("scene3d-splat-relight-q8.mll", "splat_relight", (12, 24, 24, 4), batch_splat_relight, 1400, 3e-3),
        ("scene3d-brdf-velvet-q8.mll", "brdf_velvet", (6, 32, 32, 3), batch_brdf_velvet, 1200, 3e-3),
        ("scene3d-brdf-iridescent-q8.mll", "brdf_iridescent", (6, 32, 32, 3), batch_brdf_iridescent, 1400, 3e-3),
        ("scene3d-sky-ibl-q8.mll", "sky_ibl", (16, 32, 32, 4), batch_sky_ibl, 3600, 3e-3),
    ]

    manifest: list[dict[str, Any]] = []
    for fname, kind, dims, fn, base_steps, lr in specs:
        t0 = time.time()
        steps = max(200, int(base_steps * args.steps_scale))
        model = CompactMLP(*dims)
        loss = train_model(model, fn, steps, lr, device)
        with torch.no_grad():
            vx, vy = fn(4096, device)
            val_loss = float(F.mse_loss(model(vx), vy).item())
        params = sum(p.numel() for p in model.parameters())
        metrics = {"steps": steps, "train_smooth_l1": round(loss, 6), "val_mse": round(val_loss, 6), "params": params}
        nbytes = write_mll_q8(out_dir / fname, model, kind, metrics)
        dt = time.time() - t0
        row = {"file": fname, "kind": kind, "dims": list(dims), "bytes": nbytes, "dt_sec": round(dt, 2), **metrics}
        manifest.append(row)
        print(f"  {fname:34s} dims={dims} params={params:4d} bytes={nbytes:6d} val_mse={val_loss:.6f} ({dt:.2f}s)", flush=True)

    # 6. Distilled Tatami real-time PBR shader (trained with Tatami L1 + multi-channel gradient loss).
    t0 = time.time()
    tatami_dir = Path(args.tatami_dir) if args.tatami_dir else None
    teacher = load_tatami_teacher_dataset(tatami_dir, device)
    tatami_dims = (12, 48, 32, 8)
    tatami_steps = max(200, int(1200 * args.steps_scale))
    tatami_model = CompactMLP(*tatami_dims)
    t_loss, t_mse, teacher_count = train_tatami_pbr_distiller(tatami_model, teacher, tatami_steps, 2e-3, device)
    t_params = sum(p.numel() for p in tatami_model.parameters())
    t_metrics = {
        "steps": tatami_steps,
        "teacher_samples": teacher_count,
        "train_l1_grad": round(t_loss, 6),
        "val_mse": round(t_mse, 6),
        "params": t_params,
    }
    t_bytes = write_mll_q8(out_dir / "scene3d-tatami-pbr-q8.mll", tatami_model, "tatami_pbr", t_metrics)
    t_dt = time.time() - t0
    manifest.append(
        {
            "file": "scene3d-tatami-pbr-q8.mll",
            "kind": "tatami_pbr",
            "dims": list(tatami_dims),
            "bytes": t_bytes,
            "dt_sec": round(t_dt, 2),
            **t_metrics,
        }
    )
    print(
        f"  {'scene3d-tatami-pbr-q8.mll':34s} dims={tatami_dims} params={t_params:4d} bytes={t_bytes:6d} "
        f"teacher={teacher_count} val_mse={t_mse:.6f} ({t_dt:.2f}s)",
        flush=True,
    )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("SCENE3D_ML_SHADERS_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
