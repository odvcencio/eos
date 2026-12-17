"""EOS Microcosm v4 All-Out Multi-Object & Real-Scene Training on Colab GPU (H100/A100/L4/T4).

100% compatible with Go EOSMW1 / .mll/v1 / SpatialDiTCUDA / SpatialDiTCUDACache.

Fixes & upgrades over v3:
  1. Global scalar latent scaling (zero per-channel high-freq noise blow-up).
  2. Clean-context FlagModulation=0 (timestep invariance) + exact Go CFG dropout mask.
  3. Joint Flow Velocity + Direct Decoded RGB + Cross-Patch Spatial Gradient loss.
  4. Canonical Y-up normalized poses + radius 3.5 across all 8 Blender NeRF-Synthetic
     objects (640+ views) plus real-world Mip-NeRF 360 scenes (COLMAP).
  5. Adaptive capacity up to EOS tiny (12L/768H, ~95M params @ 128x128) on H100/A100.

Exports:
  /content/microcosm_v4_raw.bin
  /content/train_v4_metrics.json
  /content/eval_v4_grid.png
"""
from concurrent.futures import ThreadPoolExecutor
import copy
import io
import json
import math
import os
from pathlib import Path
import struct
import time
import traceback
import urllib.request

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as ckpt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

FLAG_MOD = 1
FLAG_ROPE = 2
FLAG_RICE = 4
FLAG_NULL = 8

IN_CH = 4
TARGET_RADIUS = 3.5
BG_SLATE = np.array([0.04, 0.05, 0.08], dtype=np.float32)

HF_REVISION = os.environ.get("HF_REVISION", "main")
HF_BASE = f"https://huggingface.co/datasets/rishitdagli/nerf-gs-datasets/resolve/{HF_REVISION}"
OUT_DIR = os.environ.get("EOS_OUT_DIR", "/content")
RAW_NAME = os.environ.get("EOS_RAW_NAME", "microcosm_v7_patch4_raw.bin")
METRICS_NAME = os.environ.get("EOS_METRICS_NAME", "train_v7_patch4_metrics.json")
GRID_NAME = os.environ.get("EOS_GRID_NAME", "eval_v7_patch4_grid.png")
DONE_NAME = os.environ.get("EOS_DONE_NAME", "DONE_V7")
ERROR_NAME = os.environ.get("EOS_ERROR_NAME", "ERROR_V7")
BLENDER_SCENES = ["lego", "chair", "hotdog", "drums", "ficus", "materials", "mic", "ship"]
REAL_SCENES = ["bonsai", "kitchen"]

TRAIN_VIEWS_BLENDER = 80
VAL_VIEWS_BLENDER = 4
TRAIN_VIEWS_REAL = 48
VAL_VIEWS_REAL = 4

# Canonical Z-up -> Y-up rotation: (x, y, z) -> (x, z, -y)
R_ZUP_TO_YUP = np.array([
    [1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "eos-microcosm-trainer/4.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def gl_matrix_to_eos_yup_se3(mat4):
    m = np.asarray(mat4, dtype=np.float64)
    r_gl = m[:3, :3].copy()
    r_gl[:, 1] *= -1.0
    r_gl[:, 2] *= -1.0
    c_zup = m[:3, 3].copy()
    r_yup = R_ZUP_TO_YUP @ r_gl
    c_yup = R_ZUP_TO_YUP @ c_zup
    return r_yup.astype(np.float32), c_yup.astype(np.float32)


def normalize_scene_radius(items, target_radius=TARGET_RADIUS):
    radii = [float(np.linalg.norm(c)) for (_, _, _, c, _, _) in items]
    mean_r = float(np.mean(radii)) if radii else target_radius
    if mean_r < 1e-6:
        mean_r = 1.0
    scale = target_radius / mean_r
    out = []
    for rgb, inv_z, R_cam, C_cam, fx, fy in items:
        c_scaled = (C_cam * scale).astype(np.float32)
        cam_dist = float(np.linalg.norm(c_scaled))
        # Rescale inverse depth consistently with camera distance scale
        iz = np.where(inv_z > 0, (1.0 / ((1.0 / np.maximum(inv_z, 1e-4) - 1.0) * scale + 1.0)), 0.0).astype(np.float32)
        out.append((rgb, iz, R_cam, c_scaled, fx, fy))
    return out


def load_blender_scene(scene: str, W: int, H: int):
    tr_meta = json.loads(fetch_bytes(f"{HF_BASE}/{scene}/transforms_train.json").decode("utf-8"))
    va_meta = json.loads(fetch_bytes(f"{HF_BASE}/{scene}/transforms_val.json").decode("utf-8"))

    def load_split(meta, max_views):
        angle_x = float(meta["camera_angle_x"])
        fx = 0.5 * W / math.tan(0.5 * angle_x)
        fy = fx
        frames = meta["frames"]
        step = max(1, len(frames) // max_views)
        chosen = [frames[i * step] for i in range(min(max_views, len(frames)))]

        def one(fr):
            rel = fr["file_path"].lstrip("./")
            if not rel.endswith(".png"):
                rel += ".png"
            raw = fetch_bytes(f"{HF_BASE}/{scene}/{rel}")
            img = Image.open(io.BytesIO(raw)).convert("RGBA").resize((W, H), Image.BILINEAR)
            arr = np.asarray(img, dtype=np.float32) / 255.0
            alpha = arr[..., 3:4]
            rgb = arr[..., :3] * alpha + BG_SLATE[None, None, :] * (1.0 - alpha)
            R_cam, C_cam = gl_matrix_to_eos_yup_se3(fr["transform_matrix"])
            cam_dist = float(np.linalg.norm(C_cam))
            inv_z = (alpha[..., 0] / (cam_dist + 1.0)).astype(np.float32)
            return rgb.astype(np.float32), inv_z, R_cam, C_cam, fx, fy

        with ThreadPoolExecutor(max_workers=16) as ex:
            return list(ex.map(one, chosen))

    tr_items = load_split(tr_meta, TRAIN_VIEWS_BLENDER)
    va_items = load_split(va_meta, VAL_VIEWS_BLENDER)
    radii = [float(np.linalg.norm(x[3])) for x in tr_items]
    scale = TARGET_RADIUS / max(float(np.mean(radii)), 1e-6)

    def rescale(items):
        res = []
        for rgb, inv_z, R_cam, C_cam, fx, fy in items:
            cs = (C_cam * scale).astype(np.float32)
            d = float(np.linalg.norm(cs))
            mask = (inv_z > 0).astype(np.float32)
            res.append((rgb, mask / (d + 1.0), R_cam, cs, fx, fy))
        return res

    return rescale(tr_items), rescale(va_items)


COLMAP_PARAM_COUNTS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}


def qvec_to_rotmat(qvec):
    w, x, y, z = qvec
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
    ], dtype=np.float64)


def load_colmap_real_scene(scene: str, W: int, H: int):
    cams_bin = fetch_bytes(f"{HF_BASE}/{scene}/sparse/0/cameras.bin")
    imgs_bin = fetch_bytes(f"{HF_BASE}/{scene}/sparse/0/images.bin")

    # Parse cameras.bin
    cameras = {}
    off = 0
    num_cams = struct.unpack_from("<Q", cams_bin, off)[0]
    off += 8
    for _ in range(num_cams):
        cam_id, model_id, cw, ch = struct.unpack_from("<IiQQ", cams_bin, off)
        off += 24
        n_p = COLMAP_PARAM_COUNTS[model_id]
        params = struct.unpack_from(f"<{n_p}d", cams_bin, off)
        off += 8 * n_p
        fx = params[0]
        fy = params[1] if model_id in (1, 4, 5, 6, 8, 9, 10) else fx
        cameras[cam_id] = (cw, ch, fx, fy)

    # Parse images.bin
    entries = []
    off = 0
    num_imgs = struct.unpack_from("<Q", imgs_bin, off)[0]
    off += 8
    for _ in range(num_imgs):
        img_id = struct.unpack_from("<I", imgs_bin, off)[0]
        off += 4
        qvec = struct.unpack_from("<4d", imgs_bin, off)
        off += 32
        tvec = struct.unpack_from("<3d", imgs_bin, off)
        off += 24
        cam_id = struct.unpack_from("<I", imgs_bin, off)[0]
        off += 4
        end = imgs_bin.index(b"\x00", off)
        name = imgs_bin[off:end].decode("utf-8")
        off = end + 1
        num_pts2d = struct.unpack_from("<Q", imgs_bin, off)[0]
        off += 8 + num_pts2d * 24

        R_w2c = qvec_to_rotmat(qvec)
        R_c2w = R_w2c.T
        C = -R_c2w @ np.asarray(tvec, dtype=np.float64)
        entries.append((name, cam_id, R_c2w, C))

    entries.sort(key=lambda x: x[0])
    # Center & normalize radius across all poses, flip COLMAP world Y if inverted
    centers = np.array([e[3] for e in entries], dtype=np.float64)
    centroid = centers.mean(axis=0)
    radii = np.linalg.norm(centers - centroid, axis=1)
    scale = TARGET_RADIUS / max(float(radii.mean()), 1e-6)

    # Split every 8th image for val, remaining strided up to TRAIN_VIEWS_REAL for train
    val_idx = set(range(0, len(entries), max(1, len(entries) // VAL_VIEWS_REAL))[:VAL_VIEWS_REAL])
    tr_cand = [i for i in range(len(entries)) if i not in val_idx]
    step = max(1, len(tr_cand) // TRAIN_VIEWS_REAL)
    tr_idx = [tr_cand[i * step] for i in range(min(TRAIN_VIEWS_REAL, len(tr_cand)))]

    def fetch_view(e):
        name, cam_id, R_c2w, C = e
        cw, ch, fx0, fy0 = cameras[cam_id]
        fx = fx0 * (W / float(cw))
        fy = fy0 * (H / float(ch))
        raw = fetch_bytes(f"{HF_BASE}/{scene}/images_8/{name}")
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((W, H), Image.BILINEAR)
        rgb = (np.asarray(img, dtype=np.float32) / 255.0).astype(np.float32)
        c_norm = ((C - centroid) * scale).astype(np.float32)
        inv_z = np.full((H, W), 1.0 / (float(np.linalg.norm(c_norm)) + 1.0), dtype=np.float32)
        return rgb, inv_z, R_c2w.astype(np.float32), c_norm, float(fx), float(fy)

    with ThreadPoolExecutor(max_workers=12) as ex:
        tr_items = list(ex.map(fetch_view, [entries[i] for i in tr_idx]))
        va_items = list(ex.map(fetch_view, [entries[i] for i in sorted(val_idx)]))
    return tr_items, va_items


def build_ray_frame(R_cam: np.ndarray, C_cam: np.ndarray, u: float, v: float, fx: float, fy: float, cx: float, cy: float):
    d_cam = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
    d_world = R_cam.astype(np.float64) @ d_cam
    z_axis = d_world / max(np.linalg.norm(d_world), 1e-12)
    cam_up = R_cam[:, 1].astype(np.float64)  # matches Go spatial.BuildRayFrame (yDown = +R[:, 1])
    if abs(float(np.dot(cam_up, z_axis))) > 0.99:
        cam_up = R_cam[:, 0].astype(np.float64)
    x_axis = np.cross(cam_up, z_axis)
    nx = np.linalg.norm(x_axis)
    x_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64) if nx < 1e-12 else x_axis / nx
    y_axis = np.cross(z_axis, x_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32), C_cam.astype(np.float32)


def build_view_meta(R_cam, C_cam, fx: float, fy: float, W: int, H: int, PATCH: int, timestamp: float = 0.0, flags_val: int = FLAG_MOD | FLAG_ROPE | FLAG_RICE, posed: bool = True):
    GRID_W, GRID_H = W // PATCH, H // PATCH
    T = GRID_W * GRID_H
    cx, cy = W * 0.5, H * 0.5
    rows_c = np.zeros(T, dtype=np.float32)
    cols_c = np.zeros(T, dtype=np.float32)
    ts_arr = np.full(T, timestamp, dtype=np.float32)
    flags = np.full(T, flags_val, dtype=np.int32)
    R_arr = np.zeros((T, 3, 3), dtype=np.float32)
    C_arr = np.zeros((T, 3), dtype=np.float32)
    idx = 0
    for gy in range(GRID_H):
        vc = gy * PATCH + PATCH / 2.0
        for gx in range(GRID_W):
            uc = gx * PATCH + PATCH / 2.0
            rows_c[idx] = (vc - cy) / float(H)
            cols_c[idx] = (uc - cx) / float(W)
            if posed:
                rr, cc = build_ray_frame(R_cam, C_cam, uc, vc, fx, fy, cx, cy)
                R_arr[idx] = rr
                C_arr[idx] = cc
            else:
                R_arr[idx] = np.eye(3, dtype=np.float32)
            idx += 1
    return rows_c, cols_c, ts_arr, flags, R_arr, C_arr


def patches_from_rgbinvz(rgb: torch.Tensor, inv_z: torch.Tensor, PATCH: int, GRID_H: int, GRID_W: int):
    rgbd = torch.cat([rgb, inv_z[..., None]], dim=-1)
    p = rgbd.view(GRID_H, PATCH, GRID_W, PATCH, IN_CH).permute(0, 2, 1, 3, 4).contiguous()
    return p.view(GRID_H * GRID_W, PATCH * PATCH * IN_CH)


def rgbinvz_from_patches(patches: torch.Tensor, PATCH: int, GRID_H: int, GRID_W: int, H: int, W: int):
    # Supports (..., T, pl)
    lead = patches.shape[:-2]
    p = patches.view(*lead, GRID_H, GRID_W, PATCH, PATCH, IN_CH)
    if len(lead) == 0:
        img = p.permute(0, 2, 1, 3, 4).contiguous().view(H, W, IN_CH)
    elif len(lead) == 1:
        img = p.permute(0, 1, 3, 2, 4, 5).contiguous().view(lead[0], H, W, IN_CH)
    else:
        img = p.permute(0, 1, 2, 4, 3, 5, 6).contiguous().view(*lead, H, W, IN_CH)
    return img[..., :3], img[..., 3]


class PatchCodecPT(nn.Module):
    def __init__(self, patch_size: int, latent_dim: int):
        super().__init__()
        pl = patch_size * patch_size * IN_CH
        self.wenc = nn.Parameter(torch.randn(latent_dim, pl) * math.sqrt(2.0 / (pl + latent_dim)))
        self.benc = nn.Parameter(torch.zeros(latent_dim))
        self.wdec = nn.Parameter(torch.randn(pl, latent_dim) * math.sqrt(2.0 / (latent_dim + pl)))
        self.bdec = nn.Parameter(torch.zeros(pl))

    def encode(self, x):
        return F.linear(x, self.wenc, self.benc)

    def decode(self, z):
        return F.linear(z, self.wdec, self.bdec)

    @torch.no_grad()
    def fold_global_scale(self, mu: torch.Tensor, global_std: float):
        # Subtract per-channel mean and divide ALL channels uniformly by global_std
        # so high-frequency PCA directions do NOT blow up sub-pixel noise.
        s = max(float(global_std), 1e-3)
        self.wenc.div_(s)
        self.benc.sub_(mu).div_(s)
        self.bdec.add_(self.wdec @ mu)
        self.wdec.mul_(s)


def apply_rope_1d(x, offset, width, pos, theta_base=10000.0):
    if width == 0:
        return x
    pairs = width // 2
    k = torch.arange(pairs, device=x.device, dtype=torch.float32)
    freq = (theta_base ** (-k / float(pairs))).to(x.dtype)
    ang = pos.unsqueeze(-1).to(x.dtype) * freq
    c = torch.cos(ang)
    s = torch.sin(ang)
    seg = x[..., offset:offset + width]
    a = seg[..., 0::2]
    b = seg[..., 1::2]
    rot = torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2)
    return torch.cat([x[..., :offset], rot, x[..., offset + width:]], dim=-1)


def apply_se3_4blocks(vec4_groups, mat4):
    return torch.einsum("bnhmc,bncd->bnhmd", vec4_groups, mat4)


class SpatialDiTPT(nn.Module):
    def __init__(self, cfg, split):
        super().__init__()
        self.cfg = cfg
        self.split = split
        h = cfg["HiddenDim"]
        td = cfg["TokenDim"]
        qdim = cfg["QHeads"] * cfg["HeadDim"]
        kvdim = cfg["KVHeads"] * cfg["HeadDim"]
        fdim = cfg["FFNDim"]

        self.win = nn.Parameter(torch.randn(h, td) * math.sqrt(1.0 / td))
        self.bin = nn.Parameter(torch.zeros(h))
        self.wout = nn.Parameter(torch.randn(td, h) * 0.02)
        self.bout = nn.Parameter(torch.zeros(td))
        self.wt1 = nn.Parameter(torch.randn(h, h) * math.sqrt(1.0 / h))
        self.wt2 = nn.Parameter(torch.randn(h, h) * math.sqrt(1.0 / h))
        self.final_norm_gain = nn.Parameter(torch.ones(h))

        self.blocks = nn.ModuleList()
        for _ in range(cfg["Layers"]):
            blk = nn.ParameterDict({
                "norm_gain": nn.Parameter(torch.ones(h)),
                "attn_scale": nn.Parameter(torch.zeros(h)),
                "attn_shift": nn.Parameter(torch.zeros(h)),
                "attn_gate": nn.Parameter(torch.ones(h) * 0.2),
                "ffn_scale": nn.Parameter(torch.zeros(h)),
                "ffn_shift": nn.Parameter(torch.zeros(h)),
                "ffn_gate": nn.Parameter(torch.ones(h) * 0.2),
                "wq": nn.Parameter(torch.randn(qdim, h) * math.sqrt(1.0 / h)),
                "wk": nn.Parameter(torch.randn(kvdim, h) * math.sqrt(1.0 / h)),
                "wv": nn.Parameter(torch.randn(kvdim, h) * math.sqrt(1.0 / h)),
                "wo": nn.Parameter(torch.randn(h, qdim) * math.sqrt(1.0 / qdim) * 0.4),
                "wgate": nn.Parameter(torch.randn(fdim, h) * math.sqrt(1.0 / h)),
                "wup": nn.Parameter(torch.randn(fdim, h) * math.sqrt(1.0 / h)),
                "wdown": nn.Parameter(torch.randn(h, fdim) * math.sqrt(1.0 / fdim) * 0.4),
            })
            self.blocks.append(blk)

    def rms_norm(self, x, gain):
        x32 = x.float()
        rms = torch.sqrt(torch.mean(x32 * x32, dim=-1, keepdim=True) + 1e-6)
        return ((x32 / rms) * gain.float()).to(x.dtype)

    def timestep_cond(self, t: torch.Tensor):
        h = self.cfg["HiddenDim"]
        ks = torch.arange(0, h, 2, device=t.device, dtype=torch.float32) // 2
        angle = t.float().unsqueeze(-1) * (self.cfg["ThetaBase"] ** (-2.0 * ks / float(h)))
        emb = torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1).flatten(-2).to(self.wt1.dtype)
        hidden = torch.tanh(F.linear(emb, self.wt1))
        return F.linear(hidden, self.wt2)

    def _run_block(self, blk, x, cond, mod_on, layer_mask, pos_t, pos_r, pos_c, q_mat, k_mat, o_mat):
        B, N, h = x.shape
        qh = self.cfg["QHeads"]
        kvh = self.cfg["KVHeads"]
        d = self.cfg["HeadDim"]
        group = qh // kvh
        t_ch, r_ch, c_ch, rice_ch = self.split
        rice_off = t_ch + r_ch + c_ch
        m_blocks = rice_ch // 4

        xn = self.rms_norm(x, blk["norm_gain"])
        sa = torch.where(mod_on, 1.0 + cond * blk["attn_scale"], torch.ones_like(x))
        ba = torch.where(mod_on, cond * blk["attn_shift"], torch.zeros_like(x))
        sf = torch.where(mod_on, 1.0 + cond * blk["ffn_scale"], torch.ones_like(x))
        bf = torch.where(mod_on, cond * blk["ffn_shift"], torch.zeros_like(x))
        ha = xn * sa + ba
        hf = xn * sf + bf

        q = F.linear(ha, blk["wq"]).view(B, N, qh, d)
        k = F.linear(ha, blk["wk"]).view(B, N, kvh, d)
        v = F.linear(ha, blk["wv"]).view(B, N, kvh, d)

        q = apply_rope_1d(q, 0, t_ch, pos_t, self.cfg["ThetaBase"])
        q = apply_rope_1d(q, t_ch, r_ch, pos_r, self.cfg["ThetaBase"])
        q = apply_rope_1d(q, t_ch + r_ch, c_ch, pos_c, self.cfg["ThetaBase"])
        k = apply_rope_1d(k, 0, t_ch, pos_t, self.cfg["ThetaBase"])
        k = apply_rope_1d(k, t_ch, r_ch, pos_r, self.cfg["ThetaBase"])
        k = apply_rope_1d(k, t_ch + r_ch, c_ch, pos_c, self.cfg["ThetaBase"])

        q_rice = apply_se3_4blocks(q[..., rice_off:].view(B, N, qh, m_blocks, 4), q_mat).reshape(B, N, qh, rice_ch)
        k_rice = apply_se3_4blocks(k[..., rice_off:].view(B, N, kvh, m_blocks, 4), k_mat).reshape(B, N, kvh, rice_ch)
        v_rice = apply_se3_4blocks(v[..., rice_off:].view(B, N, kvh, m_blocks, 4), k_mat).reshape(B, N, kvh, rice_ch)
        q = torch.cat([q[..., :rice_off], q_rice], dim=-1)
        k = torch.cat([k[..., :rice_off], k_rice], dim=-1)
        v = torch.cat([v[..., :rice_off], v_rice], dim=-1)

        k_rep = k.repeat_interleave(group, dim=2)
        v_rep = v.repeat_interleave(group, dim=2)
        acc = F.scaled_dot_product_attention(
            q.transpose(1, 2), k_rep.transpose(1, 2), v_rep.transpose(1, 2),
            attn_mask=layer_mask.unsqueeze(1), dropout_p=0.0,
        ).transpose(1, 2)

        acc_rice = apply_se3_4blocks(acc[..., rice_off:].view(B, N, qh, m_blocks, 4), o_mat).reshape(B, N, qh, rice_ch)
        acc = torch.cat([acc[..., :rice_off], acc_rice], dim=-1).reshape(B, N, qh * d)

        attn_proj = F.linear(acc, blk["wo"])
        ffn_proj = F.linear(F.silu(F.linear(hf, blk["wgate"])) * F.linear(hf, blk["wup"]), blk["wdown"])

        ga = torch.where(mod_on, blk["attn_gate"].view(1, 1, h), torch.ones_like(x))
        gf = torch.where(mod_on, blk["ffn_gate"].view(1, 1, h), torch.ones_like(x))
        return x + ga * attn_proj + gf * ffn_proj

    def forward(self, feats, timestep, ts, rows, cols, flags, R, C, view_idx, base_mask, use_ckpt=False):
        B, N, _ = feats.shape
        dt = feats.dtype

        cond = self.timestep_cond(timestep).unsqueeze(1).to(dt)
        mod_on = ((flags & FLAG_MOD) != 0).unsqueeze(-1)
        rope_on = ((flags & FLAG_ROPE) != 0)
        rice_on = ((flags & FLAG_RICE) != 0)
        null_on = ((flags & FLAG_NULL) != 0)
        posed = rice_on & (~null_on)

        eye4 = torch.eye(4, device=feats.device, dtype=dt).view(1, 1, 4, 4).expand(B, N, 4, 4).clone()
        T_pose = eye4.clone()
        T_pose[..., :3, :3] = R.to(dt)
        T_pose[..., :3, 3] = C.to(dt)

        invT_pose = eye4.clone()
        Rt = R.to(dt).transpose(-1, -2)
        tc = torch.einsum("bnij,bnj->bni", Rt, C.to(dt))
        invT_pose[..., :3, :3] = Rt
        invT_pose[..., :3, 3] = -tc

        S_mat = eye4.clone()
        S_mat[..., 3, 3] = -1.0

        posed_4 = posed.view(B, N, 1, 1)
        null_4 = null_on.view(B, N, 1, 1)
        q_mat = torch.where(posed_4, invT_pose, eye4)
        k_mat = torch.where(null_4, S_mat, torch.where(posed_4, T_pose.transpose(-1, -2), eye4))
        o_mat = torch.where(posed_4, invT_pose.transpose(-1, -2), eye4)

        pos_t = torch.where(rope_on, ts, torch.zeros_like(ts)).to(dt).unsqueeze(2)
        pos_r = torch.where(rope_on, rows, torch.zeros_like(rows)).to(dt).unsqueeze(2)
        pos_c = torch.where(rope_on, cols, torch.zeros_like(cols)).to(dt).unsqueeze(2)

        x = F.linear(feats, self.win, self.bin)
        for li, blk in enumerate(self.blocks):
            is_global = (li % self.cfg["GlobalEvery"]) == (self.cfg["GlobalEvery"] - 1)
            if is_global or self.cfg["LocalWindowViews"] <= 0:
                layer_mask = base_mask
            else:
                v_diff = (view_idx.unsqueeze(2) - view_idx.unsqueeze(1)).abs() <= self.cfg["LocalWindowViews"]
                layer_mask = base_mask & v_diff

            if use_ckpt and self.training:
                x = ckpt.checkpoint(
                    self._run_block, blk, x, cond, mod_on, layer_mask, pos_t, pos_r, pos_c, q_mat, k_mat, o_mat,
                    use_reentrant=False,
                )
            else:
                x = self._run_block(blk, x, cond, mod_on, layer_mask, pos_t, pos_r, pos_c, q_mat, k_mat, o_mat)

        xf = self.rms_norm(x, self.final_norm_gain)
        return F.linear(xf, self.wout, self.bout)


def build_tf_mask(m_views: int, T: int):
    mask = torch.zeros((2 * m_views * T, 2 * m_views * T), dtype=torch.bool, device=device)
    for i in range(m_views):
        q0, q1 = i * T, (i + 1) * T
        mask[q0:q1, 0:(i + 1) * T] = True
        nq0, nq1 = (m_views + i) * T, (m_views + i + 1) * T
        if i > 0:
            mask[nq0:nq1, 0:i * T] = True
        mask[nq0:nq1, nq0:nq1] = True
    return mask


def export_eosmw1(path: str, codec: PatchCodecPT, model: SpatialDiTPT, dit_cfg: dict, patch_size: int, W: int, H: int, train_steps: int, final_loss: float, parity_payload: dict):
    tensors = []
    blob_parts = []
    offset = 0

    def add_tensor(name: str, t: torch.Tensor):
        nonlocal offset
        arr = t.detach().cpu().contiguous().to(torch.float32).numpy()
        flat = arr.reshape(-1)
        tensors.append({"name": name, "shape": list(arr.shape), "offset": offset, "length": int(flat.size)})
        blob_parts.append(flat.tobytes())
        offset += int(flat.size)

    add_tensor("win", model.win)
    add_tensor("bin", model.bin)
    add_tensor("wout", model.wout)
    add_tensor("bout", model.bout)
    add_tensor("wt1", model.wt1)
    add_tensor("wt2", model.wt2)
    add_tensor("final_norm_gain", model.final_norm_gain)
    for li, blk in enumerate(model.blocks):
        for k in ["norm_gain", "attn_scale", "attn_shift", "attn_gate",
                  "ffn_scale", "ffn_shift", "ffn_gate",
                  "wq", "wk", "wv", "wo", "wgate", "wup", "wdown"]:
            add_tensor(f"blocks.{li}.{k}", blk[k])
    add_tensor("codec.wenc", codec.wenc)
    add_tensor("codec.benc", codec.benc)
    add_tensor("codec.wdec", codec.wdec)
    add_tensor("codec.bdec", codec.bdec)

    header = {
        "profile": "v5-flagship",
        "name": "eos-microcosm-v6",
        "sceneScale": 1.0,
        "trainSteps": train_steps,
        "finalLoss": float(final_loss),
        "imageWidth": W,
        "imageHeight": H,
        "ditConfig": dit_cfg,
        "codecConfig": {"PatchSize": patch_size, "InChannels": IN_CH, "LatentDim": dit_cfg["TokenDim"]},
        "tensors": tensors,
        "parityCheck": parity_payload,
    }
    hdr_bytes = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(b"EOSMW1\x00\x00")
        f.write(struct.pack("<I", len(hdr_bytes)))
        f.write(hdr_bytes)
        for part in blob_parts:
            f.write(part)


def main():
    t0 = time.time()
    vram_gb = 0.0
    gpu_name = "cpu"
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024 ** 3)
        gpu_name = props.name
    print(f"Running on {device} ({gpu_name}, {vram_gb:.1f} GB VRAM)", flush=True)

    if vram_gb >= 38.0:
        W, H, PATCH, LATENT_DIM = 128, 128, 4, 64
        SPLIT = (12, 20, 20, 12)  # CompactHeadChannelSplit(64)
        DIT_CFG = {
            "Layers": 8, "HiddenDim": 512, "QHeads": 8, "KVHeads": 2, "HeadDim": 64,
            "FFNDim": 1536, "GlobalEvery": 1, "LocalWindowViews": 1, "ThetaBase": 10000.0,
            "Seed": 42, "TokenDim": LATENT_DIM,
        }
        B, STEPS, WARMUP, LR, USE_BF16, EMA_DECAY, USE_CKPT = 2, 8000, 400, 3e-4, True, 0.998, True
    elif vram_gb >= 20.0:
        W, H, PATCH, LATENT_DIM = 128, 128, 8, 64
        SPLIT = (12, 20, 20, 12)  # CompactHeadChannelSplit(64)
        DIT_CFG = {
            "Layers": 10, "HiddenDim": 512, "QHeads": 8, "KVHeads": 2, "HeadDim": 64,
            "FFNDim": 1536, "GlobalEvery": 1, "LocalWindowViews": 1, "ThetaBase": 10000.0,
            "Seed": 42, "TokenDim": LATENT_DIM,
        }
        B, STEPS, WARMUP, LR, USE_BF16, EMA_DECAY, USE_CKPT = 6, 8500, 400, 4e-4, True, 0.998, False
    else:
        W, H, PATCH, LATENT_DIM = 128, 128, 8, 64
        SPLIT = (12, 20, 20, 12)  # CompactHeadChannelSplit(64)
        DIT_CFG = {
            "Layers": 8, "HiddenDim": 512, "QHeads": 8, "KVHeads": 2, "HeadDim": 64,
            "FFNDim": 1280, "GlobalEvery": 1, "LocalWindowViews": 1, "ThetaBase": 10000.0,
            "Seed": 42, "TokenDim": LATENT_DIM,
        }
        B, STEPS, WARMUP, LR, USE_BF16, EMA_DECAY, USE_CKPT = 4, 6500, 300, 4e-4, False, 0.997, False

    GRID_W, GRID_H = W // PATCH, H // PATCH
    T = GRID_W * GRID_H
    amp_dtype = torch.bfloat16 if USE_BF16 else torch.float16
    print(f"Tier geometry: {W}x{H}, patch={PATCH} ({T} toks/view), hidden={DIT_CFG['HiddenDim']}, layers={DIT_CFG['Layers']}, B={B}, STEPS={STEPS}", flush=True)

    # Load all 8 Blender scenes + real COLMAP scenes (graceful fallback on COLMAP errors)
    scene_names = []
    train_patches, train_meta_ctx, train_meta_tgt, train_raw = [], [], [], []
    val_patches, val_meta, val_raw = [], [], []

    def ingest_scene(name, tr_items, va_items):
        scene_names.append(name)
        for items, p_list, mc_list, mt_list, r_list, is_train in [
            (tr_items, train_patches, train_meta_ctx, train_meta_tgt, train_raw, True),
            (va_items, val_patches, None, val_meta, val_raw, False),
        ]:
            ps, mcs, mts, rs = [], [], [], []
            for rgb, inv_z, R_cam, C_cam, fx, fy in items:
                rgb_t = torch.from_numpy(rgb).to(device)
                iz_t = torch.from_numpy(inv_z).to(device)
                ps.append(patches_from_rgbinvz(rgb_t, iz_t, PATCH, GRID_H, GRID_W))
                if is_train:
                    # Clean context uses FlagModulation=0 so clean views are timestep-invariant
                    mcs.append(build_view_meta(R_cam, C_cam, fx, fy, W, H, PATCH, 0.0, flags_val=FLAG_ROPE | FLAG_RICE, posed=True))
                mts.append(build_view_meta(R_cam, C_cam, fx, fy, W, H, PATCH, 0.0, flags_val=FLAG_MOD | FLAG_ROPE | FLAG_RICE, posed=True))
                rs.append((rgb_t, iz_t))
            p_list.append(ps)
            if is_train:
                mc_list.append(mcs)
            mt_list.append(mts)
            r_list.append(rs)

    for sc in BLENDER_SCENES:
        tr_it, va_it = load_blender_scene(sc, W, H)
        ingest_scene(sc, tr_it, va_it)
    print(f"Loaded {len(BLENDER_SCENES)} Blender scenes ({sum(len(x) for x in train_patches)} train views)", flush=True)

    for sc in REAL_SCENES:
        try:
            tr_it, va_it = load_colmap_real_scene(sc, W, H)
            ingest_scene(sc, tr_it, va_it)
            print(f"Loaded real scene '{sc}': {len(tr_it)} train + {len(va_it)} val", flush=True)
        except Exception as exc:
            print(f"Skipping real scene '{sc}': {exc}", flush=True)

    # Pad into uniform-count random-access storage per scene
    print(f"Dataset ready: {len(scene_names)} scenes ({sum(len(x) for x in train_patches)} train + {sum(len(x) for x in val_patches)} val) in {time.time()-t0:.1f}s", flush=True)

    # Stage 1: Train PatchCodec + isotropic global scalar normalization
    codec = PatchCodecPT(PATCH, LATENT_DIM).to(device)
    opt_c = torch.optim.AdamW(codec.parameters(), lr=4e-3, weight_decay=1e-5)
    all_tr_patches = torch.cat([torch.stack(p, dim=0).reshape(-1, PATCH * PATCH * IN_CH) for p in train_patches], dim=0)
    for _ in range(2000):
        idx = torch.randint(0, all_tr_patches.shape[0], (2048,), device=device)
        batch = all_tr_patches[idx]
        loss_c = F.mse_loss(codec.decode(codec.encode(batch)), batch)
        opt_c.zero_grad()
        loss_c.backward()
        opt_c.step()

    with torch.no_grad():
        raw_lat = codec.encode(all_tr_patches)
        mu = raw_lat.mean(dim=0)
        global_std = float(raw_lat.std().item())
        codec.fold_global_scale(mu, global_std)

        c_psnrs = []
        for si in range(len(scene_names)):
            gt_rgb, _ = val_raw[si][0]
            rec_rgb, _ = rgbinvz_from_patches(codec.decode(codec.encode(val_patches[si][0])), PATCH, GRID_H, GRID_W, H, W)
            c_psnrs.append(-10.0 * math.log10(float(F.mse_loss(rec_rgb.clamp(0, 1), gt_rgb).clamp(min=1e-10))))
        codec_psnr = float(np.mean(c_psnrs))

        train_latents = [codec.encode(torch.stack(p, dim=0)) for p in train_patches]
        lat_cat = torch.cat([l.reshape(-1, LATENT_DIM) for l in train_latents], dim=0)
        lat_mean = float(lat_cat.mean().item())
        lat_std = float(lat_cat.std().item())
    print(f"Codec trained (global scale={global_std:.4f}): held-out PSNR={codec_psnr:.2f} dB, latent mean={lat_mean:.4f} std={lat_std:.4f}", flush=True)

    # Stage 2: SpatialDiT with Clean-Ctx FlagMod=0 + Exact CFG + Joint Velocity/RGB/Gradient Loss
    model = SpatialDiTPT(DIT_CFG, SPLIT).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    param_cnt = sum(p.numel() for p in model.parameters())
    print(f"SpatialDiT ({param_cnt:,} params), amp={amp_dtype}, ema={EMA_DECAY}", flush=True)

    # Pre-stage all training metadata and GT RGBs on GPU for zero CPU->GPU overhead per step
    def stack_meta_gpu(meta_per_scene):
        staged = []
        for view_list in meta_per_scene:
            rc = torch.stack([torch.from_numpy(m[0]) for m in view_list], dim=0).to(device)
            cc = torch.stack([torch.from_numpy(m[1]) for m in view_list], dim=0).to(device)
            tsc = torch.stack([torch.from_numpy(m[2]) for m in view_list], dim=0).to(device)
            fl = torch.stack([torch.from_numpy(m[3]) for m in view_list], dim=0).to(device)
            rr = torch.stack([torch.from_numpy(m[4]) for m in view_list], dim=0).to(device)
            ccc = torch.stack([torch.from_numpy(m[5]) for m in view_list], dim=0).to(device)
            staged.append((rc, cc, tsc, fl, rr, ccc))
        return staged

    train_meta_ctx_gpu = stack_meta_gpu(train_meta_ctx)
    train_meta_tgt_gpu = stack_meta_gpu(train_meta_tgt)
    train_gt_rgb_gpu = [torch.stack([r[0] for r in rs], dim=0) for rs in train_raw]
    train_gt_iz_gpu = [torch.stack([r[1] for r in rs], dim=0) for rs in train_raw]

    # 3:1 curriculum weight toward Blender objects for cleaner single-object reconstruction
    n_blender = min(len(BLENDER_SCENES), len(scene_names))
    scene_pool = list(range(n_blender)) * 3 + list(range(n_blender, len(scene_names)))
    scene_pool_t = torch.tensor(scene_pool, dtype=torch.int64)

    M_VIEWS = 3
    tf_mask_single = build_tf_mask(M_VIEWS, T)
    # Match bidirectional multi-ref context (views 0..M_VIEWS-1 all see full ctx prefix when conditioning later targets)
    tf_mask_bidir = tf_mask_single.clone()
    tf_mask_bidir[:M_VIEWS * T, :M_VIEWS * T] = True
    tf_mask_bidir[M_VIEWS * T:, :M_VIEWS * T] = True
    for vi in range(M_VIEWS):
        tf_mask_bidir[(M_VIEWS + vi) * T : (M_VIEWS + vi + 1) * T, vi * T : (vi + 1) * T] = False

    def ssim3_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # pred, target: (B, M, H, W, 3) -> 3x3 local window SSIM distance
        p = pred.reshape(-1, H, W, 3).permute(0, 3, 1, 2)
        g = target.reshape(-1, H, W, 3).permute(0, 3, 1, 2)
        mu_p = F.avg_pool2d(p, 3, 1, 1)
        mu_g = F.avg_pool2d(g, 3, 1, 1)
        sp = F.avg_pool2d(p * p, 3, 1, 1) - mu_p * mu_p
        sg = F.avg_pool2d(g * g, 3, 1, 1) - mu_g * mu_g
        spg = F.avg_pool2d(p * g, 3, 1, 1) - mu_p * mu_g
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim = ((2.0 * mu_p * mu_g + c1) * (2.0 * spg + c2)) / ((mu_p ** 2 + mu_g ** 2 + c1) * (sp + sg + c2) + 1e-6)
        return (1.0 - ssim).clamp(min=0.0, max=2.0).view(B, M_VIEWS, 3, H, W).mean(dim=(2, 3, 4))
    vidx_row = torch.cat([
        torch.arange(M_VIEWS, device=device, dtype=torch.int64).repeat_interleave(T),
        torch.arange(M_VIEWS, device=device, dtype=torch.int64).repeat_interleave(T),
    ], dim=0)
    vidx_t = vidx_row.unsqueeze(0).expand(B, -1).contiguous()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4, betas=(0.9, 0.99))

    def lr_lambda(st):
        if st < WARMUP:
            return float(st + 1) / float(WARMUP)
        prog = float(st - WARMUP) / float(max(1, STEPS - WARMUP))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=not USE_BF16)
    t_train = time.time()
    last_loss = 0.0
    use_ckpt = USE_CKPT

    clean_feats = torch.empty((B, M_VIEWS, T, LATENT_DIM), device=device)
    ctx_in_feats = torch.empty((B, M_VIEWS, T, LATENT_DIM), device=device)
    gt_rgbs = torch.empty((B, M_VIEWS, H, W, 3), device=device)
    gt_izs = torch.empty((B, M_VIEWS, H, W), device=device)
    ts_t = torch.empty((B, 2 * M_VIEWS * T), device=device)
    rows_t = torch.empty((B, 2 * M_VIEWS * T), device=device)
    cols_t = torch.empty((B, 2 * M_VIEWS * T), device=device)
    flags_t = torch.empty((B, 2 * M_VIEWS * T), dtype=torch.int32, device=device)
    R_t = torch.empty((B, 2 * M_VIEWS * T, 3, 3), device=device)
    C_t = torch.empty((B, 2 * M_VIEWS * T, 3), device=device)

    for step in range(STEPS):
        s_idx = scene_pool_t[torch.randint(0, len(scene_pool), (B,))]
        mask_b = torch.empty((B, 2 * M_VIEWS * T, 2 * M_VIEWS * T), dtype=torch.bool, device=device)

        for bi in range(B):
            si = int(s_idx[bi])
            n_v = train_latents[si].shape[0]
            perm = torch.randperm(n_v, device=device)[:M_VIEWS]
            drop_uncond = (torch.rand(1).item() < 0.15)
            # Match both sequential causal and progressive bidirectional multi-view anchoring
            mask_b[bi] = tf_mask_bidir if (torch.rand(1).item() < 0.5) else tf_mask_single
            clean_feats[bi] = train_latents[si][perm]
            ctx_in_feats[bi] = clean_feats[bi]
            # Slight context robustness perturbation on 25% of steps so progressive keyframes generalize
            if torch.rand(1).item() < 0.25:
                ctx_in_feats[bi, 1:] = ctx_in_feats[bi, 1:] + 0.04 * torch.randn_like(ctx_in_feats[bi, 1:])
            gt_rgbs[bi] = train_gt_rgb_gpu[si][perm]
            gt_izs[bi] = train_gt_iz_gpu[si][perm]

            rc_c, cc_c, tsc_c, fl_c, rr_c, ccc_c = train_meta_ctx_gpu[si]
            rows_t[bi, :M_VIEWS * T] = rc_c[perm].reshape(-1)
            cols_t[bi, :M_VIEWS * T] = cc_c[perm].reshape(-1)
            ts_t[bi, :M_VIEWS * T] = tsc_c[perm].reshape(-1)
            flags_t[bi, :M_VIEWS * T] = fl_c[perm].reshape(-1)
            R_t[bi, :M_VIEWS * T] = rr_c[perm].reshape(-1, 3, 3)
            C_t[bi, :M_VIEWS * T] = ccc_c[perm].reshape(-1, 3)

            rc_tg, cc_tg, tsc_tg, fl_tg, rr_tg, ccc_tg = train_meta_tgt_gpu[si]
            rows_t[bi, M_VIEWS * T:] = rc_tg[perm].reshape(-1)
            cols_t[bi, M_VIEWS * T:] = cc_tg[perm].reshape(-1)
            ts_t[bi, M_VIEWS * T:] = tsc_tg[perm].reshape(-1)
            if drop_uncond:
                flags_t[bi, M_VIEWS * T:] = FLAG_MOD | FLAG_ROPE | FLAG_NULL
                mask_b[bi, M_VIEWS * T:, :M_VIEWS * T] = False
            else:
                flags_t[bi, M_VIEWS * T:] = fl_tg[perm].reshape(-1)
            R_t[bi, M_VIEWS * T:] = rr_tg[perm].reshape(-1, 3, 3)
            C_t[bi, M_VIEWS * T:] = ccc_tg[perm].reshape(-1, 3)

        x1 = clean_feats.reshape(B, M_VIEWS * T, LATENT_DIM)
        ctx_in = ctx_in_feats.reshape(B, M_VIEWS * T, LATENT_DIM)
        x0 = torch.randn_like(x1)
        t_flow = torch.sigmoid(torch.randn(B, device=device))
        xt = (1.0 - t_flow.view(B, 1, 1)) * x0 + t_flow.view(B, 1, 1) * x1
        vel_target = x1 - x0
        feats_cat = torch.cat([ctx_in, xt], dim=1)

        def forward_loss():
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pred_v = model(feats_cat, t_flow, ts_t, rows_t, cols_t, flags_t, R_t, C_t, vidx_t, mask_b, use_ckpt=use_ckpt)[:, M_VIEWS * T:, :]
                loss_vel = F.mse_loss(pred_v.float(), vel_target.float())

                # Implied x1 decode for pixel, 3x3 SSIM, cross-patch grad, and masked invZ geometry loss
                x1_hat = xt.float() + (1.0 - t_flow.view(B, 1, 1)) * pred_v.float()
                dec_patches = F.linear(x1_hat.view(B, M_VIEWS, T, LATENT_DIM), codec.wdec, codec.bdec)
                pred_rgb, pred_iz = rgbinvz_from_patches(dec_patches, PATCH, GRID_H, GRID_W, H, W)
                wt = (t_flow ** 2).view(B, 1, 1, 1, 1)
                loss_rgb = (wt * (F.l1_loss(pred_rgb, gt_rgbs, reduction="none") + 0.5 * F.mse_loss(pred_rgb, gt_rgbs, reduction="none"))).mean()
                dx_p = pred_rgb[:, :, :, 1:, :] - pred_rgb[:, :, :, :-1, :]
                dx_g = gt_rgbs[:, :, :, 1:, :] - gt_rgbs[:, :, :, :-1, :]
                dy_p = pred_rgb[:, :, 1:, :, :] - pred_rgb[:, :, :-1, :, :]
                dy_g = gt_rgbs[:, :, 1:, :, :] - gt_rgbs[:, :, :-1, :, :]
                loss_grad = (wt * F.l1_loss(dx_p, dx_g, reduction="none")).mean() + (wt * F.l1_loss(dy_p, dy_g, reduction="none")).mean()
                loss_ssim = (wt.view(B, 1) * ssim3_loss(pred_rgb, gt_rgbs)).mean()
                iz_wt = wt.squeeze(-1) * (0.2 + 0.8 * (gt_izs > 0).float())
                loss_iz = (iz_wt * F.l1_loss(pred_iz, gt_izs, reduction="none")).mean()
                loss = loss_vel + 1.5 * loss_rgb + 1.0 * loss_grad + 0.35 * loss_ssim + 0.50 * loss_iz
            return loss, loss_vel, loss_rgb, loss_grad, loss_ssim, loss_iz

        opt.zero_grad(set_to_none=True)
        try:
            loss, loss_vel, loss_rgb, loss_grad, loss_ssim, loss_iz = forward_loss()
            scaler.scale(loss).backward()
        except torch.cuda.OutOfMemoryError:
            if use_ckpt:
                raise
            print("OOM without checkpointing; retrying with use_ckpt=True", flush=True)
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            use_ckpt = True
            loss, loss_vel, loss_rgb, loss_grad, loss_ssim, loss_iz = forward_loss()
            scaler.scale(loss).backward()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(EMA_DECAY).add_(p, alpha=1.0 - EMA_DECAY)

        last_loss = float(loss.item())
        if step % 250 == 0 or step == STEPS - 1:
            print(f"step {step:5d}/{STEPS} loss={last_loss:.5f} (vel={loss_vel.item():.4f} rgb={loss_rgb.item():.4f} grad={loss_grad.item():.4f} ssim={loss_ssim.item():.4f} iz={loss_iz.item():.4f}) elapsed={time.time()-t_train:.1f}s", flush=True)

    # Evaluate EMA on held-out val view 0 of all scenes using 2nd-order Heun CFG + Clean Context FlagMod=0
    ema_model.eval()
    HEUN_STEPS = 24
    CFG_SCALE = 2.5
    per_scene_psnr = {}
    rows_vis = []
    def eval_cfg_vel(latent_x, t_scalar, ctx_cat, off, ts_e, rows_e, cols_e, flags_e, R_e, C_e, vidx_e, bc_mask, flags_unc, unc_mask):
        t_val = torch.tensor([t_scalar], device=device, dtype=torch.float32)
        inp = torch.cat([ctx_cat, latent_x], dim=1)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            v_cond = ema_model(inp, t_val, ts_e, rows_e, cols_e, flags_e, R_e, C_e, vidx_e, bc_mask)[:, off:]
            v_unc = ema_model(
                latent_x, t_val,
                ts_e[:, off:], rows_e[:, off:], cols_e[:, off:], flags_unc,
                R_e[:, off:], C_e[:, off:], vidx_e[:, off:], unc_mask,
            )
        return v_unc.float() + CFG_SCALE * (v_cond.float() - v_unc.float())

    with torch.no_grad():
        for si, sc_name in enumerate(scene_names):
            n_tr = train_latents[si].shape[0]
            ref_idxs = [0, n_tr // 3, (2 * n_tr) // 3]
            n_tot = (len(ref_idxs) + 1) * T
            ts_e = torch.zeros((1, n_tot), device=device)
            rows_e = torch.zeros((1, n_tot), device=device)
            cols_e = torch.zeros((1, n_tot), device=device)
            flags_e = torch.zeros((1, n_tot), dtype=torch.int32, device=device)
            R_e = torch.zeros((1, n_tot, 3, 3), device=device)
            C_e = torch.zeros((1, n_tot, 3), device=device)
            vidx_e = torch.zeros((1, n_tot), dtype=torch.int64, device=device)

            ctx_feats = []
            for ci, vi in enumerate(ref_idxs):
                ctx_feats.append(train_latents[si][vi])
                rc, cc, tsc, fl, rr, ccc = train_meta_ctx[si][vi]
                off = ci * T
                rows_e[0, off:off + T] = torch.from_numpy(rc)
                cols_e[0, off:off + T] = torch.from_numpy(cc)
                ts_e[0, off:off + T] = torch.from_numpy(tsc)
                flags_e[0, off:off + T] = torch.from_numpy(fl)
                R_e[0, off:off + T] = torch.from_numpy(rr)
                C_e[0, off:off + T] = torch.from_numpy(ccc)
                vidx_e[0, off:off + T] = ci

            rc, cc, tsc, fl, rr, ccc = val_meta[si][0]
            off = len(ref_idxs) * T
            rows_e[0, off:off + T] = torch.from_numpy(rc)
            cols_e[0, off:off + T] = torch.from_numpy(cc)
            ts_e[0, off:off + T] = torch.from_numpy(tsc)
            flags_e[0, off:off + T] = torch.from_numpy(fl)
            R_e[0, off:off + T] = torch.from_numpy(rr)
            C_e[0, off:off + T] = torch.from_numpy(ccc)
            vidx_e[0, off:off + T] = len(ref_idxs)

            bc_mask = torch.ones((1, n_tot, n_tot), dtype=torch.bool, device=device)
            flags_unc = flags_e[:, off:off + T].clone()
            flags_unc[:] = FLAG_MOD | FLAG_ROPE | FLAG_NULL
            unc_mask = torch.ones((1, T, T), dtype=torch.bool, device=device)

            ctx_cat = torch.cat(ctx_feats, dim=0).unsqueeze(0)
            xt = torch.randn((1, T, LATENT_DIM), device=device)
            dt = 1.0 / HEUN_STEPS
            for s in range(HEUN_STEPS):
                t0_f = s * dt
                v1 = eval_cfg_vel(xt, t0_f, ctx_cat, off, ts_e, rows_e, cols_e, flags_e, R_e, C_e, vidx_e, bc_mask, flags_unc, unc_mask)
                if s < HEUN_STEPS - 1:
                    x_pred = xt + dt * v1
                    v2 = eval_cfg_vel(x_pred, min(1.0, (s + 1) * dt), ctx_cat, off, ts_e, rows_e, cols_e, flags_e, R_e, C_e, vidx_e, bc_mask, flags_unc, unc_mask)
                    xt = xt + 0.5 * dt * (v1 + v2)
                else:
                    xt = xt + dt * v1

            pred_rgb, pred_iz = rgbinvz_from_patches(codec.decode(xt[0]), PATCH, GRID_H, GRID_W, H, W)
            pred_rgb = pred_rgb.clamp(0.0, 1.0)
            pred_iz = pred_iz.clamp(0.0, 1.0)
            gt_rgb, _ = val_raw[si][0]
            psnr = -10.0 * math.log10(float(F.mse_loss(pred_rgb, gt_rgb).clamp(min=1e-10)))
            per_scene_psnr[sc_name] = psnr
            if len(rows_vis) < 6:
                ref1_rgb, _ = train_raw[si][ref_idxs[0]]
                ref2_rgb, _ = train_raw[si][ref_idxs[1]]
                rows_vis.append((sc_name, psnr, ref1_rgb.cpu().numpy(), ref2_rgb.cpu().numpy(), gt_rgb.cpu().numpy(), pred_rgb.cpu().numpy(), pred_iz.cpu().numpy()))

    print("v7-patch4 Held-out novel view PSNRs:", {k: round(v, 2) for k, v in per_scene_psnr.items()}, flush=True)
    mean_psnr = float(np.mean(list(per_scene_psnr.values())))

    # Exact CPU FP32 ParityCheck using EMA weights
    model_cpu = ema_model.float().cpu().eval()
    codec_cpu = codec.float().cpu().eval()
    with torch.no_grad():
        p_toks = 8
        p_feats = torch.randn(1, p_toks, LATENT_DIM) * 0.5
        rc0, cc0, tsc0, fl0, rr0, ccc0 = train_meta_tgt[0][0]
        p_ts = torch.from_numpy(tsc0[:p_toks]).unsqueeze(0)
        p_row = torch.from_numpy(rc0[:p_toks]).unsqueeze(0)
        p_col = torch.from_numpy(cc0[:p_toks]).unsqueeze(0)
        p_flg = torch.from_numpy(fl0[:p_toks]).unsqueeze(0)
        p_R = torch.from_numpy(rr0[:p_toks]).unsqueeze(0)
        p_C = torch.from_numpy(ccc0[:p_toks]).unsqueeze(0)
        p_v = torch.zeros((1, p_toks), dtype=torch.int64)
        p_m = torch.ones((1, p_toks, p_toks), dtype=torch.bool)
        p_out = model_cpu(p_feats, torch.tensor([0.35]), p_ts, p_row, p_col, p_flg, p_R, p_C, p_v, p_m)[0]

    tok_payload = []
    for i in range(p_toks):
        tok_payload.append({
            "features": p_feats[0, i].tolist(),
            "flags": int(fl0[i]),
            "timestampSec": float(tsc0[i]),
            "centeredRow": float(rc0[i]),
            "centeredCol": float(cc0[i]),
            "rayR": rr0[i].reshape(-1).tolist(),
            "rayC": ccc0[i].tolist(),
            "viewIdx": 0,
        })
    parity_payload = {"timestep": 0.35, "tokens": tok_payload, "expected": p_out.tolist(), "maxTol": 1e-3}

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / RAW_NAME
    metrics_path = out_dir / METRICS_NAME
    grid_path = out_dir / GRID_NAME
    done_path = out_dir / DONE_NAME
    error_path = out_dir / ERROR_NAME
    for marker in (done_path, error_path):
        if marker.exists():
            marker.unlink()

    export_eosmw1(str(raw_path), codec_cpu, model_cpu, DIT_CFG, PATCH, W, H, STEPS, last_loss, parity_payload)

    # Save eval visual grid
    from PIL import ImageDraw
    cell, pad, hdr = 128, 6, 20
    n_rows = len(rows_vis)
    grid = Image.new("RGB", (5 * cell + 6 * pad, n_rows * (cell + hdr) + (n_rows + 1) * pad), (14, 18, 28))
    draw = ImageDraw.Draw(grid)
    for r, (sc_name, psnr, r1, r2, gt, pr, dp) in enumerate(rows_vis):
        dp_norm = (dp - dp.min()) / max(float(dp.max() - dp.min()), 1e-6)
        dp_rgb = np.stack([dp_norm * 0.9 + 0.1, np.full_like(dp_norm, 0.3), 1.0 - dp_norm], axis=-1)
        panels = [
            (r1, f"{sc_name} ref1"),
            (r2, "ref2"),
            (gt, "GT heldout"),
            (pr, f"v7p4 pred ({psnr:.1f}dB)"),
            (dp_rgb, "pred invZ"),
        ]
        y = pad + r * (cell + hdr + pad)
        for c_i, (arr, label) in enumerate(panels):
            im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((cell, cell), Image.Resampling.NEAREST)
            x = pad + c_i * (cell + pad)
            draw.text((x + 2, y + 3), label, fill=(225, 236, 255))
            grid.paste(im, (x, y + hdr))
    grid.save(grid_path)

    metrics = {
        "device": gpu_name,
        "vram_gb": round(vram_gb, 2),
        "image_size": [W, H],
        "patch_size": PATCH,
        "scenes": scene_names,
        "total_train_views": sum(len(x) for x in train_patches),
        "config": DIT_CFG,
        "params": int(param_cnt),
        "steps": STEPS,
        "batch_size": B,
        "codec_psnr_db": codec_psnr,
        "final_loss": last_loss,
        "heldout_novel_psnrs_db": per_scene_psnr,
        "heldout_mean_psnr_db": mean_psnr,
        "elapsed_sec": time.time() - t0,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    import hashlib
    manifest = {
        "raw": {"file": RAW_NAME, "sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest()},
        "metrics": {"file": METRICS_NAME, "sha256": hashlib.sha256(metrics_path.read_bytes()).hexdigest()},
        "eval_grid": {"file": GRID_NAME, "sha256": hashlib.sha256(grid_path.read_bytes()).hexdigest()},
    }
    (out_dir / "manifest.sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    done_path.write_text("OK\n", encoding="utf-8")
    print("TRAINING_V7_PATCH4_COMPLETE", json.dumps(metrics), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        tb = traceback.format_exc()
        error_path = Path(OUT_DIR) / ERROR_NAME
        error_path.parent.mkdir(parents=True, exist_ok=True)
        error_path.write_text(tb, encoding="utf-8")
        print(tb, flush=True)
        raise
