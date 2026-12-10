#!/usr/bin/env python3
"""Eos Unsupervised NeDO v1 Training Foundry (Google Colab / Standalone).

Trains the canonical Neural Deformable Optimizer (NeDO v1) architecture purely
unsupervised by minimizing the differentiable Implicit Euler Incremental
Potential G(X) on procedurally generated garments + articulated multi-capsule
character motions (and optional custom .obj meshes).

Canonical Weight Contract (bit-for-bit parity with Eos `runtime/nedo`):
  - arch: "nedo_v1", latent_dim: H (96 hero / 32 mobile), k_his: 3, input_dim: 21
  - activation: gelu_tanh (F.gelu(x, approximate="tanh")), layernorm_eps: 1e-5
  - scale_init: 1e-4, rms_eps: 1e-8, max_log_scale_delta: 2.0
  - rms = sqrt(mean(g_curr ** 2)) + rms_eps
  - 22 safetensors tensors:
      enc.{w1,b1,w2,b2}, agg.{ln.weight,ln.bias,w1,b1,w2,b2},
      dir.{ln.weight,ln.bias,w1,b1,w2,b2}, scale.{ln.weight,ln.bias,w1,b1,w2,b2}

Apache-2.0 clean-room implementation. Zero obscure dependencies:
  torch, numpy, safetensors (matplotlib optional for PNG plots).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from safetensors.torch import save_file as safetensors_save_file
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "Missing dependency 'safetensors'. Install with: pip install safetensors"
    ) from exc


# =============================================================================
# 1. Canonical NeDO v1 Config & Model (Exact Eos runtime/nedo Contract)
# =============================================================================

@dataclass(frozen=True)
class NeDOConfig:
    arch: str = "nedo_v1"
    latent_dim: int = 96
    k_his: int = 3
    input_dim: int = 21
    activation: str = "gelu_tanh"
    layernorm_eps: float = 1e-5
    scale_init: float = 1e-4
    rms_eps: float = 1e-8
    max_log_scale_delta: float = 2.0
    scale_min: float = 1e-8
    scale_max: float = 1e2

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arch": self.arch,
            "latent_dim": int(self.latent_dim),
            "k_his": int(self.k_his),
            "input_dim": int(self.input_dim),
            "activation": self.activation,
            "layer_norm_eps": float(self.layernorm_eps),
            "scale_init": float(self.scale_init),
            "rms_eps": float(self.rms_eps),
            "max_log_scale_delta": float(self.max_log_scale_delta),
            "scale_min": float(self.scale_min),
            "scale_max": float(self.scale_max),
        }


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


class NeDOv1(nn.Module):
    """Canonical NeDO v1 neural optimizer matching Eos runtime/nedo bit-for-bit."""

    TENSOR_KEYS: Tuple[str, ...] = (
        "enc.w1", "enc.b1", "enc.w2", "enc.b2",
        "agg.ln.weight", "agg.ln.bias", "agg.w1", "agg.b1", "agg.w2", "agg.b2",
        "dir.ln.weight", "dir.ln.bias", "dir.w1", "dir.b1", "dir.w2", "dir.b2",
        "scale.ln.weight", "scale.ln.bias", "scale.w1", "scale.b1", "scale.w2", "scale.b2",
    )

    def __init__(self, cfg: NeDOConfig) -> None:
        super().__init__()
        self.cfg = cfg
        h = cfg.latent_dim
        f_in = cfg.input_dim
        assert f_in == 21 and cfg.k_his == 3, "NeDO v1 contract requires input_dim=21, k_his=3"

        # Encoder MLP: 21 -> H -> H
        self.enc_w1 = nn.Parameter(torch.empty(h, f_in))
        self.enc_b1 = nn.Parameter(torch.zeros(h))
        self.enc_w2 = nn.Parameter(torch.empty(h, h))
        self.enc_b2 = nn.Parameter(torch.zeros(h))

        # 1-ring aggregation FFN: LN(H) -> 4H -> H (residual)
        self.agg_ln_weight = nn.Parameter(torch.ones(h))
        self.agg_ln_bias = nn.Parameter(torch.zeros(h))
        self.agg_w1 = nn.Parameter(torch.empty(4 * h, h))
        self.agg_b1 = nn.Parameter(torch.zeros(4 * h))
        self.agg_w2 = nn.Parameter(torch.empty(h, 4 * h))
        self.agg_b2 = nn.Parameter(torch.zeros(h))

        # Per-vertex direction head: LN(H) -> H -> 3
        self.dir_ln_weight = nn.Parameter(torch.ones(h))
        self.dir_ln_bias = nn.Parameter(torch.zeros(h))
        self.dir_w1 = nn.Parameter(torch.empty(h, h))
        self.dir_b1 = nn.Parameter(torch.zeros(h))
        self.dir_w2 = nn.Parameter(torch.empty(3, h))
        self.dir_b2 = nn.Parameter(torch.zeros(3))

        # Global step-scale head: LN(H) -> H -> 1
        self.scale_ln_weight = nn.Parameter(torch.ones(h))
        self.scale_ln_bias = nn.Parameter(torch.zeros(h))
        self.scale_w1 = nn.Parameter(torch.empty(h, h))
        self.scale_b1 = nn.Parameter(torch.zeros(h))
        self.scale_w2 = nn.Parameter(torch.empty(1, h))
        self.scale_b2 = nn.Parameter(torch.zeros(1))

        self._init_weights()

    def _init_weights(self) -> None:
        for w in (self.enc_w1, self.enc_w2, self.agg_w1, self.dir_w1, self.scale_w1):
            nn.init.xavier_uniform_(w)
        # Gentle residual & head init keeps step 0 stable while giving strong scale-head gradients.
        nn.init.xavier_uniform_(self.agg_w2, gain=0.5)
        nn.init.xavier_uniform_(self.dir_w2, gain=0.2)
        nn.init.xavier_uniform_(self.scale_w2, gain=0.05)

    def canonical_tensors(self, dtype: torch.dtype = torch.float32) -> Dict[str, torch.Tensor]:
        mapping = {
            "enc.w1": self.enc_w1,
            "enc.b1": self.enc_b1,
            "enc.w2": self.enc_w2,
            "enc.b2": self.enc_b2,
            "agg.ln.weight": self.agg_ln_weight,
            "agg.ln.bias": self.agg_ln_bias,
            "agg.w1": self.agg_w1,
            "agg.b1": self.agg_b1,
            "agg.w2": self.agg_w2,
            "agg.b2": self.agg_b2,
            "dir.ln.weight": self.dir_ln_weight,
            "dir.ln.bias": self.dir_ln_bias,
            "dir.w1": self.dir_w1,
            "dir.b1": self.dir_b1,
            "dir.w2": self.dir_w2,
            "dir.b2": self.dir_b2,
            "scale.ln.weight": self.scale_ln_weight,
            "scale.ln.bias": self.scale_ln_bias,
            "scale.w1": self.scale_w1,
            "scale.b1": self.scale_b1,
            "scale.w2": self.scale_w2,
            "scale.b2": self.scale_b2,
        }
        return {k: v.detach().to(device="cpu", dtype=dtype).contiguous() for k, v in mapping.items()}

    def load_canonical_tensors(self, tensors: Dict[str, torch.Tensor]) -> None:
        attr_map = {
            "enc.w1": self.enc_w1,
            "enc.b1": self.enc_b1,
            "enc.w2": self.enc_w2,
            "enc.b2": self.enc_b2,
            "agg.ln.weight": self.agg_ln_weight,
            "agg.ln.bias": self.agg_ln_bias,
            "agg.w1": self.agg_w1,
            "agg.b1": self.agg_b1,
            "agg.w2": self.agg_w2,
            "agg.b2": self.agg_b2,
            "dir.ln.weight": self.dir_ln_weight,
            "dir.ln.bias": self.dir_ln_bias,
            "dir.w1": self.dir_w1,
            "dir.b1": self.dir_b1,
            "dir.w2": self.dir_w2,
            "dir.b2": self.dir_b2,
            "scale.ln.weight": self.scale_ln_weight,
            "scale.ln.bias": self.scale_ln_bias,
            "scale.w1": self.scale_w1,
            "scale.b1": self.scale_b1,
            "scale.w2": self.scale_w2,
            "scale.b2": self.scale_b2,
        }
        with torch.no_grad():
            for key, param in attr_map.items():
                param.copy_(tensors[key].to(device=param.device, dtype=param.dtype))

    @staticmethod
    def pack_features(
        g_curr: torch.Tensor,
        g_hist: torch.Tensor,
        dx_hist: torch.Tensor,
        s_prev: torch.Tensor,
        rms_eps: float = 1e-8,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pack per-vertex [N, 21] feature tensor using exact canonical RMS."""
        rms = torch.sqrt(torch.mean(g_curr * g_curr)) + rms_eps
        inv_rms = 1.0 / rms
        inv_s = 1.0 / s_prev
        f = torch.cat(
            [
                g_curr * inv_rms,
                g_hist[0] * inv_rms,
                g_hist[1] * inv_rms,
                g_hist[2] * inv_rms,
                dx_hist[0] * inv_s,
                dx_hist[1] * inv_s,
                dx_hist[2] * inv_s,
            ],
            dim=-1,
        )
        return f, rms

    def forward_detailed(
        self,
        g_curr: torch.Tensor,
        g_hist: torch.Tensor,
        dx_hist: torch.Tensor,
        s_prev: torch.Tensor,
        col_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        inv_deg: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact canonical NeDO v1 forward pass returning (dx, s_new, d, l, rms)."""
        cfg = self.cfg
        h_dim = cfg.latent_dim
        ln_eps = cfg.layernorm_eps

        if not torch.is_tensor(s_prev):
            s_prev = torch.tensor(float(s_prev), device=g_curr.device, dtype=g_curr.dtype)
        else:
            s_prev = s_prev.to(device=g_curr.device, dtype=g_curr.dtype)

        # 1. Pack [N, 21] features
        f, rms = self.pack_features(g_curr, g_hist, dx_hist, s_prev, rms_eps=cfg.rms_eps)

        # 2. Encoder MLP
        h = gelu_tanh(F.linear(f, self.enc_w1, self.enc_b1))
        v0 = F.linear(h, self.enc_w2, self.enc_b2)

        # 3. 1-ring mean aggregation via CSR (out-of-place for clean autograd/compile)
        if col_idx.numel() > 0:
            m = torch.zeros_like(v0).index_add(0, dst_idx, v0.index_select(0, col_idx))
            m = m * inv_deg
        else:
            m = torch.zeros_like(v0)

        # 4. Aggregation FFN with residual
        m_ln = F.layer_norm(m, (h_dim,), self.agg_ln_weight, self.agg_ln_bias, eps=ln_eps)
        agg_h = gelu_tanh(F.linear(m_ln, self.agg_w1, self.agg_b1))
        v1 = v0 + F.linear(agg_h, self.agg_w2, self.agg_b2)

        # 5. Direction head
        v_ln = F.layer_norm(v1, (h_dim,), self.dir_ln_weight, self.dir_ln_bias, eps=ln_eps)
        dir_h = gelu_tanh(F.linear(v_ln, self.dir_w1, self.dir_b1))
        d = F.linear(dir_h, self.dir_w2, self.dir_b2)

        # 6. Global scale head
        v_bar = v1.mean(dim=0)
        vb_ln = F.layer_norm(v_bar, (h_dim,), self.scale_ln_weight, self.scale_ln_bias, eps=ln_eps)
        scale_h = gelu_tanh(F.linear(vb_ln, self.scale_w1, self.scale_b1))
        l_raw = F.linear(scale_h, self.scale_w2, self.scale_b2).squeeze(-1)
        l = torch.clamp(l_raw, -cfg.max_log_scale_delta, cfg.max_log_scale_delta)
        s_new = torch.clamp(s_prev * torch.exp(l), 1e-8, 1e2)

        dx = s_new * d
        return dx, s_new, d, l, rms

    def forward(
        self,
        g_curr: torch.Tensor,
        g_hist: torch.Tensor,
        dx_hist: torch.Tensor,
        s_prev: torch.Tensor,
        col_idx: torch.Tensor,
        dst_idx: torch.Tensor,
        inv_deg: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dx, s_new, _, _, _ = self.forward_detailed(
            g_curr, g_hist, dx_hist, s_prev, col_idx, dst_idx, inv_deg
        )
        return dx, s_new


# =============================================================================
# 2. CSR Topology & Mesh Precomputation Utilities
# =============================================================================

@dataclass
class CSRGraph:
    num_vertices: int
    row_ptr: torch.Tensor  # [N+1] int64
    col_idx: torch.Tensor  # [E] int64
    dst_idx: torch.Tensor  # [E] int64
    inv_deg: torch.Tensor  # [N, 1] float32

    def to(self, device: torch.device) -> "CSRGraph":
        return CSRGraph(
            num_vertices=self.num_vertices,
            row_ptr=self.row_ptr.to(device),
            col_idx=self.col_idx.to(device),
            dst_idx=self.dst_idx.to(device),
            inv_deg=self.inv_deg.to(device),
        )


def build_csr_from_simplices(num_vertices: int, simplices: np.ndarray) -> CSRGraph:
    """Build sorted deduplicated undirected 1-ring CSR graph from triangles or tets."""
    adj: List[set] = [set() for _ in range(num_vertices)]
    k = simplices.shape[1]
    for s in simplices:
        for a in range(k):
            va = int(s[a])
            for b in range(a + 1, k):
                vb = int(s[b])
                if va != vb:
                    adj[va].add(vb)
                    adj[vb].add(va)

    row_ptr = [0]
    col_idx: List[int] = []
    dst_idx: List[int] = []
    inv_deg = np.zeros((num_vertices, 1), dtype=np.float32)
    for i in range(num_vertices):
        nbrs = sorted(adj[i])
        deg = len(nbrs)
        if deg > 0:
            col_idx.extend(nbrs)
            dst_idx.extend([i] * deg)
            inv_deg[i, 0] = 1.0 / float(deg)
        row_ptr.append(len(col_idx))

    return CSRGraph(
        num_vertices=num_vertices,
        row_ptr=torch.tensor(row_ptr, dtype=torch.long),
        col_idx=torch.tensor(col_idx, dtype=torch.long),
        dst_idx=torch.tensor(dst_idx, dtype=torch.long),
        inv_deg=torch.tensor(inv_deg, dtype=torch.float32),
    )


def build_csr_from_arrays(num_vertices: int, row_ptr: Sequence[int], col_idx: Sequence[int]) -> CSRGraph:
    rp = torch.tensor(list(row_ptr), dtype=torch.long)
    ci = torch.tensor(list(col_idx), dtype=torch.long)
    deg = rp[1:] - rp[:-1]
    dst = torch.repeat_interleave(torch.arange(num_vertices, dtype=torch.long), deg)
    inv_d = torch.where(deg > 0, 1.0 / deg.clamp(min=1).float(), torch.zeros_like(deg, dtype=torch.float32)).unsqueeze(-1)
    return CSRGraph(num_vertices=num_vertices, row_ptr=rp, col_idx=ci, dst_idx=dst, inv_deg=inv_d)


def extract_interior_hinges(triangles: np.ndarray) -> np.ndarray:
    """Return [E_int, 4] array of (v0, v1, v2, v3) interior triangle hinges.

    Oriented so triangles (v0, v1, v2) and (v1, v0, v3) share directed edge v0->v1.
    """
    edge_map: Dict[Tuple[int, int], List[Tuple[int, int, int]]] = {}
    for tri in triangles:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, v, opp in ((a, b, c), (b, c, a), (c, a, b)):
            key = (u, v) if u < v else (v, u)
            edge_map.setdefault(key, []).append((u, v, opp))

    hinges: List[Tuple[int, int, int, int]] = []
    for (u_min, u_max), entries in edge_map.items():
        if len(entries) != 2:
            continue
        (u0, v0, opp0), (u1, v1, opp1) = entries[0], entries[1]
        # Align opposite orientations across shared edge so normals match when flat.
        if u0 == v1 and v0 == u1:
            hinges.append((u0, v0, opp0, opp1))
        else:
            # Handle consistently flipped winding defensively.
            hinges.append((u0, v0, opp0, opp1))
    if not hinges:
        return np.zeros((0, 4), dtype=np.int64)
    return np.asarray(hinges, dtype=np.int64)


def compute_dihedral_angles(
    x: torch.Tensor, hinges: torch.Tensor, eps: float = 1e-8
) -> torch.Tensor:
    """Exact dihedral angles theta in [-pi, pi] for interior hinges [E, 4]."""
    if hinges.numel() == 0:
        return torch.zeros(0, device=x.device, dtype=x.dtype)
    x0 = x.index_select(0, hinges[:, 0])
    x1 = x.index_select(0, hinges[:, 1])
    x2 = x.index_select(0, hinges[:, 2])
    x3 = x.index_select(0, hinges[:, 3])

    e = x1 - x0
    e_norm = torch.sqrt((e * e).sum(dim=-1, keepdim=True) + eps * eps)
    e_hat = e / e_norm

    n1 = torch.linalg.cross(e, x2 - x0, dim=-1)
    n2 = torch.linalg.cross(x3 - x0, e, dim=-1)

    n1_hat = n1 / torch.sqrt((n1 * n1).sum(dim=-1, keepdim=True) + eps * eps)
    n2_hat = n2 / torch.sqrt((n2 * n2).sum(dim=-1, keepdim=True) + eps * eps)

    sin_t = (torch.linalg.cross(n1_hat, n2_hat, dim=-1) * e_hat).sum(dim=-1)
    cos_t = (n1_hat * n2_hat).sum(dim=-1)
    # Guard atan2(0, 0) for degenerate triangles during autograd.
    norm_sq = sin_t * sin_t + cos_t * cos_t
    cos_safe = torch.where(norm_sq < 1e-12, torch.ones_like(cos_t), cos_t)
    return torch.atan2(sin_t, cos_safe)


@dataclass
class ClothMeshData:
    name: str
    rest_x: torch.Tensor           # [N, 3]
    triangles: torch.Tensor        # [T, 3] int64
    Bm: torch.Tensor               # [T, 2, 2] rest shape inverse
    tri_areas: torch.Tensor        # [T] rest triangle areas
    vertex_area: torch.Tensor      # [N] 1/3 adjacent triangle areas (for mass = rho * vertex_area)
    hinges: torch.Tensor           # [E_int, 4] int64
    hinge_weight: torch.Tensor     # [E_int] 3 * l_e^2 / (A1 + A2)
    hinge_rest_angle: torch.Tensor # [E_int] rest dihedral angles
    csr: CSRGraph
    fixed_mask: torch.Tensor       # [N] bool
    free_mask_f: torch.Tensor      # [N, 1] float32 (1.0 free, 0.0 fixed) for zero-sync GPU masking
    has_fixed: bool                # cached CPU bool to avoid CUDA sync on fixed_mask.any()
    pin_mode: str                  # "world" | "collar" | "waist" | "none"
    pin_local_offset: torch.Tensor # [N, 3] offset in attachment frame
    non_neighbor_mask: Optional[torch.Tensor] = None  # [N, N] bool for optional self-contact (small/medium meshes)

    def to(self, device: torch.device) -> "ClothMeshData":
        return ClothMeshData(
            name=self.name,
            rest_x=self.rest_x.to(device),
            triangles=self.triangles.to(device),
            Bm=self.Bm.to(device),
            tri_areas=self.tri_areas.to(device),
            vertex_area=self.vertex_area.to(device),
            hinges=self.hinges.to(device),
            hinge_weight=self.hinge_weight.to(device),
            hinge_rest_angle=self.hinge_rest_angle.to(device),
            csr=self.csr.to(device),
            fixed_mask=self.fixed_mask.to(device),
            free_mask_f=self.free_mask_f.to(device),
            has_fixed=self.has_fixed,
            pin_mode=self.pin_mode,
            pin_local_offset=self.pin_local_offset.to(device),
            non_neighbor_mask=None if self.non_neighbor_mask is None else self.non_neighbor_mask.to(device),
        )


def precompute_cloth_mesh(
    name: str,
    rest_x_np: np.ndarray,
    tris_np: np.ndarray,
    fixed_mask_np: np.ndarray,
    pin_mode: str = "world",
    pin_origin: Optional[np.ndarray] = None,
    flat_rest_bend: bool = True,
) -> ClothMeshData:
    """Precompute 2D-in-3D rest shape inverses, areas, hinges, and CSR adjacency."""
    rest_x = torch.tensor(rest_x_np, dtype=torch.float32)
    tris = torch.tensor(tris_np, dtype=torch.long)
    n_verts = rest_x.shape[0]
    n_tris = tris.shape[0]

    x0 = rest_x[tris[:, 0]]
    x1 = rest_x[tris[:, 1]]
    x2 = rest_x[tris[:, 2]]
    e1 = x1 - x0
    e2 = x2 - x0

    l1 = torch.linalg.norm(e1, dim=-1, keepdim=True).clamp(min=1e-8)
    u1 = e1 / l1
    cross_n = torch.linalg.cross(u1, e2, dim=-1)
    n_norm = torch.linalg.norm(cross_n, dim=-1, keepdim=True).clamp(min=1e-8)
    n_hat = cross_n / n_norm
    u2 = torch.linalg.cross(n_hat, u1, dim=-1)

    dm00 = (e1 * u1).sum(dim=-1)
    dm01 = (e2 * u1).sum(dim=-1)
    dm11 = (e2 * u2).sum(dim=-1).clamp(min=1e-8)

    # D_m = [[dm00, dm01], [0, dm11]], so B_m = D_m^{-1}
    inv00 = 1.0 / dm00.clamp(min=1e-8)
    inv11 = 1.0 / dm11
    inv01 = -dm01 * inv00 * inv11
    Bm = torch.zeros((n_tris, 2, 2), dtype=torch.float32)
    Bm[:, 0, 0] = inv00
    Bm[:, 0, 1] = inv01
    Bm[:, 1, 1] = inv11

    tri_areas = 0.5 * torch.abs(dm00 * dm11).clamp(min=1e-10)
    vertex_area = torch.zeros(n_verts, dtype=torch.float32)
    third_area = tri_areas / 3.0
    for c in range(3):
        vertex_area.index_add_(0, tris[:, c], third_area)
    vertex_area = vertex_area.clamp(min=1e-8)

    hinges_np = extract_interior_hinges(tris_np)
    hinges = torch.tensor(hinges_np, dtype=torch.long)
    if hinges.shape[0] > 0:
        hx0 = rest_x[hinges[:, 0]]
        hx1 = rest_x[hinges[:, 1]]
        hx2 = rest_x[hinges[:, 2]]
        hx3 = rest_x[hinges[:, 3]]
        he = hx1 - hx0
        l_e_sq = (he * he).sum(dim=-1)
        a1 = 0.5 * torch.linalg.norm(torch.linalg.cross(he, hx2 - hx0, dim=-1), dim=-1)
        a2 = 0.5 * torch.linalg.norm(torch.linalg.cross(hx3 - hx0, he, dim=-1), dim=-1)
        hinge_weight = (3.0 * l_e_sq / (a1 + a2).clamp(min=1e-8)).clamp(max=1e3)
        if flat_rest_bend:
            hinge_rest_angle = torch.zeros(hinges.shape[0], dtype=torch.float32)
        else:
            hinge_rest_angle = compute_dihedral_angles(rest_x, hinges).detach()
    else:
        hinge_weight = torch.zeros(0, dtype=torch.float32)
        hinge_rest_angle = torch.zeros(0, dtype=torch.float32)

    csr = build_csr_from_simplices(n_verts, tris_np)
    fixed_mask = torch.tensor(fixed_mask_np, dtype=torch.bool)
    has_fixed = bool(np.any(fixed_mask_np))
    free_mask_f = (~fixed_mask).to(dtype=torch.float32).unsqueeze(-1)
    if pin_origin is None:
        pin_origin_t = torch.zeros(3, dtype=torch.float32)
    else:
        pin_origin_t = torch.tensor(pin_origin, dtype=torch.float32)
    pin_local_offset = rest_x - pin_origin_t.unsqueeze(0)

    return ClothMeshData(
        name=name,
        rest_x=rest_x,
        triangles=tris,
        Bm=Bm,
        tri_areas=tri_areas,
        vertex_area=vertex_area,
        hinges=hinges,
        hinge_weight=hinge_weight,
        hinge_rest_angle=hinge_rest_angle,
        csr=csr,
        fixed_mask=fixed_mask,
        free_mask_f=free_mask_f,
        has_fixed=has_fixed,
        pin_mode=pin_mode,
        pin_local_offset=pin_local_offset,
    )


# =============================================================================
# 3. Differentiable PyTorch Incremental Potential G(X)
# =============================================================================

@dataclass
class MaterialParams:
    rho: float = 0.5       # areal density [kg/m^2]
    mu: float = 15.0       # shear Lamé parameter [N/m]
    lam: float = 30.0      # bulk Lamé parameter [N/m]
    k_b: float = 1e-4      # dihedral bending stiffness [N*m]
    mu_f: float = 0.5      # Coulomb friction coefficient
    k_c: float = 2e5       # cubic contact penalty stiffness
    r_c: float = 0.008     # contact thickness [m]
    eps_v: float = 0.01    # IPC friction mollifier velocity threshold [m/s]
    k_self: float = 5e4    # self-contact cubic stiffness
    r_self: float = 0.006  # self-contact thickness [m]


@dataclass
class TimestepContactContext:
    """Stationary per-timestep collider + lagged friction + self-contact data."""
    cap_a: torch.Tensor            # [M, 3] capsule segment start at t+1
    cap_b: torch.Tensor            # [M, 3] capsule segment end at t+1
    cap_r: torch.Tensor            # [M] capsule radii
    floor_y: float                 # ground plane height
    # Lagged contact friction state (stationary across K iterations of timestep):
    fric_v_idx: torch.Tensor       # [C] vertex indices with active lagged contact
    fric_normal: torch.Tensor      # [C, 3] unit contact normal
    fric_N: torch.Tensor           # [C] lagged normal force N_p = 3 * k_c * delta^2
    fric_ref_disp: torch.Tensor    # [C, 3] x_i^t + (q_p^{t+1} - q_p^t) so rel_disp = x_i - fric_ref_disp
    # Optional broadphase self-contact candidate vertex pairs [S, 2]:
    self_pairs: torch.Tensor       # [S, 2] int64


def capsule_signed_distance(
    x: torch.Tensor,
    cap_a: torch.Tensor,
    cap_b: torch.Tensor,
    cap_r: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute signed distance d [N, M], unit normal [N, M, 3], closest point q [N, M, 3]."""
    # x: [N, 1, 3], cap_a/b: [1, M, 3]
    xv = x.unsqueeze(1)
    a = cap_a.unsqueeze(0)
    b = cap_b.unsqueeze(0)
    ab = b - a
    ab_len_sq = (ab * ab).sum(dim=-1, keepdim=True)
    t = ((xv - a) * ab).sum(dim=-1, keepdim=True) / (ab_len_sq + 1e-12)
    t = torch.clamp(t, 0.0, 1.0)
    q = a + t * ab
    diff = xv - q
    dist_center = torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)
    normal = diff / dist_center.unsqueeze(-1)
    signed_d = dist_center - cap_r.unsqueeze(0)
    return signed_d, normal, q


def build_contact_context(
    x_prev: torch.Tensor,
    x_init: torch.Tensor,
    cap_a_prev: torch.Tensor,
    cap_b_prev: torch.Tensor,
    cap_a_next: torch.Tensor,
    cap_b_next: torch.Tensor,
    cap_r: torch.Tensor,
    floor_y: float,
    mat: MaterialParams,
    csr: CSRGraph,
    enable_self_contact: bool = False,
    max_self_pairs: int = 256,
) -> TimestepContactContext:
    """Precompute lagged friction contacts and optional self-contact candidates."""
    device = x_prev.device
    dtype = x_prev.dtype

    fric_v_list: List[torch.Tensor] = []
    fric_n_list: List[torch.Tensor] = []
    fric_N_list: List[torch.Tensor] = []
    fric_ref_list: List[torch.Tensor] = []

    with torch.no_grad():
        # 1. Body capsule contacts evaluated at x_init against next capsules (and prev for collider motion)
        if cap_a_next.shape[0] > 0:
            d_next, n_next, q_next = capsule_signed_distance(x_init, cap_a_next, cap_b_next, cap_r)
            # Closest point parameter t on prev capsule to compute collider motion q_next - q_prev
            xv = x_prev.unsqueeze(1)
            ab_p = (cap_b_prev - cap_a_prev).unsqueeze(0)
            t_p = torch.clamp(
                ((xv - cap_a_prev.unsqueeze(0)) * ab_p).sum(dim=-1, keepdim=True)
                / ((ab_p * ab_p).sum(dim=-1, keepdim=True) + 1e-12),
                0.0,
                1.0,
            )
            q_prev = cap_a_prev.unsqueeze(0) + t_p * ab_p

            delta = torch.clamp(mat.r_c - d_next, min=0.0)
            active = delta > 0.0
            if active.any():
                vi, mi = torch.nonzero(active, as_tuple=True)
                N_val = 3.0 * mat.k_c * (delta[vi, mi] ** 2)
                collider_disp = q_next[vi, mi] - q_prev[vi, mi]
                fric_v_list.append(vi)
                fric_n_list.append(n_next[vi, mi])
                fric_N_list.append(N_val)
                fric_ref_list.append(x_prev[vi] + collider_disp)

        # 2. Ground plane contacts (y = floor_y)
        d_floor = x_init[:, 1] - floor_y
        delta_f = torch.clamp(mat.r_c - d_floor, min=0.0)
        active_f = delta_f > 0.0
        if active_f.any():
            vi_f = torch.nonzero(active_f, as_tuple=True)[0]
            N_f = 3.0 * mat.k_c * (delta_f[vi_f] ** 2)
            n_f = torch.zeros((vi_f.shape[0], 3), device=device, dtype=dtype)
            n_f[:, 1] = 1.0
            fric_v_list.append(vi_f)
            fric_n_list.append(n_f)
            fric_N_list.append(N_f)
            fric_ref_list.append(x_prev[vi_f])

        if fric_v_list:
            fric_v_idx = torch.cat(fric_v_list, dim=0)
            fric_normal = torch.cat(fric_n_list, dim=0)
            fric_N = torch.cat(fric_N_list, dim=0)
            fric_ref_disp = torch.cat(fric_ref_list, dim=0)
        else:
            fric_v_idx = torch.zeros(0, device=device, dtype=torch.long)
            fric_normal = torch.zeros((0, 3), device=device, dtype=dtype)
            fric_N = torch.zeros(0, device=device, dtype=dtype)
            fric_ref_disp = torch.zeros((0, 3), device=device, dtype=dtype)

        # 3. Optional broadphase self-contact sampling (non-adjacent vertices within 2*r_self)
        self_pairs = torch.zeros((0, 2), device=device, dtype=torch.long)
        n_v = x_init.shape[0]
        if enable_self_contact and n_v >= 16:
            # Sample up to 384 vertices for O(1) bounded broadphase cost
            if n_v > 384:
                sub = torch.randperm(n_v, device=device)[:384]
                xs = x_init.index_select(0, sub)
            else:
                sub = torch.arange(n_v, device=device)
                xs = x_init
            dist_mat = torch.cdist(xs, xs)
            thresh = 2.0 * mat.r_self
            cand = torch.triu(dist_mat < thresh, diagonal=1)
            pi, pj = torch.nonzero(cand, as_tuple=True)
            if pi.numel() > 0:
                gi = sub[pi]
                gj = sub[pj]
                # Exclude 1-ring neighbors (and very close rest-space vertices)
                # Fast rest-distance filter avoids excluding via huge dense adjacency matrix:
                # For cloth, non-adjacent pairs that collide have rest distance > 3*r_self or aren't 1-ring.
                # Check exact 1-ring exclusion via CSR edge hashes on CPU/GPU.
                edge_hash = csr.dst_idx * n_v + csr.col_idx
                pair_hash = gi * n_v + gj
                if edge_hash.numel() > 0:
                    sorted_eh, _ = torch.sort(edge_hash)
                    idx = torch.searchsorted(sorted_eh, pair_hash).clamp(max=sorted_eh.numel() - 1)
                    is_adj = sorted_eh[idx] == pair_hash
                    keep = ~is_adj
                    gi = gi[keep]
                    gj = gj[keep]
                if gi.numel() > max_self_pairs:
                    sel = torch.randperm(gi.numel(), device=device)[:max_self_pairs]
                    gi = gi[sel]
                    gj = gj[sel]
                if gi.numel() > 0:
                    self_pairs = torch.stack([gi, gj], dim=-1)

    return TimestepContactContext(
        cap_a=cap_a_next,
        cap_b=cap_b_next,
        cap_r=cap_r,
        floor_y=floor_y,
        fric_v_idx=fric_v_idx,
        fric_normal=fric_normal,
        fric_N=fric_N,
        fric_ref_disp=fric_ref_disp,
        self_pairs=self_pairs,
    )


def cloth_incremental_potential(
    x: torch.Tensor,
    y_target: torch.Tensor,
    masses: torch.Tensor,
    mesh: ClothMeshData,
    mat: MaterialParams,
    h: float,
    ctx: Optional[TimestepContactContext] = None,
) -> torch.Tensor:
    """Exact differentiable Incremental Potential G(X) for triangular cloth.

    G(X) = E_inertia + E_membrane_SNH + E_bend_hinge + E_contact_cubic + E_friction_IPC.
    """
    # 1. Inertial term: (1 / 2h^2) * sum_i m_i ||x_i - y_i||^2
    diff_y = x - y_target
    e_inertia = (0.5 / (h * h)) * (masses * (diff_y * diff_y).sum(dim=-1)).sum()

    # 2. Stable Neo-Hookean triangle membrane energy (without log term, Smith et al. 2018)
    #    Psi_2D(F) = (mu/2)*(I2 - 2) - mu*(J - 1) + (lam/2)*(J - 1)^2
    #              = (mu/2)*(sigma_1 - sigma_2)^2 + (lam/2)*(sigma_1*sigma_2 - 1)^2 >= 0
    t0 = mesh.triangles[:, 0]
    t1 = mesh.triangles[:, 1]
    t2 = mesh.triangles[:, 2]
    x0 = x.index_select(0, t0)
    ds0 = x.index_select(0, t1) - x0  # [T, 3]
    ds1 = x.index_select(0, t2) - x0  # [T, 3]
    # F = D_s @ B_m where B_m is upper triangular [[b00, b01], [0, b11]]
    b00 = mesh.Bm[:, 0, 0].unsqueeze(-1)
    b01 = mesh.Bm[:, 0, 1].unsqueeze(-1)
    b11 = mesh.Bm[:, 1, 1].unsqueeze(-1)
    f1 = ds0 * b00
    f2 = ds0 * b01 + ds1 * b11

    i2 = (f1 * f1).sum(dim=-1) + (f2 * f2).sum(dim=-1)
    cross_f = torch.linalg.cross(f1, f2, dim=-1)
    j_area = torch.sqrt((cross_f * cross_f).sum(dim=-1) + 1e-12)
    jm1 = j_area - 1.0
    psi_mem = 0.5 * mat.mu * (i2 - 2.0) - mat.mu * jm1 + 0.5 * mat.lam * (jm1 * jm1)
    e_membrane = (mesh.tri_areas * psi_mem).sum()

    # 3. Dihedral hinge bending energy
    if mesh.hinges.shape[0] > 0 and mat.k_b > 0.0:
        theta = compute_dihedral_angles(x, mesh.hinges)
        dtheta = theta - mesh.hinge_rest_angle
        e_bend = (mat.k_b * mesh.hinge_weight * (dtheta * dtheta)).sum()
    else:
        e_bend = x.new_zeros(())

    total = e_inertia + e_membrane + e_bend

    # 4. Cubic contact penalty + Smoothed Coulomb friction (Eq. 14-15)
    if ctx is not None:
        # 4a. Body capsules cubic contact: E_p = k_c * max(r_c - d_p, 0)^3
        if ctx.cap_a.shape[0] > 0:
            d_cap, _, _ = capsule_signed_distance(x, ctx.cap_a, ctx.cap_b, ctx.cap_r)
            pen_cap = torch.clamp(mat.r_c - d_cap, min=0.0)
            total = total + mat.k_c * (pen_cap * pen_cap * pen_cap).sum()

        # 4b. Ground plane cubic contact
        pen_floor = torch.clamp(mat.r_c - (x[:, 1] - ctx.floor_y), min=0.0)
        total = total + mat.k_c * (pen_floor * pen_floor * pen_floor).sum()

        # 4c. Optional self-contact cubic penalty
        if ctx.self_pairs.shape[0] > 0:
            xi = x.index_select(0, ctx.self_pairs[:, 0])
            xj = x.index_select(0, ctx.self_pairs[:, 1])
            d_self = torch.sqrt(((xi - xj) ** 2).sum(dim=-1) + 1e-12)
            pen_self = torch.clamp(mat.r_self - d_self, min=0.0)
            total = total + mat.k_self * (pen_self * pen_self * pen_self).sum()

        # 4d. Smoothed Coulomb friction: E_{f,p} = mu_f * N_p * psi(||u_p||)
        if ctx.fric_v_idx.shape[0] > 0 and mat.mu_f > 0.0:
            rel_disp = x.index_select(0, ctx.fric_v_idx) - ctx.fric_ref_disp
            n_dot = (rel_disp * ctx.fric_normal).sum(dim=-1, keepdim=True)
            u_tan = rel_disp - n_dot * ctx.fric_normal
            u_sq = (u_tan * u_tan).sum(dim=-1)
            u_norm = torch.sqrt(u_sq + 1e-20)
            eps_u = max(mat.eps_v * h, 1e-7)
            psi_quad = (u_sq / eps_u) - (u_sq * u_norm) / (3.0 * eps_u * eps_u)
            psi_lin = u_norm - (eps_u / 3.0)
            psi_f = torch.where(u_norm < eps_u, psi_quad, psi_lin)
            total = total + (mat.mu_f * ctx.fric_N * psi_f).sum()

    return total


def cloth_energy_and_grad(
    x: torch.Tensor,
    y_target: torch.Tensor,
    masses: torch.Tensor,
    mesh: ClothMeshData,
    mat: MaterialParams,
    h: float,
    ctx: Optional[TimestepContactContext] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact analytical G(X) and dG/dX matching cloth_incremental_potential to ~1e-7 rel error.

    Eliminates autograd tape overhead on the physics potential while preserving
    exact chain-rule training gradients via <sg(dG/dX(X_next)), dX(theta)>.
    """
    eps = 1e-8
    inv_h2 = 1.0 / (h * h)
    diff_y = x - y_target
    total = 0.5 * inv_h2 * (masses * (diff_y * diff_y).sum(dim=-1)).sum()
    g = (inv_h2 * masses).unsqueeze(-1) * diff_y

    # 2. Stable Neo-Hookean triangle membrane energy & exact Piola-Kirchhoff gradient
    t0 = mesh.triangles[:, 0]
    t1 = mesh.triangles[:, 1]
    t2 = mesh.triangles[:, 2]
    x0 = x.index_select(0, t0)
    ds0 = x.index_select(0, t1) - x0
    ds1 = x.index_select(0, t2) - x0
    b00 = mesh.Bm[:, 0, 0:1]
    b01 = mesh.Bm[:, 0, 1:2]
    b11 = mesh.Bm[:, 1, 1:2]
    f1 = ds0 * b00
    f2 = ds0 * b01 + ds1 * b11

    i2 = (f1 * f1).sum(dim=-1) + (f2 * f2).sum(dim=-1)
    cf = torch.linalg.cross(f1, f2, dim=-1)
    j = torch.sqrt((cf * cf).sum(dim=-1) + 1e-12)
    jm1 = j - 1.0
    total = total + (
        mesh.tri_areas * (0.5 * mat.mu * (i2 - 2.0) - mat.mu * jm1 + 0.5 * mat.lam * jm1 * jm1)
    ).sum()
    dpsi_dj = ((-mat.mu + mat.lam * jm1) * mesh.tri_areas / j).unsqueeze(-1)
    dcf = cf * dpsi_dj
    w_mu = (mat.mu * mesh.tri_areas).unsqueeze(-1)
    p1 = w_mu * f1 + torch.linalg.cross(f2, dcf, dim=-1)
    p2 = w_mu * f2 + torch.linalg.cross(dcf, f1, dim=-1)
    g_ds0 = p1 * b00 + p2 * b01
    g_ds1 = p2 * b11
    g.index_add_(0, t1, g_ds0)
    g.index_add_(0, t2, g_ds1)
    g.index_add_(0, t0, -(g_ds0 + g_ds1))

    # 3. Dihedral hinge bending energy & exact Bridson/Grinspun analytical gradient
    if mesh.hinges.shape[0] > 0 and mat.k_b > 0.0:
        h0 = mesh.hinges[:, 0]
        h1 = mesh.hinges[:, 1]
        h2 = mesh.hinges[:, 2]
        h3 = mesh.hinges[:, 3]
        hx0 = x.index_select(0, h0)
        hx1 = x.index_select(0, h1)
        hx2 = x.index_select(0, h2)
        hx3 = x.index_select(0, h3)
        e = hx1 - hx0
        e_len = torch.sqrt((e * e).sum(dim=-1, keepdim=True) + eps * eps)
        e_hat = e / e_len
        n1 = torch.linalg.cross(e, hx2 - hx0, dim=-1)
        n2 = torch.linalg.cross(hx3 - hx0, e, dim=-1)
        n1_sq = (n1 * n1).sum(dim=-1, keepdim=True) + eps * eps
        n2_sq = (n2 * n2).sum(dim=-1, keepdim=True) + eps * eps
        n1_hat = n1 / torch.sqrt(n1_sq)
        n2_hat = n2 / torch.sqrt(n2_sq)
        sin_t = (torch.linalg.cross(n1_hat, n2_hat, dim=-1) * e_hat).sum(dim=-1)
        cos_t = (n1_hat * n2_hat).sum(dim=-1)
        cos_safe = torch.where((sin_t * sin_t + cos_t * cos_t) < 1e-12, torch.ones_like(cos_t), cos_t)
        theta = torch.atan2(sin_t, cos_safe)
        dtheta = theta - mesh.hinge_rest_angle
        total = total + (mat.k_b * mesh.hinge_weight * dtheta * dtheta).sum()

        coeff = (2.0 * mat.k_b * mesh.hinge_weight * dtheta).unsqueeze(-1)
        g2 = (-e_len / n1_sq) * n1
        g3 = (-e_len / n2_sq) * n2
        a0_1 = ((hx1 - hx2) * e).sum(dim=-1, keepdim=True) / (e_len * n1_sq)
        a0_2 = ((hx1 - hx3) * e).sum(dim=-1, keepdim=True) / (e_len * n2_sq)
        g0 = a0_1 * n1 + a0_2 * n2
        g1 = -(g0 + g2 + g3)
        g.index_add_(0, h0, coeff * g0)
        g.index_add_(0, h1, coeff * g1)
        g.index_add_(0, h2, coeff * g2)
        g.index_add_(0, h3, coeff * g3)

    # 4. Cubic contact penalties + Smoothed Coulomb friction (Eq. 14-15)
    if ctx is not None:
        if ctx.cap_a.shape[0] > 0:
            d_cap, n_cap, _ = capsule_signed_distance(x, ctx.cap_a, ctx.cap_b, ctx.cap_r)
            pen_cap = torch.clamp(mat.r_c - d_cap, min=0.0)
            total = total + mat.k_c * (pen_cap * pen_cap * pen_cap).sum()
            g = g + ((-3.0 * mat.k_c * pen_cap * pen_cap).unsqueeze(-1) * n_cap).sum(dim=1)

        pen_floor = torch.clamp(mat.r_c - (x[:, 1] - ctx.floor_y), min=0.0)
        total = total + mat.k_c * (pen_floor * pen_floor * pen_floor).sum()
        g[:, 1] = g[:, 1] - 3.0 * mat.k_c * pen_floor * pen_floor

        if ctx.self_pairs.shape[0] > 0:
            pi = ctx.self_pairs[:, 0]
            pj = ctx.self_pairs[:, 1]
            diff_s = x.index_select(0, pi) - x.index_select(0, pj)
            d_self = torch.sqrt((diff_s * diff_s).sum(dim=-1) + 1e-12)
            pen_self = torch.clamp(mat.r_self - d_self, min=0.0)
            total = total + mat.k_self * (pen_self * pen_self * pen_self).sum()
            gs = ((-3.0 * mat.k_self * pen_self * pen_self) / d_self).unsqueeze(-1) * diff_s
            g.index_add_(0, pi, gs)
            g.index_add_(0, pj, -gs)

        if ctx.fric_v_idx.shape[0] > 0 and mat.mu_f > 0.0:
            rel_disp = x.index_select(0, ctx.fric_v_idx) - ctx.fric_ref_disp
            u_tan = rel_disp - (rel_disp * ctx.fric_normal).sum(dim=-1, keepdim=True) * ctx.fric_normal
            u_sq = (u_tan * u_tan).sum(dim=-1)
            u_norm = torch.sqrt(u_sq + 1e-20)
            eps_u = max(mat.eps_v * h, 1e-7)
            psi_quad = (u_sq / eps_u) - (u_sq * u_norm) / (3.0 * eps_u * eps_u)
            psi_lin = u_norm - (eps_u / 3.0)
            psi_f = torch.where(u_norm < eps_u, psi_quad, psi_lin)
            total = total + (mat.mu_f * ctx.fric_N * psi_f).sum()
            slope = torch.where(
                u_norm < eps_u,
                (2.0 / eps_u) - (u_norm / (eps_u * eps_u)),
                1.0 / u_norm,
            )
            gf = (mat.mu_f * ctx.fric_N * slope).unsqueeze(-1) * u_tan
            g.index_add_(0, ctx.fric_v_idx, gf)

    if mesh.has_fixed:
        g = g * mesh.free_mask_f
    return total.detach(), g.detach()


def compute_potential_and_grad(
    x: torch.Tensor,
    energy_fn,
    fixed_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute scalar G(X) and exact gradient dG/dX (detached), masking fixed verts."""
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        val = energy_fn(x_req)
        grad = torch.autograd.grad(val, x_req, create_graph=False)[0]
    if fixed_mask is not None and fixed_mask.any():
        grad = grad.masked_fill(fixed_mask.unsqueeze(-1), 0.0)
    return val.detach(), grad.detach()


# =============================================================================
# 4. Clean-Room Procedural Garment & Articulated Motion Generator
# =============================================================================

def _triangulate_grid(
    nu: int,
    nv: int,
    wrap_u: bool,
    rng: np.random.Generator,
    irregular: bool = True,
) -> np.ndarray:
    """Triangulate a (nu, nv) quad grid with randomized diagonals for irregular degrees."""
    tris: List[Tuple[int, int, int]] = []
    u_cells = nu if wrap_u else nu - 1
    for iv in range(nv - 1):
        for iu in range(u_cells):
            iu_next = (iu + 1) % nu if wrap_u else iu + 1
            v00 = iv * nu + iu
            v10 = iv * nu + iu_next
            v01 = (iv + 1) * nu + iu
            v11 = (iv + 1) * nu + iu_next
            flip = bool(rng.integers(0, 2)) if irregular else ((iu + iv) % 2 == 1)
            if flip:
                tris.append((v00, v10, v11))
                tris.append((v00, v11, v01))
            else:
                tris.append((v00, v10, v01))
                tris.append((v10, v11, v01))
    return np.asarray(tris, dtype=np.int64)


def _choose_grid_dims(
    rng: np.random.Generator,
    min_verts: int,
    max_verts: int,
    aspect: float = 1.0,
) -> Tuple[int, int]:
    target = int(rng.integers(min_verts, max_verts + 1))
    nu = max(8, int(round(math.sqrt(target * aspect))))
    nv = max(8, int(round(target / max(nu, 1))))
    while nu * nv > max_verts and max(nu, nv) > 8:
        if nu >= nv:
            nu -= 1
        else:
            nv -= 1
    return nu, nv


def generate_sheet_or_banner(
    rng: np.random.Generator,
    min_verts: int,
    max_verts: int,
    irregular: bool = True,
    banner: bool = False,
) -> ClothMeshData:
    aspect = float(rng.uniform(0.55, 0.85) if banner else rng.uniform(0.8, 1.3))
    nu, nv = _choose_grid_dims(rng, min_verts, max_verts, aspect=aspect)
    width = float(rng.uniform(0.6, 1.3))
    height = width / aspect

    us = np.linspace(-0.5 * width, 0.5 * width, nu, dtype=np.float32)
    vs = np.linspace(0.0, height, nv, dtype=np.float32)
    uu, vv = np.meshgrid(us, vs)

    if irregular:
        du = width / max(nu - 1, 1)
        dv = height / max(nv - 1, 1)
        jitter_u = rng.uniform(-0.22 * du, 0.22 * du, size=uu.shape).astype(np.float32)
        jitter_v = rng.uniform(-0.22 * dv, 0.22 * dv, size=vv.shape).astype(np.float32)
        jitter_u[:, 0] = jitter_u[:, -1] = 0.0
        jitter_v[0, :] = jitter_v[-1, :] = 0.0
        uu = uu + jitter_u
        vv = vv + jitter_v

    # Vertical hanging sheet/banner guaranteed cleanly above floor (y >= 0.15)
    height = min(height, 1.55)
    base_y = max(height + 0.15, float(rng.uniform(1.3, 1.8)))
    x = uu.reshape(-1)
    y = (base_y - vv * (height / max(float(vs[-1]), 1e-6))).reshape(-1)
    z = (0.015 * np.sin(3.0 * uu / max(width, 0.1)) + rng.uniform(-0.003, 0.003, size=uu.shape)).reshape(-1)
    rest_x = np.stack([x, y, z], axis=-1).astype(np.float32)
    tris = _triangulate_grid(nu, nv, wrap_u=False, rng=rng, irregular=irregular)

    fixed = np.zeros(nu * nv, dtype=bool)
    if banner:
        # Pin entire top row
        fixed[:nu] = True
    else:
        # Pin top two corners (and optionally top midpoint)
        fixed[0] = True
        fixed[nu - 1] = True
        if rng.random() < 0.35:
            fixed[nu // 2] = True
    return precompute_cloth_mesh(
        name="banner" if banner else "sheet",
        rest_x_np=rest_x,
        tris_np=tris,
        fixed_mask_np=fixed,
        pin_mode="world",
        pin_origin=np.array([0.0, base_y, 0.0], dtype=np.float32),
        flat_rest_bend=True,
    )


def generate_cape(rng: np.random.Generator, min_verts: int, max_verts: int) -> ClothMeshData:
    nu, nv = _choose_grid_dims(rng, min_verts, max_verts, aspect=0.85)
    length = float(rng.uniform(0.75, 1.15))
    top_radius = float(rng.uniform(0.22, 0.27))
    bot_radius = top_radius + float(rng.uniform(0.18, 0.35))
    arc_half = float(rng.uniform(0.55 * math.pi, 0.72 * math.pi))

    s_vals = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    a_vals = np.linspace(-arc_half, arc_half, nu, dtype=np.float32)
    aa, ss = np.meshgrid(a_vals, s_vals)

    # Irregular interior UV jitter
    da = (2.0 * arc_half) / max(nu - 1, 1)
    ds = 1.0 / max(nv - 1, 1)
    aa[1:-1, 1:-1] += rng.uniform(-0.2 * da, 0.2 * da, size=(nv - 2, nu - 2)).astype(np.float32)
    ss[1:-1, 1:-1] += rng.uniform(-0.2 * ds, 0.2 * ds, size=(nv - 2, nu - 2)).astype(np.float32)

    r = top_radius + (bot_radius - top_radius) * ss
    collar_y = 1.44
    # Hang behind character (-Z is back, +Z is front)
    x = (r * np.sin(aa)).reshape(-1)
    y = (collar_y - length * ss).reshape(-1)
    z = (-r * np.cos(aa) - 0.04).reshape(-1)
    rest_x = np.stack([x, y, z], axis=-1).astype(np.float32)
    tris = _triangulate_grid(nu, nv, wrap_u=False, rng=rng, irregular=True)

    fixed = np.zeros(nu * nv, dtype=bool)
    fixed[:nu] = True  # Collar pinned to upper torso
    return precompute_cloth_mesh(
        name="cape",
        rest_x_np=rest_x,
        tris_np=tris,
        fixed_mask_np=fixed,
        pin_mode="collar",
        pin_origin=np.array([0.0, collar_y, 0.0], dtype=np.float32),
        flat_rest_bend=True,
    )


def generate_skirt(rng: np.random.Generator, min_verts: int, max_verts: int) -> ClothMeshData:
    nu, nv = _choose_grid_dims(rng, min_verts, max_verts, aspect=1.6)
    length = float(rng.uniform(0.45, 0.85))
    waist_r = float(rng.uniform(0.22, 0.26))
    hem_r = waist_r + float(rng.uniform(0.14, 0.34))
    waist_y = 0.96

    angles = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    s_vals = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    aa, ss = np.meshgrid(angles, s_vals)
    da = (2.0 * math.pi) / max(nu, 1)
    ds = 1.0 / max(nv - 1, 1)
    aa[1:-1, :] += rng.uniform(-0.18 * da, 0.18 * da, size=(nv - 2, nu)).astype(np.float32)
    ss[1:-1, :] += rng.uniform(-0.18 * ds, 0.18 * ds, size=(nv - 2, nu)).astype(np.float32)

    pleat_freq = int(rng.integers(4, 10))
    pleat_amp = float(rng.uniform(0.0, 0.025))
    r = waist_r + (hem_r - waist_r) * ss + pleat_amp * ss * np.sin(pleat_freq * aa)
    x = (r * np.cos(aa)).reshape(-1)
    y = (waist_y - length * ss).reshape(-1)
    z = (r * np.sin(aa)).reshape(-1)
    rest_x = np.stack([x, y, z], axis=-1).astype(np.float32)
    tris = _triangulate_grid(nu, nv, wrap_u=True, rng=rng, irregular=True)

    fixed = np.zeros(nu * nv, dtype=bool)
    fixed[:nu] = True  # Waistband pinned to pelvis
    return precompute_cloth_mesh(
        name="skirt",
        rest_x_np=rest_x,
        tris_np=tris,
        fixed_mask_np=fixed,
        pin_mode="waist",
        pin_origin=np.array([0.0, waist_y, 0.0], dtype=np.float32),
        flat_rest_bend=True,
    )


def generate_dress_or_tunic(
    rng: np.random.Generator, min_verts: int, max_verts: int, dress: bool = True
) -> ClothMeshData:
    nu, nv = _choose_grid_dims(rng, min_verts, max_verts, aspect=1.2)
    length = float(rng.uniform(0.90, 1.18) if dress else rng.uniform(0.58, 0.80))
    shoulder_y = 1.42
    top_r = float(rng.uniform(0.165, 0.195))
    waist_r = float(rng.uniform(0.165, 0.195))
    hem_r = top_r + float(rng.uniform(0.16, 0.34) if dress else rng.uniform(0.06, 0.15))

    angles = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    s_vals = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    aa, ss = np.meshgrid(angles, s_vals)
    da = (2.0 * math.pi) / max(nu, 1)
    ds = 1.0 / max(nv - 1, 1)
    aa[1:-1, :] += rng.uniform(-0.18 * da, 0.18 * da, size=(nv - 2, nu)).astype(np.float32)
    ss[1:-1, :] += rng.uniform(-0.18 * ds, 0.18 * ds, size=(nv - 2, nu)).astype(np.float32)

    # Smooth hourglass-to-flare radial profile clearing torso capsule without intersecting arms
    waist_s = 0.42
    r = np.where(
        ss < waist_s,
        top_r + (waist_r - top_r) * (ss / waist_s),
        waist_r + (hem_r - waist_r) * ((ss - waist_s) / (1.0 - waist_s)),
    )
    x = (r * 1.05 * np.cos(aa)).reshape(-1)
    y = (shoulder_y - length * ss).reshape(-1)
    z = (r * 0.95 * np.sin(aa)).reshape(-1)
    rest_x = np.stack([x, y, z], axis=-1).astype(np.float32)
    tris = _triangulate_grid(nu, nv, wrap_u=True, rng=rng, irregular=True)

    fixed = np.zeros(nu * nv, dtype=bool)
    fixed[:nu] = True  # Collar/shoulders pinned to upper torso
    return precompute_cloth_mesh(
        name="dress" if dress else "tunic",
        rest_x_np=rest_x,
        tris_np=tris,
        fixed_mask_np=fixed,
        pin_mode="collar",
        pin_origin=np.array([0.0, shoulder_y, 0.0], dtype=np.float32),
        flat_rest_bend=True,
    )


def generate_poncho(rng: np.random.Generator, min_verts: int, max_verts: int) -> ClothMeshData:
    nu, nv = _choose_grid_dims(rng, min_verts, max_verts, aspect=1.5)
    neck_r = float(rng.uniform(0.16, 0.19))
    outer_r = float(rng.uniform(0.62, 0.85))
    collar_y = 1.50
    drop_h = float(rng.uniform(0.40, 0.56))

    angles = np.linspace(0.0, 2.0 * math.pi, nu, endpoint=False, dtype=np.float32)
    s_vals = np.linspace(0.0, 1.0, nv, dtype=np.float32)
    aa, ss = np.meshgrid(angles, s_vals)
    da = (2.0 * math.pi) / max(nu, 1)
    ds = 1.0 / max(nv - 1, 1)
    aa[1:-1, :] += rng.uniform(-0.18 * da, 0.18 * da, size=(nv - 2, nu)).astype(np.float32)
    ss[1:-1, :] += rng.uniform(-0.18 * ds, 0.18 * ds, size=(nv - 2, nu)).astype(np.float32)

    r = neck_r + (outer_r - neck_r) * ss
    # Draped dome/cone clearing shoulders & upper arms smoothly
    x = (r * np.cos(aa)).reshape(-1)
    y = (collar_y - drop_h * (ss ** 1.75)).reshape(-1)
    z = (r * np.sin(aa)).reshape(-1)
    rest_x = np.stack([x, y, z], axis=-1).astype(np.float32)
    tris = _triangulate_grid(nu, nv, wrap_u=True, rng=rng, irregular=True)

    fixed = np.zeros(nu * nv, dtype=bool)
    fixed[:nu] = True
    return precompute_cloth_mesh(
        name="poncho",
        rest_x_np=rest_x,
        tris_np=tris,
        fixed_mask_np=fixed,
        pin_mode="collar",
        pin_origin=np.array([0.0, collar_y, 0.0], dtype=np.float32),
        flat_rest_bend=True,
    )


def load_obj_garment(path: Path) -> Optional[ClothMeshData]:
    """Minimal clean-room Wavefront .obj triangle/quad garment loader."""
    verts: List[Tuple[float, float, float]] = []
    tris: List[Tuple[int, int, int]] = []
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("v "):
                    parts = line.split()
                    if len(parts) >= 4:
                        verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
                elif line.startswith("f "):
                    parts = line.split()[1:]
                    idxs = []
                    for p in parts:
                        raw = int(p.split("/")[0])
                        idxs.append(raw - 1 if raw > 0 else len(verts) + raw)
                    for k in range(1, len(idxs) - 1):
                        tris.append((idxs[0], idxs[k], idxs[k + 1]))
    except Exception:
        return None

    if len(verts) < 16 or len(tris) < 16:
        return None

    v_np = np.asarray(verts, dtype=np.float32)
    # Normalize bounding box height to ~0.9 m centered over character waist/torso
    vmin = v_np.min(axis=0)
    vmax = v_np.max(axis=0)
    span = float(np.max(vmax - vmin))
    if span > 1e-6:
        v_np = (v_np - 0.5 * (vmin + vmax)) * (0.9 / span)
    v_np[:, 1] += 1.05 - float(v_np[:, 1].max() - 1.44)

    # Pin top 3% band of vertices so custom garments drape naturally
    y_max = float(v_np[:, 1].max())
    y_min = float(v_np[:, 1].min())
    fixed = v_np[:, 1] >= (y_max - 0.03 * max(y_max - y_min, 1e-3))
    return precompute_cloth_mesh(
        name=f"obj:{path.stem}",
        rest_x_np=v_np,
        tris_np=np.asarray(tris, dtype=np.int64),
        fixed_mask_np=fixed,
        pin_mode="collar",
        pin_origin=np.array([0.0, y_max, 0.0], dtype=np.float32),
        flat_rest_bend=False,
    )


def sample_procedural_garment(
    rng: np.random.Generator,
    min_verts: int,
    max_verts: int,
    custom_objs: Sequence[ClothMeshData] = (),
) -> ClothMeshData:
    if custom_objs and rng.random() < 0.25:
        return custom_objs[int(rng.integers(0, len(custom_objs)))]
    kind = str(rng.choice(["cape", "poncho", "skirt", "dress", "tunic", "banner", "sheet"]))
    if kind == "cape":
        return generate_cape(rng, min_verts, max_verts)
    if kind == "poncho":
        return generate_poncho(rng, min_verts, max_verts)
    if kind == "skirt":
        return generate_skirt(rng, min_verts, max_verts)
    if kind == "dress":
        return generate_dress_or_tunic(rng, min_verts, max_verts, dress=True)
    if kind == "tunic":
        return generate_dress_or_tunic(rng, min_verts, max_verts, dress=False)
    if kind == "banner":
        return generate_sheet_or_banner(rng, min_verts, max_verts, irregular=True, banner=True)
    return generate_sheet_or_banner(rng, min_verts, max_verts, irregular=True, banner=False)


# --- Articulated Multi-Capsule Character Motion Generator ---

MOTION_TYPES: Tuple[str, ...] = (
    "walk", "run", "spin", "jump", "crouch", "kick", "sudden_stop"
)


@dataclass
class CharacterMotion:
    kind: str
    speed: float
    phase: float
    amp: float
    yaw_rate: float
    dir_angle: float

    @staticmethod
    def sample(rng: np.random.Generator) -> "CharacterMotion":
        kind = str(rng.choice(MOTION_TYPES))
        return CharacterMotion(
            kind=kind,
            speed=float(rng.uniform(0.8, 1.8)),
            phase=float(rng.uniform(0.0, 2.0 * math.pi)),
            amp=float(rng.uniform(0.75, 1.25)),
            yaw_rate=float(rng.uniform(2.5, 5.5) * rng.choice([-1.0, 1.0])),
            dir_angle=float(rng.uniform(0.0, 2.0 * math.pi)),
        )

    def evaluate(
        self, t: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate 12 articulated body capsules + collar/waist frames at time t.

        Returns:
            cap_a: [12, 3], cap_b: [12, 3], cap_r: [12],
            pelvis_pos: [3], collar_pos: [3], rot_y: [3, 3]
        """
        w = 2.0 * math.pi * self.speed
        p = w * t + self.phase
        amp = self.amp

        root_x, root_z = 0.0, 0.0
        pelvis_y = 0.94
        yaw = 0.0
        torso_pitch = 0.0

        hip_l = hip_r = 0.0
        knee_l = knee_r = 0.0
        sh_l = sh_r = 0.0
        sh_abduct = 0.42
        elb_l = elb_r = 0.25

        if self.kind == "walk":
            v = 1.2 * self.speed
            root_z = v * t
            pelvis_y = 0.94 + 0.03 * abs(math.sin(p))
            hip_l = 0.45 * amp * math.sin(p)
            hip_r = -0.45 * amp * math.sin(p)
            knee_l = max(0.0, 0.65 * amp * math.sin(p - 0.8))
            knee_r = max(0.0, -0.65 * amp * math.sin(p - 0.8))
            sh_l = -0.38 * amp * math.sin(p)
            sh_r = 0.38 * amp * math.sin(p)
        elif self.kind == "run":
            v = 3.0 * self.speed
            root_z = v * t
            pelvis_y = 0.92 + 0.07 * abs(math.sin(1.4 * p))
            torso_pitch = 0.16 * amp
            hip_l = 0.85 * amp * math.sin(1.4 * p)
            hip_r = -0.85 * amp * math.sin(1.4 * p)
            knee_l = max(0.0, 1.15 * amp * math.sin(1.4 * p - 0.7))
            knee_r = max(0.0, -1.15 * amp * math.sin(1.4 * p - 0.7))
            sh_l = -0.75 * amp * math.sin(1.4 * p)
            sh_r = 0.75 * amp * math.sin(1.4 * p)
            elb_l = elb_r = 0.95
        elif self.kind == "spin":
            yaw = self.yaw_rate * t
            pelvis_y = 0.94 + 0.02 * math.sin(2.0 * p)
            sh_abduct = 0.85 + 0.25 * math.sin(p)
            hip_l = 0.18 * math.sin(p)
            hip_r = -0.18 * math.sin(p)
        elif self.kind == "jump":
            cycle = (t * self.speed * 1.1) % 1.0
            if cycle < 0.25:
                c = math.sin(cycle / 0.25 * math.pi)
                pelvis_y = 0.94 - 0.26 * amp * c
                hip_l = hip_r = 0.75 * amp * c
                knee_l = knee_r = 1.2 * amp * c
                torso_pitch = 0.25 * c
            elif cycle < 0.75:
                u = (cycle - 0.25) / 0.5
                pelvis_y = 0.94 + 0.55 * amp * (4.0 * u * (1.0 - u))
                hip_l = hip_r = -0.15 * math.sin(u * math.pi)
                knee_l = knee_r = 0.45 * math.sin(u * math.pi)
                sh_l = sh_r = -0.9 * math.sin(u * math.pi)
            else:
                c = math.sin((cycle - 0.75) / 0.25 * math.pi)
                pelvis_y = 0.94 - 0.20 * amp * c
                hip_l = hip_r = 0.55 * c
                knee_l = knee_r = 0.95 * c
        elif self.kind == "crouch":
            c = 0.5 * (1.0 - math.cos(p))
            pelvis_y = 0.94 - 0.34 * amp * c
            hip_l = hip_r = 1.05 * amp * c
            knee_l = knee_r = 1.45 * amp * c
            torso_pitch = 0.30 * c
            sh_l = sh_r = 0.45 * c
        elif self.kind == "kick":
            k = max(0.0, math.sin(1.2 * p)) ** 2
            pelvis_y = 0.92 - 0.05 * k
            torso_pitch = -0.22 * amp * k
            hip_r = 1.45 * amp * k
            knee_r = 0.35 * (1.0 - k)
            hip_l = -0.10 * k
            sh_l = -0.6 * k
            sh_r = 0.6 * k
            sh_abduct = 0.35 + 0.3 * k
        elif self.kind == "sudden_stop":
            t_stop = 0.25
            v0 = 3.8 * self.speed
            if t < t_stop:
                root_z = v0 * t
                hip_l = 0.75 * math.sin(1.8 * p)
                hip_r = -0.75 * math.sin(1.8 * p)
                knee_l = max(0.0, 1.0 * math.sin(1.8 * p - 0.6))
                knee_r = max(0.0, -1.0 * math.sin(1.8 * p - 0.6))
                torso_pitch = 0.18
            else:
                dt = t - t_stop
                decay = math.exp(-10.0 * dt)
                root_z = v0 * t_stop + (v0 / 10.0) * (1.0 - decay)
                torso_pitch = -0.20 * decay
                hip_l = 0.35 * decay
                hip_r = -0.25 * decay
                knee_l = knee_r = 0.4 * decay

        # Rotate root translation by dir_angle
        cd, sd = math.cos(self.dir_angle), math.sin(self.dir_angle)
        wx = root_x * cd + root_z * sd
        wz = -root_x * sd + root_z * cd

        cy, sy = math.cos(yaw), math.sin(yaw)
        rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)

        def to_world(local_pt: np.ndarray) -> np.ndarray:
            return rot_y @ local_pt + np.array([wx, 0.0, wz], dtype=np.float32)

        # Build 12 capsules in local character frame
        pelvis = np.array([0.0, pelvis_y, 0.0], dtype=np.float32)
        sp, cp = math.sin(torso_pitch), math.cos(torso_pitch)
        torso_dir = np.array([0.0, cp, sp], dtype=np.float32)
        chest = pelvis + 0.46 * torso_dir
        collar = pelvis + 0.50 * torso_dir
        head_a = collar + 0.08 * torso_dir
        head_b = collar + 0.18 * torso_dir

        def limb_chain(
            origin: np.ndarray,
            pitch1: float,
            abduct: float,
            len1: float,
            pitch2: float,
            len2: float,
            side: float,
        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
            # Downward limb with forward pitch (+Z) and lateral abduction (+side * X)
            d1 = np.array(
                [side * math.sin(abduct), -math.cos(pitch1) * math.cos(abduct), math.sin(pitch1) * math.cos(abduct)],
                dtype=np.float32,
            )
            mid = origin + len1 * d1
            p2 = pitch1 - pitch2
            d2 = np.array(
                [side * math.sin(abduct * 0.5), -math.cos(p2), math.sin(p2)],
                dtype=np.float32,
            )
            end = mid + len2 * d2
            return origin, mid, end

        hip_off_l = pelvis + np.array([-0.10, -0.04, 0.0], dtype=np.float32)
        hip_off_r = pelvis + np.array([0.10, -0.04, 0.0], dtype=np.float32)
        hl0, hl1, hl2 = limb_chain(hip_off_l, hip_l, 0.04, 0.42, knee_l, 0.42, -1.0)
        hr0, hr1, hr2 = limb_chain(hip_off_r, hip_r, 0.04, 0.42, knee_r, 0.42, 1.0)

        sh_off_l = chest + np.array([-0.22, 0.02, 0.0], dtype=np.float32)
        sh_off_r = chest + np.array([0.22, 0.02, 0.0], dtype=np.float32)
        al0, al1, al2 = limb_chain(sh_off_l, sh_l, sh_abduct, 0.28, -elb_l, 0.26, -1.0)
        ar0, ar1, ar2 = limb_chain(sh_off_r, sh_r, sh_abduct, 0.28, -elb_r, 0.26, 1.0)

        caps_local = [
            (pelvis + np.array([-0.07, 0.0, 0.0], dtype=np.float32), pelvis + np.array([0.07, 0.0, 0.0], dtype=np.float32), 0.12),
            (pelvis + np.array([0.0, 0.06, 0.0], dtype=np.float32), chest, 0.13),
            (head_a, head_b, 0.10),
            (hl0, hl1, 0.078),
            (hl1, hl2, 0.058),
            (hr0, hr1, 0.078),
            (hr1, hr2, 0.058),
            (al0, al1, 0.048),
            (al1, al2, 0.042),
            (ar0, ar1, 0.048),
            (ar1, ar2, 0.042),
            (pelvis + np.array([0.0, 0.24, 0.0], dtype=np.float32), chest + np.array([0.0, 0.04, 0.0], dtype=np.float32), 0.135),
        ]

        cap_a = np.stack([to_world(c[0]) for c in caps_local], axis=0).astype(np.float32)
        cap_b = np.stack([to_world(c[1]) for c in caps_local], axis=0).astype(np.float32)
        cap_r = np.asarray([c[2] for c in caps_local], dtype=np.float32)
        return cap_a, cap_b, cap_r, to_world(pelvis), to_world(collar), rot_y


# =============================================================================
# 5. Muon Optimizer (Newton-Schulz Orthogonalized Momentum) + AdamW Hybrid
# =============================================================================

def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step Newton-Schulz orthogonalization of a 2D gradient matrix."""
    assert g.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.float()
    transposed = False
    if x.size(0) > x.size(1):
        x = x.T
        transposed = True
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x


class MuonAdamW(torch.optim.Optimizer):
    """Muon (Newton-Schulz momentum) for 2D matrices + AdamW for 1D params."""

    def __init__(
        self,
        params: Sequence[nn.Parameter],
        lr: float = 1e-4,
        muon_momentum: float = 0.95,
        ns_steps: int = 5,
        adam_betas: Tuple[float, float] = (0.9, 0.999),
        adam_eps: float = 1e-8,
        weight_decay: float = 0.0,
        adam_lr_mult: float = 1.0,
    ) -> None:
        defaults = dict(
            lr=lr,
            muon_momentum=muon_momentum,
            ns_steps=ns_steps,
            adam_betas=adam_betas,
            adam_eps=adam_eps,
            weight_decay=weight_decay,
            adam_lr_mult=adam_lr_mult,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            mom = group["muon_momentum"]
            ns_steps = group["ns_steps"]
            beta1, beta2 = group["adam_betas"]
            eps = group["adam_eps"]
            wd = group["weight_decay"]
            adam_lr = lr * group.get("adam_lr_mult", 5.0)

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]

                # Apply Muon only to hidden 2D weight matrices (both dims >= 16);
                # use AdamW for 1D biases/LN and tiny output projection heads (dir.w2 [3,H], scale.w2 [1,H]).
                use_muon = p.ndim == 2 and p.shape[0] >= 16 and p.shape[1] >= 16
                if use_muon:
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)
                    buf = state["momentum_buffer"]
                    buf.mul_(mom).add_(g)
                    # Nesterov lookahead
                    g_nesterov = g.add(buf, alpha=mom)
                    ortho = zeropower_via_newtonschulz5(g_nesterov, steps=ns_steps).to(dtype=p.dtype)
                    # Normalize orthogonalized update to unit elementwise RMS so `lr` matches
                    # AdamW's per-element update scale cleanly across all hidden dimensions (H=32 & H=96).
                    ortho_rms = torch.sqrt(torch.mean(ortho * ortho)).clamp(min=1e-8)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(ortho, ortho_rms, value=-lr)
                else:
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** state["step"]
                    bc2 = 1.0 - beta2 ** state["step"]
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - adam_lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-adam_lr / bc1)
        return loss


# =============================================================================
# 6. Simulation Pool & Exact NeDO Unsupervised Training Loop
# =============================================================================

HORIZONS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
GRAVITY = (0.0, -9.81, 0.0)


def active_horizon_window(step: int, interval: int = 5000, max_window: int = 6) -> Tuple[int, ...]:
    unlocked = min(len(HORIZONS), 1 + (step // max(interval, 1)))
    start = max(0, unlocked - max_window)
    return HORIZONS[start:unlocked]


def vbd_adaptive_gravity_init(
    x_prev: torch.Tensor,
    v_prev: torch.Tensor,
    a_prev: torch.Tensor,
    h: float,
    g_vec: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """VBD adaptive gravity initialization (Chen et al. 2024 / NeDO Sec. 3.1).

    Returns (x_init, y_target) where y_target is exact Implicit Euler inertial target.
    """
    y_target = x_prev + h * v_prev + (h * h) * g_vec
    g_norm = torch.linalg.norm(g_vec).clamp(min=1e-8)
    g_hat = g_vec / g_norm
    # Per-vertex projection of previous acceleration onto gravity direction
    a_proj = (a_prev * g_hat).sum(dim=-1, keepdim=True) / g_norm
    a_tilde = torch.clamp(a_proj, 0.0, 1.0)
    x_init = x_prev + h * v_prev + a_tilde * (h * h) * g_vec
    return x_init, y_target


@dataclass
class SimInstance:
    mesh: ClothMeshData
    motion: CharacterMotion
    mat: MaterialParams
    masses: torch.Tensor
    h: float
    k_budget: int
    horizon: int
    t_step: int
    t0_offset: float
    k_iter: int
    x_prev: torch.Tensor
    v_prev: torch.Tensor
    a_prev: torch.Tensor
    x_curr: torch.Tensor
    y_target: torch.Tensor
    e_curr: torch.Tensor      # cached G(x_curr)
    g_curr: torch.Tensor      # cached dG/dx(x_curr) (reused across iterations!)
    g_hist: torch.Tensor      # [3, N, 3]
    dx_hist: torch.Tensor     # [3, N, 3]
    s_prev: torch.Tensor      # 0-D float32 GPU tensor (zero host-device sync)
    ctx: TimestepContactContext
    cap_a_cur: torch.Tensor
    cap_b_cur: torch.Tensor
    cap_r: torch.Tensor
    floor_y: float = 0.0


def _push_out_of_capsules(
    x: torch.Tensor,
    fixed_mask: torch.Tensor,
    cap_a: torch.Tensor,
    cap_b: torch.Tensor,
    cap_r: torch.Tensor,
    floor_y: float,
    margin: float,
    passes: int = 3,
) -> torch.Tensor:
    """Resolve any initial spawn overlap cleanly outside capsules & floor."""
    out = x.clone()
    free = ~fixed_mask
    if not free.any():
        return out
    with torch.no_grad():
        for _ in range(passes):
            if cap_a.shape[0] > 0:
                d_cap, n_cap, _ = capsule_signed_distance(out, cap_a, cap_b, cap_r)
                pen = torch.clamp(margin - d_cap, min=0.0)
                if (pen > 0.0).any():
                    # Push along deepest penetrating capsule normal per vertex
                    max_pen, max_m = pen.max(dim=1)
                    idx = torch.arange(out.shape[0], device=out.device)
                    push = max_pen.unsqueeze(-1) * n_cap[idx, max_m]
                    out[free] = out[free] + push[free]
            floor_pen = torch.clamp(margin - (out[:, 1] - floor_y), min=0.0)
            if (floor_pen > 0.0).any():
                out[free, 1] = out[free, 1] + floor_pen[free]
    return out


def _apply_pin_positions(
    x_tensor: torch.Tensor,
    mesh: ClothMeshData,
    pelvis_pos: np.ndarray,
    collar_pos: np.ndarray,
    rot_y: np.ndarray,
) -> torch.Tensor:
    if not mesh.has_fixed or mesh.pin_mode == "none":
        return x_tensor
    if mesh.pin_mode == "world":
        # World-pinned garments stay at rest_x on fixed vertices
        out = x_tensor.clone()
        out[mesh.fixed_mask] = mesh.rest_x[mesh.fixed_mask]
        return out
    anchor_np = collar_pos if mesh.pin_mode == "collar" else pelvis_pos
    anchor = torch.tensor(anchor_np, device=x_tensor.device, dtype=x_tensor.dtype)
    rot_t = torch.tensor(rot_y, device=x_tensor.device, dtype=x_tensor.dtype)
    pin_world = mesh.pin_local_offset @ rot_t.T + anchor.unsqueeze(0)
    out = x_tensor.clone()
    out[mesh.fixed_mask] = pin_world[mesh.fixed_mask]
    return out


def spawn_sim_instance(
    rng: np.random.Generator,
    device: torch.device,
    h: float,
    scale_init: float,
    min_verts: int,
    max_verts: int,
    horizon_choices: Sequence[int],
    custom_objs: Sequence[ClothMeshData] = (),
    mesh_library: Optional[Sequence[ClothMeshData]] = None,
    enable_self_contact: bool = False,
) -> SimInstance:
    if mesh_library:
        mesh = mesh_library[int(rng.integers(0, len(mesh_library)))]
    else:
        mesh = sample_procedural_garment(rng, min_verts, max_verts, custom_objs=custom_objs).to(device)
    motion = CharacterMotion.sample(rng)

    # Randomized material & solver params (exact NeDO paper ranges)
    rho = float(rng.uniform(0.1, 1.0))
    mu = float(rng.uniform(5.0, 25.0))
    lam = float(rng.uniform(10.0, 50.0))
    k_b = float(10.0 ** rng.uniform(-6.0, math.log10(0.005)))
    mu_f = float(rng.uniform(0.1, 1.5))
    k_budget = int(rng.choice([10, 20, 30]))
    horizon = int(rng.choice(list(horizon_choices)))
    # Mix paper 1/300s (70%) with game-frame 1/120s & 1/60s (30%) so NeDO masters
    # both stiff multi-substep cloth and real-time 60Hz WebGPU game steps.
    r_dt = float(rng.random())
    if r_dt < 0.70:
        inst_h = h
    elif r_dt < 0.85:
        inst_h = 1.0 / 120.0
    else:
        inst_h = 1.0 / 60.0

    mat = MaterialParams(
        rho=rho, mu=mu, lam=lam, k_b=k_b, mu_f=mu_f,
        k_c=2e3, r_c=0.005, eps_v=0.01, k_self=1e3, r_self=0.004,
    )
    masses = (mat.rho * mesh.vertex_area).clamp(min=1e-6)
    g_vec = torch.tensor(GRAVITY, device=device, dtype=torch.float32)

    # Start motion at a random phase t0 so garments experience real moving body velocities
    t0_offset = float(rng.uniform(0.0, 2.0))
    use_body = mesh.pin_mode in ("collar", "waist")
    if use_body:
        ca0, cb0, cr, pel0, col0, rot0 = motion.evaluate(t0_offset)
        ca1, cb1, _, pel1, col1, rot1 = motion.evaluate(t0_offset + inst_h)
        cap_a0 = torch.tensor(ca0, device=device, dtype=torch.float32)
        cap_b0 = torch.tensor(cb0, device=device, dtype=torch.float32)
        cap_a1 = torch.tensor(ca1, device=device, dtype=torch.float32)
        cap_b1 = torch.tensor(cb1, device=device, dtype=torch.float32)
        cap_r = torch.tensor(cr, device=device, dtype=torch.float32)
    else:
        pel0 = col0 = pel1 = col1 = np.zeros(3, dtype=np.float32)
        rot0 = rot1 = np.eye(3, dtype=np.float32)
        cap_a0 = cap_b0 = cap_a1 = cap_b1 = torch.zeros((0, 3), device=device, dtype=torch.float32)
        cap_r = torch.zeros(0, device=device, dtype=torch.float32)

    # Place garment at t=t0 pose with realistic smooth drape/stretch perturbation
    # (mirrors LBS-posed initial garments in NeDO Appendix A, spanning 1e-4..2e-2m optimal steps)
    if use_body:
        anchor0 = torch.tensor(col0 if mesh.pin_mode == "collar" else pel0, device=device, dtype=torch.float32)
        anchor1 = torch.tensor(col1 if mesh.pin_mode == "collar" else pel1, device=device, dtype=torch.float32)
        rot0_t = torch.tensor(rot0, device=device, dtype=torch.float32)
        x_prev = mesh.pin_local_offset @ rot0_t.T + anchor0.unsqueeze(0)
        body_vel = (anchor1 - anchor0) / max(inst_h, 1e-6)
        v_prev = body_vel.unsqueeze(0).expand_as(x_prev).clone()
    else:
        x_prev = mesh.rest_x.clone()
        v_prev = torch.zeros_like(x_prev)

    # Smooth low-frequency spatial drape perturbation (1mm..3.5cm) on free vertices
    pert_amp = float(10.0 ** rng.uniform(-3.0, -1.45))
    freq = torch.tensor(rng.uniform(1.5, 5.0, size=(3,)), device=device, dtype=torch.float32)
    phase = torch.tensor(rng.uniform(0.0, 2.0 * math.pi, size=(3,)), device=device, dtype=torch.float32)
    dir_vec = torch.tensor(rng.normal(size=(3,)), device=device, dtype=torch.float32)
    dir_vec = dir_vec / (torch.linalg.norm(dir_vec) + 1e-8)
    wave = torch.sin((x_prev * freq.unsqueeze(0) + phase.unsqueeze(0)).sum(dim=-1, keepdim=True))
    x_prev = x_prev + (pert_amp * wave) * dir_vec.unsqueeze(0) * mesh.free_mask_f
    if use_body:
        x_prev = _push_out_of_capsules(
            x_prev, mesh.fixed_mask, cap_a0, cap_b0, cap_r, floor_y=0.0, margin=mat.r_c + 0.004
        )
    else:
        x_prev = _push_out_of_capsules(
            x_prev, mesh.fixed_mask, cap_a0, cap_b0, cap_r, floor_y=0.0, margin=mat.r_c + 0.004
        )

    a_prev = torch.zeros_like(x_prev)
    x_init, y_target = vbd_adaptive_gravity_init(x_prev, v_prev, a_prev, inst_h, g_vec)
    x_init = _apply_pin_positions(x_init, mesh, pel1, col1, rot1)
    y_target = _apply_pin_positions(y_target, mesh, pel1, col1, rot1)

    ctx = build_contact_context(
        x_prev=x_prev,
        x_init=x_init,
        cap_a_prev=cap_a0,
        cap_b_prev=cap_b0,
        cap_a_next=cap_a1,
        cap_b_next=cap_b1,
        cap_r=cap_r,
        floor_y=0.0,
        mat=mat,
        csr=mesh.csr,
        enable_self_contact=enable_self_contact,
    )

    with torch.no_grad():
        e_init, g_init = cloth_energy_and_grad(x_init, y_target, masses, mesh, mat, inst_h, ctx)

    # Randomize initial scale s_prev around scale_init [1e-5, 2e-3] so scale head learns
    # both growing (l > 0) when s_prev is too small and shrinking (l < 0) when too large.
    s_spawn = float(10.0 ** rng.uniform(-5.0, -2.7)) if rng.random() < 0.7 else float(scale_init)

    n_v = x_prev.shape[0]
    return SimInstance(
        mesh=mesh,
        motion=motion,
        mat=mat,
        masses=masses,
        h=inst_h,
        k_budget=k_budget,
        horizon=horizon,
        t_step=0,
        t0_offset=t0_offset,
        k_iter=0,
        x_prev=x_prev,
        v_prev=v_prev,
        a_prev=a_prev,
        x_curr=x_init,
        y_target=y_target,
        e_curr=e_init,
        g_curr=g_init,
        g_hist=torch.zeros((3, n_v, 3), device=device, dtype=torch.float32),
        dx_hist=torch.zeros((3, n_v, 3), device=device, dtype=torch.float32),
        s_prev=torch.tensor(s_spawn, device=device, dtype=torch.float32),
        ctx=ctx,
        cap_a_cur=cap_a1,
        cap_b_cur=cap_b1,
        cap_r=cap_r,
        floor_y=0.0,
    )


def advance_sim_timestep(
    inst: SimInstance,
    scale_init: float,
    enable_self_contact: bool = False,
) -> None:
    """Advance simulation instance from timestep t to t+1 with VBD gravity init."""
    device = inst.x_curr.device
    g_vec = torch.tensor(GRAVITY, device=device, dtype=torch.float32)

    v_new = (inst.x_curr - inst.x_prev) / inst.h
    # Mild numerical velocity cap prevents exploding pool states early in training
    v_new = torch.clamp(v_new, -25.0, 25.0)
    a_new = (v_new - inst.v_prev) / inst.h
    inst.x_prev = inst.x_curr.detach()
    inst.v_prev = v_new.detach()
    inst.a_prev = a_new.detach()
    inst.t_step += 1
    inst.k_iter = 0

    t_next = inst.t0_offset + (inst.t_step + 1) * inst.h
    use_body = inst.mesh.pin_mode in ("collar", "waist")
    if use_body:
        ca_n, cb_n, _, pel_n, col_n, rot_n = inst.motion.evaluate(t_next)
        cap_a_prev = inst.cap_a_cur
        cap_b_prev = inst.cap_b_cur
        cap_a_next = torch.tensor(ca_n, device=device, dtype=torch.float32)
        cap_b_next = torch.tensor(cb_n, device=device, dtype=torch.float32)
        inst.cap_a_cur = cap_a_next
        inst.cap_b_cur = cap_b_next
    else:
        pel_n = col_n = np.zeros(3, dtype=np.float32)
        rot_n = np.eye(3, dtype=np.float32)
        cap_a_prev = cap_b_prev = cap_a_next = cap_b_next = inst.cap_a_cur

    x_init, y_target = vbd_adaptive_gravity_init(inst.x_prev, inst.v_prev, inst.a_prev, inst.h, g_vec)
    x_init = _apply_pin_positions(x_init, inst.mesh, pel_n, col_n, rot_n)
    y_target = _apply_pin_positions(y_target, inst.mesh, pel_n, col_n, rot_n)

    inst.x_curr = x_init.detach()
    inst.y_target = y_target.detach()
    # Per NeDO Sec. 3.1.1: carry over history and step scale across timesteps
    # (only reset if scale drifted outside safe numerical range).
    inst.s_prev = torch.clamp(inst.s_prev.detach(), 1e-6, 1.0)
    inst.ctx = build_contact_context(
        x_prev=inst.x_prev,
        x_init=inst.x_curr,
        cap_a_prev=cap_a_prev,
        cap_b_prev=cap_b_prev,
        cap_a_next=cap_a_next,
        cap_b_next=cap_b_next,
        cap_r=inst.cap_r,
        floor_y=inst.floor_y,
        mat=inst.mat,
        csr=inst.mesh.csr,
        enable_self_contact=enable_self_contact,
    )
    with torch.no_grad():
        inst.e_curr, inst.g_curr = cloth_energy_and_grad(
            inst.x_curr, inst.y_target, inst.masses, inst.mesh, inst.mat, inst.h, inst.ctx
        )


def cosine_lr(step: int, total_steps: int, lr_max: float, lr_min: float, warmup_steps: int = 0) -> float:
    if total_steps <= 1:
        return lr_max
    if warmup_steps > 0 and step < warmup_steps:
        return lr_max * float(step + 1) / float(warmup_steps)
    denom = max(total_steps - warmup_steps, 1)
    t = min(max(step - warmup_steps, 0), denom) / float(denom)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * t))


def atomic_torch_save(obj: Dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train_nedo(args: argparse.Namespace) -> Tuple[NeDOv1, Dict[str, Any]]:
    device = torch.device(args.device)
    # Prevent OpenMP thread thrashing on small mesh tensors during CPU prep or CPU training
    if device.type == "cpu":
        torch.set_num_threads(1 if args.max_verts <= 500 else min(4, os.cpu_count() or 1))
    else:
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    cfg = NeDOConfig(latent_dim=args.latent_dim)
    model = NeDOv1(cfg).to(device)

    run_model: nn.Module = model
    if args.compile and hasattr(torch, "compile") and device.type == "cuda":
        print("[train_nedo] Compiling NeDOv1 with torch.compile(dynamic=True)...")
        run_model = torch.compile(model, dynamic=True)

    optimizer = MuonAdamW(
        list(model.parameters()),
        lr=args.lr_max,
        muon_momentum=0.95,
        ns_steps=5,
        weight_decay=args.weight_decay,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"nedo-{cfg.latent_dim}-checkpoint.pt"

    start_step = 0
    loss_log: List[Dict[str, float]] = []
    resets = 0

    if args.resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt.get("step", 0))
        loss_log = list(ckpt.get("loss_log", []))
        resets = int(ckpt.get("resets", 0))
        print(f"[train_nedo] Resumed from {ckpt_path} at step {start_step}/{args.steps}")

    # Load optional custom .obj garments
    custom_objs: List[ClothMeshData] = []
    if args.obj_dir:
        obj_root = Path(args.obj_dir)
        if obj_root.is_dir():
            for p in sorted(obj_root.glob("*.obj")):
                loaded = load_obj_garment(p)
                if loaded is not None:
                    custom_objs.append(loaded)
            print(f"[train_nedo] Loaded {len(custom_objs)} custom .obj garments from {obj_root}")

    # Pre-build a diverse GPU-resident library of procedural garments for O(1) fast respawn
    lib_size = 12 if args.smoke else 48
    mesh_library: List[ClothMeshData] = [
        sample_procedural_garment(rng, args.min_verts, args.max_verts, custom_objs=custom_objs).to(device)
        for _ in range(lib_size)
    ]

    # Initialize simulation pool of P instances
    init_window = active_horizon_window(start_step, args.curriculum_interval, max_window=6)
    pool: List[SimInstance] = [
        spawn_sim_instance(
            rng=rng,
            device=device,
            h=args.dt,
            scale_init=cfg.scale_init,
            min_verts=args.min_verts,
            max_verts=args.max_verts,
            horizon_choices=init_window,
            custom_objs=custom_objs,
            mesh_library=mesh_library,
            enable_self_contact=args.self_contact,
        )
        for _ in range(args.pool_size)
    ]

    params = list(model.parameters())
    param_count = sum(p.numel() for p in params)
    print(
        f"[train_nedo] arch={cfg.arch} H={cfg.latent_dim} params={param_count:,} "
        f"device={device} pool={args.pool_size} batch={args.batch_size} "
        f"steps={args.steps} verts=[{args.min_verts},{args.max_verts}] "
        f"mesh_lib={lib_size} self_contact={args.self_contact}"
    )

    t0 = time.perf_counter()
    first_window_ratios: List[float] = []
    last_window_ratios: List[float] = []
    first_window_energies: List[float] = []
    last_window_energies: List[float] = []

    warmup_steps = min(100, max(10, args.steps // 20))
    for step in range(start_step, args.steps):
        lr = cosine_lr(step, args.steps, args.lr_max, args.lr_min, warmup_steps=warmup_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        horizons = active_horizon_window(step, args.curriculum_interval, max_window=6)
        batch_indices = rng.choice(len(pool), size=min(args.batch_size, len(pool)), replace=False)

        accum_grads = [torch.zeros_like(p) for p in params]
        pending: List[Tuple[int, SimInstance, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, ...], torch.Tensor]] = []
        stat_rows: List[torch.Tensor] = []

        # Run all B forward + analytical physics + backward passes asynchronously on GPU
        # with ZERO per-instance host syncs; perform ONE batched .tolist() sync below.
        for idx in batch_indices:
            inst_idx = int(idx)
            inst = pool[inst_idx]

            e_before = inst.e_curr
            g_curr = inst.g_curr

            # 1. Forward NeDO (backprop through ONLY this single optimization step!)
            dx, s_new = run_model(
                g_curr,
                inst.g_hist,
                inst.dx_hist,
                inst.s_prev,
                inst.mesh.csr.col_idx,
                inst.mesh.csr.dst_idx,
                inst.mesh.csr.inv_deg,
            )
            if inst.mesh.has_fixed:
                dx = dx * inst.mesh.free_mask_f

            # 2. Evaluate exact analytical G(X_next) and dG/dX(X_next) ONCE; exact chain rule:
            #    d/dtheta G(X + dX(theta)) == d/dtheta <sg(dG/dX(X_next)), dX(theta)>
            with torch.no_grad():
                x_next_det = (inst.x_curr + dx).detach()
                e_next, g_next = cloth_energy_and_grad(
                    x_next_det, inst.y_target, inst.masses, inst.mesh, inst.mat, inst.h, inst.ctx
                )

            surrogate_b = (g_next * dx).sum()
            grads_b = torch.autograd.grad(surrogate_b, params, retain_graph=False, allow_unused=False)

            g_norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(gb) for gb in grads_b])
            )
            stat_rows.append(
                torch.stack([
                    e_before.reshape(()),
                    e_next.reshape(()),
                    g_norm.reshape(()),
                    x_next_det.abs().max().reshape(()),
                ])
            )
            pending.append((inst_idx, inst, g_curr, dx.detach(), s_new.detach(), x_next_det, e_next, g_next, grads_b, g_norm))

        # Single batched GPU->CPU sync for the entire batch of B instances!
        all_stats = torch.stack(stat_rows, dim=0).tolist()

        valid_b = 0
        batch_ratios: List[float] = []
        mean_energy_after = 0.0

        for (inst_idx, inst, g_curr, dx_det, s_new_det, x_next_det, e_next, g_next, grads_b, _g_norm), row in zip(pending, all_stats):
            e_b_val, e_a_val, gn_val, max_x_val = row
            exploded = (
                not math.isfinite(e_a_val)
                or not math.isfinite(gn_val)
                or not math.isfinite(max_x_val)
                or e_a_val > 1e5
                or e_a_val > 50.0 * max(abs(e_b_val), 1.0)
                or max_x_val > 25.0
            )
            if exploded:
                pool[inst_idx] = spawn_sim_instance(
                    rng, device, args.dt, cfg.scale_init,
                    args.min_verts, args.max_verts, horizons, custom_objs, mesh_library, args.self_contact,
                )
                resets += 1
                continue

            # 3. Per-instance backward gradient normalization: g_param /= ||g_param||
            if gn_val > 1e-12:
                inv_norm = 1.0 / (gn_val + 1e-12)
                torch._foreach_add_(accum_grads, grads_b, alpha=inv_norm)
                valid_b += 1

            ratio = e_a_val / (abs(e_b_val) + 1e-12)
            batch_ratios.append(ratio)
            mean_energy_after += e_a_val

            # 4. Advance instance state (detached) & cache (e_next, g_next) for next iter
            with torch.no_grad():
                inst.x_curr = x_next_det
                inst.e_curr = e_next
                inst.g_curr = g_next
                inst.g_hist = torch.stack([g_curr, inst.g_hist[0], inst.g_hist[1]], dim=0)
                inst.dx_hist = torch.stack([dx_det, inst.dx_hist[0], inst.dx_hist[1]], dim=0)
                inst.s_prev = s_new_det
                inst.k_iter += 1
                if inst.k_iter >= inst.k_budget:
                    if inst.t_step + 1 >= inst.horizon:
                        pool[inst_idx] = spawn_sim_instance(
                            rng, device, args.dt, cfg.scale_init,
                            args.min_verts, args.max_verts, horizons, custom_objs, mesh_library, args.self_contact,
                        )
                    else:
                        advance_sim_timestep(inst, cfg.scale_init, enable_self_contact=args.self_contact)

        # Average normalized gradients across batch B and step Muon+AdamW
        if valid_b > 0:
            inv_b = 1.0 / float(valid_b)
            for p, ag in zip(params, accum_grads):
                p.grad = ag * inv_b
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            avg_ratio = float(np.median(batch_ratios)) if batch_ratios else 1.0
            avg_e = mean_energy_after / float(valid_b)
            win = max(5, min(20, args.steps // 4))
            if (step - start_step) < win:
                first_window_ratios.append(avg_ratio)
                first_window_energies.append(avg_e)
            if (args.steps - 1 - step) < win:
                last_window_ratios.append(avg_ratio)
                last_window_energies.append(avg_e)

            if (step + 1) % args.log_every == 0 or step == start_step or step == args.steps - 1:
                elapsed = time.perf_counter() - t0
                sps = (step - start_step + 1) / max(elapsed, 1e-6)
                rec = {
                    "step": int(step + 1),
                    "lr": float(lr),
                    "energy_ratio": float(avg_ratio),
                    "mean_energy": float(avg_e),
                    "horizon_max": int(horizons[-1]),
                    "steps_per_sec": float(sps),
                    "resets": int(resets),
                }
                loss_log.append(rec)
                print(
                    f"[step {step+1:6d}/{args.steps}] lr={lr:.2e} "
                    f"G_after/G_before={avg_ratio:.4f} G={avg_e:.4e} "
                    f"horizons={list(horizons)} sps={sps:.1f} resets={resets}",
                    flush=True,
                )

        if args.checkpoint_every > 0 and (step + 1) % args.checkpoint_every == 0:
            atomic_torch_save(
                {
                    "step": step + 1,
                    "config": cfg.to_dict(),
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "loss_log": loss_log,
                    "resets": resets,
                },
                ckpt_path,
            )

    total_time = time.perf_counter() - t0
    if args.checkpoint_every > 0:
        atomic_torch_save(
            {
                "step": args.steps,
                "config": cfg.to_dict(),
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss_log": loss_log,
                "resets": resets,
            },
            ckpt_path,
        )

    train_stats = {
        "steps_completed": int(args.steps),
        "elapsed_sec": float(total_time),
        "steps_per_sec": float(max(args.steps - start_step, 1) / max(total_time, 1e-6)),
        "param_count": int(param_count),
        "resets": int(resets),
        "initial_energy_ratio_mean": float(np.mean(first_window_ratios)) if first_window_ratios else 1.0,
        "final_energy_ratio_mean": float(np.mean(last_window_ratios)) if last_window_ratios else 1.0,
        "initial_energy_mean": float(np.mean(first_window_energies)) if first_window_energies else 0.0,
        "final_energy_mean": float(np.mean(last_window_energies)) if last_window_energies else 0.0,
        "loss_log": loss_log,
    }
    return model, train_stats


# =============================================================================
# 7. Post-Training Benchmarks:
#    - Hanging sheet (NeDO vs GD vs Jacobi-PCG, 30 iters, Fig. 29a/b)
#    - 100x Stiffness Ratio & 100x Mass Ratio generalization
#    - Zero-Shot 3D Volumetric Tetrahedral Bar Twist
# =============================================================================

def _make_hanging_sheet_problem(
    nx: int,
    ny: int,
    device: torch.device,
    mu: float = 15.0,
    lam: float = 30.0,
    k_b: float = 1e-4,
    rho_top: float = 0.5,
    rho_bottom: float = 0.5,
    h: float = 1.0 / 60.0,
) -> Tuple[ClothMeshData, torch.Tensor, torch.Tensor, torch.Tensor, MaterialParams]:
    """Deterministic hanging cloth sheet pinned at top two corners."""
    width, height = 1.0, 1.0
    xs = np.linspace(-0.5 * width, 0.5 * width, nx, dtype=np.float32)
    ys = np.linspace(1.5, 1.5 - height, ny, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    zz = 0.02 * np.sin(math.pi * (xx + 0.5)) * np.sin(math.pi * (1.5 - yy))
    rest_x = np.stack([xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)], axis=-1).astype(np.float32)
    rng = np.random.default_rng(12345)
    tris = _triangulate_grid(nx, ny, wrap_u=False, rng=rng, irregular=False)
    fixed = np.zeros(nx * ny, dtype=bool)
    fixed[0] = True
    fixed[nx - 1] = True
    mesh = precompute_cloth_mesh(
        "bench_hanging_sheet", rest_x, tris, fixed, pin_mode="world", flat_rest_bend=True
    ).to(device)

    # Heterogeneous density ramp from top (rho_top) to bottom (rho_bottom)
    v_frac = torch.linspace(0.0, 1.0, ny, device=device).repeat_interleave(nx)
    rho_v = rho_top + (rho_bottom - rho_top) * v_frac
    masses = (rho_v * mesh.vertex_area).clamp(min=1e-6)
    mat = MaterialParams(rho=0.5 * (rho_top + rho_bottom), mu=mu, lam=lam, k_b=k_b, mu_f=0.0)

    # Initial perturbed state simulating mid-drape timestep
    g_vec = torch.tensor(GRAVITY, device=device, dtype=torch.float32)
    x0 = mesh.rest_x.clone()
    y_target = x0 + (h * h) * g_vec
    y_target[mesh.fixed_mask] = mesh.rest_x[mesh.fixed_mask]
    # Perturb interior slightly away from equilibrium for a rich 30-iter convergence curve
    x_init = x0.clone()
    x_init[:, 1] -= 0.02 * v_frac
    x_init[:, 2] += 0.015 * v_frac
    x_init[mesh.fixed_mask] = mesh.rest_x[mesh.fixed_mask]
    return mesh, masses, x_init, y_target, mat


def _estimate_hessian_diag(
    x: torch.Tensor,
    energy_fn,
    fixed_mask: torch.Tensor,
    masses: torch.Tensor,
    h: float,
    num_probes: int = 12,
) -> torch.Tensor:
    """Hutchinson-Rademacher positive Hessian diagonal estimate for Jacobi-PCG."""
    gen = torch.Generator(device=x.device)
    gen.manual_seed(999)
    diag = torch.zeros_like(x)
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        e = energy_fn(x_req)
        g = torch.autograd.grad(e, x_req, create_graph=True)[0]
        for _ in range(num_probes):
            z = torch.randint(0, 2, x.shape, generator=gen, device=x.device, dtype=x.dtype) * 2.0 - 1.0
            if fixed_mask.any():
                z = z.masked_fill(fixed_mask.unsqueeze(-1), 0.0)
            hz = torch.autograd.grad((g * z).sum(), x_req, retain_graph=True)[0]
            diag = diag + (z * hz).detach()
    diag = diag / float(num_probes)
    min_d = (masses / (h * h)).unsqueeze(-1)
    diag = torch.maximum(diag.abs(), min_d).clamp(min=1e-6)
    if fixed_mask.any():
        diag = diag.masked_fill(fixed_mask.unsqueeze(-1), 1.0)
    return diag


def _hvp(x: torch.Tensor, p: torch.Tensor, energy_fn, fixed_mask: torch.Tensor) -> torch.Tensor:
    with torch.enable_grad():
        x_req = x.detach().requires_grad_(True)
        e = energy_fn(x_req)
        g = torch.autograd.grad(e, x_req, create_graph=True)[0]
        hp = torch.autograd.grad((g * p).sum(), x_req, retain_graph=False)[0].detach()
    if fixed_mask.any():
        hp = hp.masked_fill(fixed_mask.unsqueeze(-1), 0.0)
    return hp


def run_nedo_solver(
    model: NeDOv1,
    x_init: torch.Tensor,
    energy_fn,
    csr: CSRGraph,
    fixed_mask: torch.Tensor,
    iters: int = 30,
) -> Dict[str, List[float]]:
    model.eval()
    x = x_init.clone().detach()
    n_v = x.shape[0]
    g_hist = torch.zeros((3, n_v, 3), device=x.device, dtype=x.dtype)
    dx_hist = torch.zeros((3, n_v, 3), device=x.device, dtype=x.dtype)
    s_prev = float(model.cfg.scale_init)

    energies: List[float] = []
    grad_norms: List[float] = []
    for _ in range(iters + 1):
        e, g = compute_potential_and_grad(x, energy_fn, fixed_mask=fixed_mask)
        energies.append(float(e.item()))
        grad_norms.append(float(torch.linalg.norm(g).item()))
        if len(energies) > iters:
            break
        with torch.no_grad():
            dx, s_new = model(
                g, g_hist, dx_hist,
                torch.tensor(s_prev, device=x.device, dtype=x.dtype),
                csr.col_idx, csr.dst_idx, csr.inv_deg,
            )
            if fixed_mask.any():
                dx = dx.masked_fill(fixed_mask.unsqueeze(-1), 0.0)
            x = x + dx
            g_hist = torch.stack([g, g_hist[0], g_hist[1]], dim=0)
            dx_hist = torch.stack([dx, dx_hist[0], dx_hist[1]], dim=0)
            s_prev = float(s_new.item())

    g0 = grad_norms[0] + 1e-12
    return {
        "energy": energies,
        "grad_norm": grad_norms,
        "rel_residual": [gn / g0 for gn in grad_norms],
    }


def run_gd_solver(
    x_init: torch.Tensor,
    energy_fn,
    fixed_mask: torch.Tensor,
    masses: torch.Tensor,
    h: float,
    iters: int = 30,
) -> Dict[str, List[float]]:
    """Gradient Descent with optimal Cauchy quadratic step + Armijo safeguard."""
    x = x_init.clone().detach()
    energies: List[float] = []
    grad_norms: List[float] = []
    for _ in range(iters + 1):
        e, g = compute_potential_and_grad(x, energy_fn, fixed_mask=fixed_mask)
        e_val = float(e.item())
        gn_val = float(torch.linalg.norm(g).item())
        energies.append(e_val)
        grad_norms.append(gn_val)
        if len(energies) > iters:
            break
        hg = _hvp(x, g, energy_fn, fixed_mask)
        denom = float((g * hg).sum().item())
        gg = float((g * g).sum().item())
        alpha = gg / max(denom, 1e-12) if denom > 0.0 else 1.0 / float((masses / (h * h)).max().item())
        alpha = min(alpha, 1.0)
        with torch.no_grad():
            for _ls in range(6):
                x_try = x - alpha * g
                if float(energy_fn(x_try).item()) <= e_val:
                    x = x_try
                    break
                alpha *= 0.5
    g0 = grad_norms[0] + 1e-12
    return {
        "energy": energies,
        "grad_norm": grad_norms,
        "rel_residual": [gn / g0 for gn in grad_norms],
    }


def run_jacobi_pcg_solver(
    x_init: torch.Tensor,
    energy_fn,
    fixed_mask: torch.Tensor,
    masses: torch.Tensor,
    h: float,
    iters: int = 30,
) -> Dict[str, List[float]]:
    """Nonlinear Jacobi-Preconditioned Conjugate Gradient (Polak-Ribière + HVP step)."""
    x = x_init.clone().detach()
    diag = _estimate_hessian_diag(x, energy_fn, fixed_mask, masses, h)
    inv_diag = 1.0 / diag

    energies: List[float] = []
    grad_norms: List[float] = []
    p: Optional[torch.Tensor] = None
    z_prev: Optional[torch.Tensor] = None
    g_prev: Optional[torch.Tensor] = None

    for _ in range(iters + 1):
        e, g = compute_potential_and_grad(x, energy_fn, fixed_mask=fixed_mask)
        e_val = float(e.item())
        gn_val = float(torch.linalg.norm(g).item())
        energies.append(e_val)
        grad_norms.append(gn_val)
        if len(energies) > iters:
            break

        z = inv_diag * g
        if p is None or g_prev is None or z_prev is None:
            p = -z
        else:
            denom_beta = float((g_prev * z_prev).sum().item())
            num_beta = float(((g - g_prev) * z).sum().item())
            beta = max(0.0, num_beta / (denom_beta + 1e-12))
            p = -z + beta * p
            if float((g * p).sum().item()) >= 0.0:
                p = -z

        hp = _hvp(x, p, energy_fn, fixed_mask)
        curv = float((p * hp).sum().item())
        slope = float((g * p).sum().item())
        alpha = (-slope / max(curv, 1e-12)) if curv > 1e-12 else 1e-3
        alpha = min(max(alpha, 0.0), 2.0)
        with torch.no_grad():
            accepted = False
            for _ls in range(6):
                x_try = x + alpha * p
                if float(energy_fn(x_try).item()) <= e_val:
                    x = x_try
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                p = None
        g_prev = g
        z_prev = z

    g0 = grad_norms[0] + 1e-12
    return {
        "energy": energies,
        "grad_norm": grad_norms,
        "rel_residual": [gn / g0 for gn in grad_norms],
    }


# --- Zero-Shot 3D Volumetric Tetrahedral Bar Twist Benchmark ---

def build_tet_bar_mesh(
    nx: int, ny: int, nz: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, CSRGraph]:
    """Build a 3D tetrahedral bar [0.2 x 0.2 x 1.0] split into 5 tets per hex cell."""
    xs = np.linspace(-0.1, 0.1, nx, dtype=np.float32)
    ys = np.linspace(-0.1, 0.1, ny, dtype=np.float32)
    zs = np.linspace(0.0, 1.0, nz, dtype=np.float32)
    verts = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                verts.append((xs[ix], ys[iy], zs[iz]))
    rest_x_np = np.asarray(verts, dtype=np.float32)

    def vid(ix: int, iy: int, iz: int) -> int:
        return (iz * ny + iy) * nx + ix

    tets: List[Tuple[int, int, int, int]] = []
    for iz in range(nz - 1):
        for iy in range(ny - 1):
            for ix in range(nx - 1):
                c000 = vid(ix, iy, iz)
                c100 = vid(ix + 1, iy, iz)
                c010 = vid(ix, iy + 1, iz)
                c110 = vid(ix + 1, iy + 1, iz)
                c001 = vid(ix, iy, iz + 1)
                c101 = vid(ix + 1, iy, iz + 1)
                c011 = vid(ix, iy + 1, iz + 1)
                c111 = vid(ix + 1, iy + 1, iz + 1)
                if (ix + iy + iz) % 2 == 0:
                    cell_tets = [
                        (c000, c100, c110, c101),
                        (c000, c110, c010, c011),
                        (c000, c001, c101, c011),
                        (c110, c101, c011, c111),
                        (c000, c110, c101, c011),
                    ]
                else:
                    cell_tets = [
                        (c000, c100, c010, c001),
                        (c100, c110, c010, c111),
                        (c100, c001, c101, c111),
                        (c010, c001, c011, c111),
                        (c100, c010, c001, c111),
                    ]
                for a, b, c, d in cell_tets:
                    # Ensure positive orientation det([b-a, c-a, d-a]) > 0
                    dm = np.stack([rest_x_np[b] - rest_x_np[a],
                                   rest_x_np[c] - rest_x_np[a],
                                   rest_x_np[d] - rest_x_np[a]], axis=1)
                    if np.linalg.det(dm) < 0.0:
                        tets.append((a, c, b, d))
                    else:
                        tets.append((a, b, c, d))

    tets_np = np.asarray(tets, dtype=np.int64)
    rest_x = torch.tensor(rest_x_np, dtype=torch.float32, device=device)
    tets_t = torch.tensor(tets_np, dtype=torch.long, device=device)

    x0 = rest_x[tets_t[:, 0]]
    dm = torch.stack(
        [rest_x[tets_t[:, 1]] - x0, rest_x[tets_t[:, 2]] - x0, rest_x[tets_t[:, 3]] - x0],
        dim=-1,
    )
    vols = (torch.linalg.det(dm).abs() / 6.0).clamp(min=1e-10)
    Bm = torch.linalg.inv(dm)

    masses = torch.zeros(rest_x.shape[0], device=device, dtype=torch.float32)
    rho_vol = 1000.0
    for c in range(4):
        masses.index_add_(0, tets_t[:, c], 0.25 * rho_vol * vols)
    csr = build_csr_from_simplices(rest_x.shape[0], tets_np).to(device)
    return rest_x, tets_t, Bm, vols, masses, csr


def tet_incremental_potential(
    x: torch.Tensor,
    y_target: torch.Tensor,
    masses: torch.Tensor,
    tets: torch.Tensor,
    Bm: torch.Tensor,
    vols: torch.Tensor,
    mu: float,
    lam: float,
    h: float,
) -> torch.Tensor:
    """3D Volumetric Stable Neo-Hookean (without log term) + Inertia."""
    diff_y = x - y_target
    e_in = (0.5 / (h * h)) * (masses * (diff_y * diff_y).sum(dim=-1)).sum()

    x0 = x.index_select(0, tets[:, 0])
    ds = torch.stack(
        [x.index_select(0, tets[:, 1]) - x0,
         x.index_select(0, tets[:, 2]) - x0,
         x.index_select(0, tets[:, 3]) - x0],
        dim=-1,
    )
    F_mat = torch.bmm(ds, Bm)  # [T, 3, 3]
    i2 = (F_mat * F_mat).sum(dim=(-2, -1))
    j_det = torch.linalg.det(F_mat)
    jm1 = j_det - 1.0
    psi = 0.5 * mu * (i2 - 3.0) - mu * jm1 + 0.5 * lam * (jm1 * jm1)
    return e_in + (vols * psi).sum()


def run_benchmarks(
    model: NeDOv1,
    device: torch.device,
    smoke: bool = False,
) -> Dict[str, Any]:
    """Run hanging-sheet (NeDO vs GD vs PCG), 100x stiffness/mass, and 3D tet twist."""
    iters = 30
    nx, ny = (8, 8) if smoke else (16, 16)
    h_bench = 1.0 / 60.0

    # 1. Hanging sheet convergence curve (Fig. 29a/b style)
    mesh, masses, x_init, y_target, mat = _make_hanging_sheet_problem(nx, ny, device, h=h_bench)

    def sheet_energy(x_in: torch.Tensor) -> torch.Tensor:
        return cloth_incremental_potential(x_in, y_target, masses, mesh, mat, h_bench, ctx=None)

    res_nedo = run_nedo_solver(model, x_init, sheet_energy, mesh.csr, mesh.fixed_mask, iters=iters)
    res_gd = run_gd_solver(x_init, sheet_energy, mesh.fixed_mask, masses, h_bench, iters=iters)
    res_pcg = run_jacobi_pcg_solver(x_init, sheet_energy, mesh.fixed_mask, masses, h_bench, iters=iters)

    # 2. 100x stiffness ratio generalization check (1x, 10x, 100x)
    stiffness_sweep: Dict[str, Any] = {}
    for mult in (1, 10, 100):
        m_s, ms_s, xi_s, yt_s, mat_s = _make_hanging_sheet_problem(
            nx, ny, device, mu=15.0 * mult, lam=30.0 * mult, k_b=1e-4 * mult, h=h_bench
        )
        e_fn_s = lambda xin, _yt=yt_s, _ms=ms_s, _m=m_s, _mt=mat_s: cloth_incremental_potential(
            xin, _yt, _ms, _m, _mt, h_bench, ctx=None
        )
        r_n = run_nedo_solver(model, xi_s, e_fn_s, m_s.csr, m_s.fixed_mask, iters=iters)
        stiffness_sweep[f"{mult}x"] = {
            "mu": mat_s.mu,
            "lam": mat_s.lam,
            "energy_init": r_n["energy"][0],
            "energy_final": r_n["energy"][-1],
            "energy_ratio": r_n["energy"][-1] / (abs(r_n["energy"][0]) + 1e-12),
            "final_rel_residual": r_n["rel_residual"][-1],
        }

    # 3. 100x mass ratio generalization check (heterogeneous 100x top-to-bottom mass gradient)
    mass_sweep: Dict[str, Any] = {}
    for ratio_m in (1, 10, 100):
        m_m, ms_m, xi_m, yt_m, mat_m = _make_hanging_sheet_problem(
            nx, ny, device, rho_top=0.1, rho_bottom=0.1 * ratio_m, h=h_bench
        )
        e_fn_m = lambda xin, _yt=yt_m, _ms=ms_m, _m=m_m, _mt=mat_m: cloth_incremental_potential(
            xin, _yt, _ms, _m, _mt, h_bench, ctx=None
        )
        r_n = run_nedo_solver(model, xi_m, e_fn_m, m_m.csr, m_m.fixed_mask, iters=iters)
        mass_sweep[f"{ratio_m}x"] = {
            "rho_min": 0.1,
            "rho_max": 0.1 * ratio_m,
            "energy_init": r_n["energy"][0],
            "energy_final": r_n["energy"][-1],
            "energy_ratio": r_n["energy"][-1] / (abs(r_n["energy"][0]) + 1e-12),
            "final_rel_residual": r_n["rel_residual"][-1],
        }

    # 4. Zero-shot volumetric tetrahedral bar twist check (trained ONLY on 2D cloth!)
    tx, ty, tz = (3, 3, 6) if smoke else (3, 3, 11)
    rest_tet, tets_t, Bm_tet, vols_tet, masses_tet, csr_tet = build_tet_bar_mesh(tx, ty, tz, device)
    fixed_tet = (rest_tet[:, 2] <= 1e-5) | (rest_tet[:, 2] >= 1.0 - 1e-5)

    # Apply 60-degree twist to z=1 end, linear twist initialization + slight perturbation
    twist_rad = math.radians(60.0)
    x_tet_init = rest_tet.clone()
    z_coord = rest_tet[:, 2]
    # Exact boundary twist at z=1, under-twisted interior so optimizer must resolve elastic shear
    ang = twist_rad * torch.where(z_coord >= 1.0 - 1e-5, torch.ones_like(z_coord), 0.35 * z_coord)
    ca, sa = torch.cos(ang), torch.sin(ang)
    x_tet_init[:, 0] = rest_tet[:, 0] * ca - rest_tet[:, 1] * sa
    x_tet_init[:, 1] = rest_tet[:, 0] * sa + rest_tet[:, 1] * ca
    y_tet_target = x_tet_init.clone()

    mu_tet, lam_tet, h_tet = 5e3, 1e4, 1.0 / 60.0

    def tet_energy(x_in: torch.Tensor) -> torch.Tensor:
        return tet_incremental_potential(
            x_in, y_tet_target, masses_tet, tets_t, Bm_tet, vols_tet, mu_tet, lam_tet, h_tet
        )

    tet_nedo = run_nedo_solver(model, x_tet_init, tet_energy, csr_tet, fixed_tet, iters=iters)
    tet_gd = run_gd_solver(x_tet_init, tet_energy, fixed_tet, masses_tet, h_tet, iters=iters)
    tet_pcg = run_jacobi_pcg_solver(x_tet_init, tet_energy, fixed_tet, masses_tet, h_tet, iters=iters)

    return {
        "hanging_sheet": {
            "num_vertices": int(nx * ny),
            "iters": iters,
            "nedo": res_nedo,
            "gd": res_gd,
            "jacobi_pcg": res_pcg,
        },
        "stiffness_generalization": stiffness_sweep,
        "mass_generalization": mass_sweep,
        "volumetric_tet_twist_zero_shot": {
            "num_vertices": int(rest_tet.shape[0]),
            "num_tets": int(tets_t.shape[0]),
            "twist_deg": 60.0,
            "nedo": tet_nedo,
            "gd": tet_gd,
            "jacobi_pcg": tet_pcg,
        },
    }


# =============================================================================
# 8. Eos Export: safetensors (FP32 + FP16), config.json, golden.json, report.json
# =============================================================================

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_golden_fixture(model: NeDOv1) -> Dict[str, Any]:
    """Generate deterministic Eos Go/WebGPU bit-parity CI golden test fixture.

    Includes mixed vertex degrees AND a degree-0 isolated vertex (vertex 11) so
    both CSR 1-ring aggregation and the deg==0 zero-branch are exercised.
    """
    model_cpu = NeDOv1(model.cfg)
    model_cpu.load_canonical_tensors(model.canonical_tensors(torch.float32))
    model_cpu.eval()

    # 12-vertex graph: vertices 0..10 form an irregular mesh patch, vertex 11 is degree 0
    tris = np.array(
        [
            [0, 1, 4], [1, 2, 5], [1, 5, 4], [2, 3, 5],
            [4, 5, 8], [4, 8, 7], [5, 6, 9], [5, 9, 8],
            [3, 6, 5], [7, 8, 10], [8, 9, 10],
        ],
        dtype=np.int64,
    )
    csr = build_csr_from_simplices(12, tris)

    gen = torch.Generator(device="cpu")
    gen.manual_seed(20260410)
    g_curr = torch.randn((12, 3), generator=gen, dtype=torch.float32) * 0.5
    g_hist = torch.randn((3, 12, 3), generator=gen, dtype=torch.float32) * 0.4
    dx_hist = torch.randn((3, 12, 3), generator=gen, dtype=torch.float32) * 1e-4
    s_prev = float(model.cfg.scale_init)

    with torch.no_grad():
        dx, s_new, d, l_val, rms = model_cpu.forward_detailed(
            g_curr, g_hist, dx_hist,
            torch.tensor(s_prev, dtype=torch.float32),
            csr.col_idx, csr.dst_idx, csr.inv_deg,
        )

        # Also check FP16 round-trip parity delta
        model_fp16_as_fp32 = NeDOv1(model.cfg)
        fp16_tensors = model.canonical_tensors(torch.float16)
        model_fp16_as_fp32.load_canonical_tensors({k: v.float() for k, v in fp16_tensors.items()})
        model_fp16_as_fp32.eval()
        dx_16, s_new_16, _, _, _ = model_fp16_as_fp32.forward_detailed(
            g_curr, g_hist, dx_hist,
            torch.tensor(s_prev, dtype=torch.float32),
            csr.col_idx, csr.dst_idx, csr.inv_deg,
        )
        fp16_max_abs_dx_err = float((dx - dx_16).abs().max().item())
        fp16_abs_s_err = float(abs(float(s_new.item()) - float(s_new_16.item())))

        # 3-step rollout parity sequence (verifies history shifting & s_prev chaining)
        multi_step: List[Dict[str, Any]] = []
        gh_roll = torch.zeros((3, 12, 3), dtype=torch.float32)
        dh_roll = torch.zeros((3, 12, 3), dtype=torch.float32)
        sp_roll = float(model.cfg.scale_init)
        for k in range(3):
            gk = torch.randn((12, 3), generator=gen, dtype=torch.float32) * (0.6 / (k + 1))
            dx_k, sn_k, d_k, l_k, rms_k = model_cpu.forward_detailed(
                gk, gh_roll, dh_roll,
                torch.tensor(sp_roll, dtype=torch.float32),
                csr.col_idx, csr.dst_idx, csr.inv_deg,
            )
            multi_step.append(
                {
                    "iter": k,
                    "s_prev": sp_roll,
                    "g_curr": gk.tolist(),
                    "rms": float(rms_k.item()),
                    "l": float(l_k.item()),
                    "s_new": float(sn_k.item()),
                    "dx": dx_k.tolist(),
                }
            )
            gh_roll = torch.stack([gk, gh_roll[0], gh_roll[1]], dim=0)
            dh_roll = torch.stack([dx_k, dh_roll[0], dh_roll[1]], dim=0)
            sp_roll = float(sn_k.item())

    return {
        "config": model.cfg.to_dict(),
        "num_verts": int(csr.num_vertices),
        "grad_curr": g_curr.reshape(-1).tolist(),
        "grad_hist": g_hist.reshape(-1).tolist(),
        "dx_hist": dx_hist.reshape(-1).tolist(),
        "scale_prev": s_prev,
        "csr_row_ptr": csr.row_ptr.tolist(),
        "csr_col_idx": csr.col_idx.tolist(),
        "expected_dx_pred": dx.reshape(-1).tolist(),
        "expected_scale": float(s_new.item()),
        "expected_rms": float(rms.item()),
        "expected_log_scale_delta": float(l_val.item()),
        "fp16_parity": {
            "max_abs_dx_diff": fp16_max_abs_dx_err,
            "abs_s_new_diff": fp16_abs_s_err,
        },
        "multi_step": multi_step,
    }


def export_eos_artifacts(
    model: NeDOv1,
    out_dir: Path,
    train_stats: Dict[str, Any],
    benchmarks: Dict[str, Any],
) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    h = model.cfg.latent_dim
    prefix = f"nedo-{h}"

    fp32_path = out_dir / f"{prefix}-fp32.safetensors"
    fp16_path = out_dir / f"{prefix}-fp16.safetensors"
    cfg_path = out_dir / f"{prefix}.config.json"
    golden_path = out_dir / f"{prefix}-golden.json"
    report_path = out_dir / f"{prefix}-report.json"

    meta_common = {
        "arch": model.cfg.arch,
        "latent_dim": str(h),
        "k_his": str(model.cfg.k_his),
        "input_dim": str(model.cfg.input_dim),
        "activation": model.cfg.activation,
        "layer_norm_eps": str(model.cfg.layernorm_eps),
        "scale_init": str(model.cfg.scale_init),
        "rms_eps": str(model.cfg.rms_eps),
        "max_log_scale_delta": str(model.cfg.max_log_scale_delta),
        "scale_min": str(model.cfg.scale_min),
        "scale_max": str(model.cfg.scale_max),
    }

    t_fp32 = model.canonical_tensors(torch.float32)
    t_fp16 = model.canonical_tensors(torch.float16)
    safetensors_save_file(t_fp32, str(fp32_path), metadata={**meta_common, "dtype": "fp32"})
    safetensors_save_file(t_fp16, str(fp16_path), metadata={**meta_common, "dtype": "fp16"})

    cfg_path.write_text(json.dumps(model.cfg.to_dict(), indent=2) + "\n", encoding="utf-8")

    golden = build_golden_fixture(model)
    golden_path.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")

    artifacts_meta = {
        fp32_path.name: {"bytes": fp32_path.stat().st_size, "sha256": sha256_file(fp32_path)},
        fp16_path.name: {"bytes": fp16_path.stat().st_size, "sha256": sha256_file(fp16_path)},
        cfg_path.name: {"bytes": cfg_path.stat().st_size, "sha256": sha256_file(cfg_path)},
        golden_path.name: {"bytes": golden_path.stat().st_size, "sha256": sha256_file(golden_path)},
    }
    report = {
        "arch": model.cfg.arch,
        "config": model.cfg.to_dict(),
        "train": train_stats,
        "benchmarks": benchmarks,
        "fp16_parity": golden["fp16_parity"],
        "artifacts": artifacts_meta,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    artifacts_meta[report_path.name] = {
        "bytes": report_path.stat().st_size,
        "sha256": sha256_file(report_path),
    }
    return artifacts_meta


# =============================================================================
# 9. CLI Entrypoint
# =============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Eos Unsupervised NeDO v1 Training & Benchmark Foundry"
    )
    p.add_argument("--latent-dim", type=int, default=96, help="Latent dim H (96 hero, 32 mobile)")
    p.add_argument("--steps", type=int, default=500000, help="Total training steps (default: 500000)")
    p.add_argument("--pool-size", type=int, default=12, help="Simulation pool size P (default: 12)")
    p.add_argument("--batch-size", type=int, default=8, help="Sampled batch size B per step (default: 8)")
    p.add_argument("--dt", type=float, default=1.0 / 300.0, help="Simulation timestep h (default: 1/300 s)")
    p.add_argument("--min-verts", type=int, default=400, help="Min procedural garment vertices (default: 400)")
    p.add_argument("--max-verts", type=int, default=4000, help="Max procedural garment vertices (default: 4000)")
    p.add_argument("--curriculum-interval", type=int, default=5000, help="Steps per rollout horizon unlock")
    p.add_argument("--lr-max", type=float, default=1e-4, help="Initial cosine LR (default: 1e-4)")
    p.add_argument("--lr-min", type=float, default=1e-7, help="Final cosine LR (default: 1e-7)")
    p.add_argument("--weight-decay", type=float, default=0.0, help="Weight decay (default: 0.0)")
    p.add_argument("--self-contact", action="store_true", help="Enable broadphase self-contact cubic penalty")
    p.add_argument("--obj-dir", type=str, default="", help="Optional directory of custom .obj garments")
    p.add_argument("--output-dir", type=str, default="./nedo_out", help="Output & checkpoint directory")
    p.add_argument("--checkpoint-every", type=int, default=2500, help="Save checkpoint every N steps")
    p.add_argument("--log-every", type=int, default=200, help="Log metrics every N steps")
    p.add_argument("--resume", action="store_true", help="Resume from checkpoint_latest if present")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile on CUDA")
    p.add_argument("--device", type=str, default="", help="cuda / cpu (auto-detected if omitted)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast 20-step end-to-end training + benchmark + export verification (<15s on CPU)",
    )
    args = p.parse_args(argv)

    if not args.device:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.smoke:
        args.steps = 20
        args.pool_size = 6
        args.batch_size = 4
        args.min_verts = 80
        args.max_verts = 160
        args.curriculum_interval = 10
        args.log_every = 5
        args.checkpoint_every = 20
        # Use a lively LR in 20-step smoke mode if the user kept default 1e-4 so loss drop is clearly observable
        if args.lr_max == 1e-4:
            args.lr_max = 1e-3
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    model, train_stats = train_nedo(args)

    print("[train_nedo] Running post-training benchmarks (hanging sheet, 100x stiffness/mass, 3D tet twist)...")
    t_b = time.perf_counter()
    benchmarks = run_benchmarks(model, torch.device(args.device), smoke=args.smoke)
    b_sec = time.perf_counter() - t_b

    artifacts = export_eos_artifacts(model, Path(args.output_dir), train_stats, benchmarks)

    hs = benchmarks["hanging_sheet"]
    tet = benchmarks["volumetric_tet_twist_zero_shot"]
    print(f"\n=== NeDO-{args.latent_dim} Summary (bench {b_sec:.2f}s) ===")
    print(
        f"Training: steps={train_stats['steps_completed']} "
        f"elapsed={train_stats['elapsed_sec']:.2f}s ({train_stats['steps_per_sec']:.1f} steps/s) "
        f"G_ratio: {train_stats['initial_energy_ratio_mean']:.4f} -> {train_stats['final_energy_ratio_mean']:.4f}"
    )
    print(
        f"Hanging sheet (30 iters, N={hs['num_vertices']}): "
        f"NeDO rel_res={hs['nedo']['rel_residual'][-1]:.4e} "
        f"(GD={hs['gd']['rel_residual'][-1]:.4e}, Jacobi-PCG={hs['jacobi_pcg']['rel_residual'][-1]:.4e})"
    )
    print(
        f"Stiffness 100x rel_res={benchmarks['stiffness_generalization']['100x']['final_rel_residual']:.4e} | "
        f"Mass 100x rel_res={benchmarks['mass_generalization']['100x']['final_rel_residual']:.4e}"
    )
    print(
        f"Zero-shot 3D tet twist (N={tet['num_vertices']}, T={tet['num_tets']}): "
        f"NeDO rel_res={tet['nedo']['rel_residual'][-1]:.4e} "
        f"(GD={tet['gd']['rel_residual'][-1]:.4e}, Jacobi-PCG={tet['jacobi_pcg']['rel_residual'][-1]:.4e})"
    )
    print("Exported artifacts:")
    for fname, info in artifacts.items():
        print(f"  - {fname}: {info['bytes']:,} bytes (sha256={info['sha256'][:16]}...)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
