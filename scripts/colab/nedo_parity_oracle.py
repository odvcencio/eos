#!/usr/bin/env python3
"""Dump PyTorch reference fixtures for the Eos native NeDO trainer.

The Go package runtime/nedo/nedotrain must match scripts/colab/train_nedo.py
numerically. This script calls the Python functions on small, seeded inputs and
writes JSON fixtures that the Go tests (energy_parity_test.go and the tests of
the other nedotrain files) compare against.

Usage:
    CUDA_VISIBLE_DEVICES= python scripts/colab/nedo_parity_oracle.py [--out DIR]

Conventions:
  * Arrays are flattened row-major lists.
  * Physics fixtures run in float64 on inputs that are written to the JSON
    unchanged, so Go sees the same numbers.
  * Network fixtures use weights and inputs rounded to short decimals so the
    files stay small; the decimals are the exact doubles that Python used.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_nedo as tn  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
F64 = torch.float64
CPU = torch.device("cpu")
G_VEC = np.array([0.0, -9.81, 0.0])


# ---------------------------------------------------------------- helpers

def flat(t) -> list:
    """Flatten a tensor or array to a list of Python floats (float64 values)."""
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().double().numpy()
    return np.asarray(t, dtype=np.float64).reshape(-1).tolist()


def flat_int(t) -> list:
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()
    return np.asarray(t, dtype=np.int64).reshape(-1).tolist()


def flat_bool01(t) -> list:
    if isinstance(t, torch.Tensor):
        t = t.detach().cpu().numpy()
    return np.asarray(t).astype(np.int64).reshape(-1).tolist()


def sig(values, digits: int):
    """Round to `digits` significant digits (keeps files small)."""
    return [float("%.*g" % (digits, v)) for v in values]


def f32_short(values):
    """float32 values as their shortest decimal (exact after a cast to float32)."""
    return [float(str(np.float32(v))) for v in np.asarray(values).reshape(-1)]


def dump(obj, out_dir: str, name: str, limit_kb: int = 300) -> None:
    path = os.path.join(out_dir, name)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, allow_nan=False)
    os.replace(tmp, path)  # tests running at the same time never see a missing file
    size = os.path.getsize(path)
    print(f"wrote {path} ({size / 1024:.1f} KB)")
    assert size < limit_kb * 1024, f"{name} is {size} bytes, over the {limit_kb} KB limit"


def mesh_to_f64(mesh: tn.ClothMeshData) -> tn.ClothMeshData:
    return dataclasses.replace(
        mesh,
        rest_x=mesh.rest_x.double(),
        Bm=mesh.Bm.double(),
        tri_areas=mesh.tri_areas.double(),
        vertex_area=mesh.vertex_area.double(),
        hinge_weight=mesh.hinge_weight.double(),
        hinge_rest_angle=mesh.hinge_rest_angle.double(),
        pin_local_offset=mesh.pin_local_offset.double(),
        free_mask_f=mesh.free_mask_f.double(),
    )


def mat_dict(mat: tn.MaterialParams) -> dict:
    return {
        "rho": mat.rho, "mu": mat.mu, "lam": mat.lam, "k_b": mat.k_b, "mu_f": mat.mu_f,
        "k_c": mat.k_c, "r_c": mat.r_c, "eps_v": mat.eps_v, "k_self": mat.k_self,
        "r_self": mat.r_self,
    }


def rel_close(a, b, tol, what):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = np.max(np.abs(a - b))
    scale = max(1.0, float(np.max(np.abs(b))))
    assert err <= tol * scale, f"{what}: max abs diff {err:.3e}, scale {scale:.3e}"


# ---------------------------------------------------------------- (a) model

def tensor_attr_map(model: tn.NeDOv1) -> dict:
    """Name -> parameter, the same mapping as NeDOv1.canonical_tensors."""
    return {
        "enc.w1": model.enc_w1, "enc.b1": model.enc_b1, "enc.w2": model.enc_w2, "enc.b2": model.enc_b2,
        "agg.ln.weight": model.agg_ln_weight, "agg.ln.bias": model.agg_ln_bias,
        "agg.w1": model.agg_w1, "agg.b1": model.agg_b1, "agg.w2": model.agg_w2, "agg.b2": model.agg_b2,
        "dir.ln.weight": model.dir_ln_weight, "dir.ln.bias": model.dir_ln_bias,
        "dir.w1": model.dir_w1, "dir.b1": model.dir_b1, "dir.w2": model.dir_w2, "dir.b2": model.dir_b2,
        "scale.ln.weight": model.scale_ln_weight, "scale.ln.bias": model.scale_ln_bias,
        "scale.w1": model.scale_w1, "scale.b1": model.scale_b1, "scale.w2": model.scale_w2,
        "scale.b2": model.scale_b2,
    }


def gen_model_grad(out_dir: str) -> None:
    torch.manual_seed(101)
    rng = np.random.default_rng(101)
    cfg = tn.NeDOConfig(latent_dim=16)
    model = tn.NeDOv1(cfg).double()
    attrs = tensor_attr_map(model)
    assert tuple(attrs) == tn.NeDOv1.TENSOR_KEYS
    with torch.no_grad():
        for name, p in attrs.items():
            if name.endswith((".b1", ".b2", ".bias", ".ln.weight")):
                p.add_(0.05 * torch.randn_like(p))
            # Round to 6 decimals: shorter files, and Go parses the identical double.
            p.copy_(torch.round(p * 1e6) / 1e6)

    tris = np.array(
        [[0, 1, 4], [1, 2, 5], [1, 5, 4], [2, 3, 5], [4, 5, 8], [4, 8, 7],
         [5, 6, 9], [5, 9, 8], [3, 6, 5], [7, 8, 10], [8, 9, 10]], dtype=np.int64)
    csr = tn.build_csr_from_simplices(12, tris)
    inv_deg = csr.inv_deg.double()
    n = 12

    def make_case(label, free_mask, s_prev, zero_hist=False, scale_b2=None):
        g_curr = np.round(rng.standard_normal((n, 3)) * 0.5, 6)
        g_hist = np.round(rng.standard_normal((3, n, 3)) * 0.4, 6)
        dx_hist = np.round(rng.standard_normal((3, n, 3)) * s_prev, 8)
        if zero_hist:
            g_hist = np.zeros_like(g_hist)
            dx_hist = np.zeros_like(dx_hist)
        upstream = np.round(rng.standard_normal((n, 3)), 6)
        fm = torch.tensor(free_mask, dtype=F64).unsqueeze(-1)

        saved = None
        if scale_b2 is not None:
            saved = model.scale_b2.detach().clone()
            with torch.no_grad():
                model.scale_b2.fill_(scale_b2)
        model.zero_grad()
        dx, s_new, _d, l_val, rms = model.forward_detailed(
            torch.tensor(g_curr, dtype=F64), torch.tensor(g_hist, dtype=F64),
            torch.tensor(dx_hist, dtype=F64), torch.tensor(s_prev, dtype=F64),
            csr.col_idx, csr.dst_idx, inv_deg)
        dx = dx * fm
        loss = (torch.tensor(upstream, dtype=F64) * dx).sum()
        loss.backward()
        grads = {}
        for name, p in attrs.items():
            grads[name] = sig(flat(p.grad if p.grad is not None else torch.zeros_like(p)), 7)
        if saved is not None:
            with torch.no_grad():
                model.scale_b2.copy_(saved)
        return {
            "label": label,
            "g_curr": flat(g_curr), "g_hist": flat(g_hist), "dx_hist": flat(dx_hist),
            "s_prev": s_prev, "free_mask": [int(v) for v in free_mask], "upstream": flat(upstream),
            "scale_b2_override": scale_b2,
            "dx": sig(flat(dx), 9), "s_new": float(s_new.detach()), "l": float(l_val.detach()),
            "rms": float(rms.detach()),
            "grads": grads,
        }

    ones = [1] * n
    fixed_some = [0 if i in (0, 3, 7) else 1 for i in range(n)]
    cases = []
    cases.append(make_case("generic", ones, 0.02))
    cases.append(make_case("fixed_vertices", fixed_some, 0.02))
    c = make_case("log_scale_clamp_high", ones, 0.02, scale_b2=5.0)
    assert c["l"] == cfg.max_log_scale_delta, c["l"]
    assert all(v == 0.0 for k in ("scale.w1", "scale.w2", "scale.b2") for v in c["grads"][k]), "scale head grad must be 0"
    cases.append(c)
    c = make_case("s_new_clamp_1e2", ones, 80.0, scale_b2=1.0)
    assert c["s_new"] == cfg.scale_max, c["s_new"]
    cases.append(c)
    cases.append(make_case("zero_history", ones, 0.02, zero_hist=True))

    obj = {
        "config": cfg.to_dict(),
        "weights": {k: flat(v) for k, v in attrs.items()},
        "row_ptr": flat_int(csr.row_ptr),
        "col_idx": flat_int(csr.col_idx),
        "cases": cases,
    }
    dump(obj, out_dir, "model_grad.json")


# ---------------------------------------------------------------- (b) meshes

def mesh_record(mesh: tn.ClothMeshData, pin_origin) -> dict:
    return {
        "name": mesh.name,
        "rest": flat(mesh.rest_x),
        "tris": flat_int(mesh.triangles),
        "fixed": flat_bool01(mesh.fixed_mask),
        "pin_mode": mesh.pin_mode,
        "pin_origin": list(pin_origin),
        "bm00": flat(mesh.Bm[:, 0, 0]),
        "bm01": flat(mesh.Bm[:, 0, 1]),
        "bm11": flat(mesh.Bm[:, 1, 1]),
        "tri_areas": flat(mesh.tri_areas),
        "vertex_area": flat(mesh.vertex_area),
        "hinges": flat_int(mesh.hinges),
        "hinge_weight": flat(mesh.hinge_weight),
        "hinge_rest_angle": flat(mesh.hinge_rest_angle),
        "row_ptr": flat_int(mesh.csr.row_ptr),
        "col_idx": flat_int(mesh.csr.col_idx),
    }


def gen_meshes(out_dir: str):
    cape = tn.generate_cape(np.random.default_rng(7), 80, 120)
    skirt = tn.generate_skirt(np.random.default_rng(8), 80, 120)
    cape_origin = [0.0, 1.44, 0.0]
    skirt_origin = [0.0, 0.96, 0.0]
    cape_bend = tn.precompute_cloth_mesh(
        "cape_nonflat_rest",
        cape.rest_x.numpy(), cape.triangles.numpy(), cape.fixed_mask.numpy(),
        pin_mode="collar", pin_origin=np.array(cape_origin, dtype=np.float32),
        flat_rest_bend=False)
    assert float(cape_bend.hinge_rest_angle.abs().max()) > 1e-3, "non-flat rest angles are all ~0"
    meshes = [cape, skirt, cape_bend]
    origins = [cape_origin, skirt_origin, cape_origin]
    dump([mesh_record(m, o) for m, o in zip(meshes, origins)], out_dir, "mesh_precompute.json")
    return meshes, origins


# ---------------------------------------------------------------- (c, d) cloth

def capsule_penalty_energy(x, ctx, mat) -> float:
    d, _, _ = tn.capsule_signed_distance(x, ctx.cap_a, ctx.cap_b, ctx.cap_r)
    pen = torch.clamp(mat.r_c - d, min=0.0)
    return float(mat.k_c * (pen ** 3).sum())


def floor_penalty_energy(x, ctx, mat) -> float:
    pen = torch.clamp(mat.r_c - (x[:, 1] - ctx.floor_y), min=0.0)
    return float(mat.k_c * (pen ** 3).sum())


def self_penalty_energy(x, ctx, mat) -> float:
    xi = x[ctx.self_pairs[:, 0]]
    xj = x[ctx.self_pairs[:, 1]]
    d = torch.sqrt(((xi - xj) ** 2).sum(-1) + 1e-12)
    pen = torch.clamp(mat.r_self - d, min=0.0)
    return float(mat.k_self * (pen ** 3).sum())


def gen_cloth(out_dir: str, meshes) -> None:
    rng = np.random.default_rng(2024)
    mat = tn.MaterialParams(rho=0.4, mu=12.0, lam=28.0, k_b=2e-3, mu_f=0.7, k_c=2e3,
                            r_c=0.005, eps_v=0.01, k_self=1e3, r_self=0.004)
    specs = [  # (mesh index, motion kind, h)
        (0, "walk", 1.0 / 300.0),
        (1, "kick", 1.0 / 60.0),
        (0, "spin", 1.0 / 60.0),
    ]
    cloth_cases, ctx_cases = [], []
    for mesh_idx, kind, h in specs:
        mesh32 = meshes[mesh_idx]
        mesh = mesh_to_f64(mesh32)
        n = mesh.rest_x.shape[0]
        fixed = mesh.fixed_mask.numpy()
        free_idx = np.nonzero(~fixed)[0]
        motion = tn.CharacterMotion(kind, speed=1.3, phase=0.8, amp=1.1, yaw_rate=-3.4, dir_angle=0.6)
        t = 0.3
        a_p, b_p, r_p, pelvis, collar, rot_y = motion.evaluate(t)
        a_n, b_n, r_n, _, _, _ = motion.evaluate(t + h)
        cap_a_prev, cap_b_prev = torch.tensor(a_p, dtype=F64), torch.tensor(b_p, dtype=F64)
        cap_a_next, cap_b_next = torch.tensor(a_n, dtype=F64), torch.tensor(b_n, dtype=F64)
        cap_r = torch.tensor(r_n, dtype=F64)
        assert np.array_equal(r_p, r_n)

        anchor = collar if mesh.pin_mode == "collar" else pelvis
        local = mesh.pin_local_offset.numpy()
        pin = local @ rot_y.astype(np.float64).T + anchor.astype(np.float64)
        phase = rng.uniform(0, 2 * math.pi, size=3)
        pert = 0.01 * np.sin(7.0 * pin + phase)  # smooth, ~1 cm
        x_prev_np = pin + np.where(fixed[:, None], 0.0, pert)

        # ~10% of free vertices sit 2 mm inside the nearest capsule (next-step capsules).
        n_cap = max(4, int(round(0.10 * len(free_idx))))
        chosen = rng.permutation(free_idx)
        cap_vs, floor_vs = chosen[:n_cap], chosen[n_cap:n_cap + 3]
        xt = torch.tensor(x_prev_np, dtype=F64)
        d_all, nrm_all, q_all = tn.capsule_signed_distance(xt, cap_a_next, cap_b_next, cap_r)
        for v in cap_vs:
            m = int(torch.argmin(d_all[v]))
            q = q_all[v, m].numpy()
            nn_ = nrm_all[v, m].numpy()
            x_prev_np[v] = q + nn_ * (float(cap_r[m]) - 0.002)
        for v in floor_vs:
            x_prev_np[v, 1] = 0.002
        x_prev = torch.tensor(x_prev_np, dtype=F64)

        g_vec = torch.tensor(G_VEC, dtype=F64)
        v_prev = torch.zeros_like(x_prev)
        a_prev = 0.5 * g_vec.expand(n, 3).clone()
        x_init, y_target = tn.vbd_adaptive_gravity_init(x_prev, v_prev, a_prev, h, g_vec)
        masses = mat.rho * mesh.vertex_area

        ctx = tn.build_contact_context(
            x_prev, x_init, cap_a_prev, cap_b_prev, cap_a_next, cap_b_next, cap_r, 0.0, mat,
            mesh.csr, enable_self_contact=False)
        assert ctx.fric_v_idx.numel() >= 5, f"only {ctx.fric_v_idx.numel()} friction contacts"
        assert ctx.fric_normal.dtype == F64 and ctx.fric_N.dtype == F64

        ctx_cases.append({
            "mesh": mesh_idx, "h": h, "material": mat_dict(mat),
            "x_prev": flat(x_prev), "x_init": flat(x_init),
            "cap_a_prev": flat(cap_a_prev), "cap_b_prev": flat(cap_b_prev),
            "cap_a_next": flat(cap_a_next), "cap_b_next": flat(cap_b_next),
            "cap_r": flat(cap_r), "floor_y": 0.0,
            "fric_v_idx": flat_int(ctx.fric_v_idx), "fric_normal": flat(ctx.fric_normal),
            "fric_N": flat(ctx.fric_N), "fric_ref_disp": flat(ctx.fric_ref_disp),
        })

        # Evaluation point: x_init plus 1 mm noise.
        x_np = x_init.numpy() + 1e-3 * rng.standard_normal((n, 3))
        # Put a few friction contacts in the quadratic (|u| < eps_u) branch.
        eps_u = max(mat.eps_v * h, 1e-7)
        seen = set()
        quad_done = 0
        for k, v in enumerate(ctx.fric_v_idx.tolist()):
            if v in seen or quad_done >= 3 or fixed[v]:
                continue
            seen.add(v)
            nk = ctx.fric_normal[k].numpy()
            tang = rng.standard_normal(3)
            tang -= tang.dot(nk) * nk
            tang *= 0.4 * eps_u / np.linalg.norm(tang)
            x_np[v] = ctx.fric_ref_disp[k].numpy() + tang + 1e-4 * nk
            quad_done += 1

        # Self-contact: 6 non-adjacent free pairs, moved to ~2 mm apart.
        row_ptr = mesh.csr.row_ptr.numpy()
        col_idx = mesh.csr.col_idx.numpy()
        used = set()
        pairs = []
        order = rng.permutation(free_idx)
        for i in order:
            if len(pairs) == 6:
                break
            if i in used:
                continue
            nbrs = set(col_idx[row_ptr[i]:row_ptr[i + 1]].tolist())
            for j in order[::-1]:
                if j == i or j in used or j in nbrs or fixed[j]:
                    continue
                pairs.append((int(i), int(j)))
                used.update((int(i), int(j)))
                break
        assert len(pairs) == 6
        for i, j in pairs:
            dvec = rng.standard_normal(3)
            dvec *= 0.002 / np.linalg.norm(dvec)
            x_np[j] = x_np[i] + dvec
        ctx.self_pairs = torch.tensor(pairs, dtype=torch.long)
        x = torch.tensor(x_np, dtype=F64)

        # Verify every term is active.
        e_cap = capsule_penalty_energy(x, ctx, mat)
        e_floor = floor_penalty_energy(x, ctx, mat)
        e_self = self_penalty_energy(x, ctx, mat)
        assert e_cap > 0.0 and e_floor > 0.0 and e_self > 0.0, (e_cap, e_floor, e_self)
        rel = x[ctx.fric_v_idx] - ctx.fric_ref_disp
        utan = rel - (rel * ctx.fric_normal).sum(-1, keepdim=True) * ctx.fric_normal
        un = torch.sqrt((utan ** 2).sum(-1) + 1e-20)
        n_quad = int((un < eps_u).sum())
        n_lin = int((un >= eps_u).sum())
        assert n_quad >= 1 and n_lin >= 1, (n_quad, n_lin)

        energy, grad = tn.cloth_energy_and_grad(x, y_target, masses, mesh, mat, h, ctx)
        e_auto_t = tn.cloth_incremental_potential(x, y_target, masses, mesh, mat, h, ctx)
        e_auto, g_auto = tn.compute_potential_and_grad(
            x, lambda xx: tn.cloth_incremental_potential(xx, y_target, masses, mesh, mat, h, ctx),
            mesh.fixed_mask)
        assert abs(float(energy) - float(e_auto)) <= 1e-6 * abs(float(e_auto)), (float(energy), float(e_auto))
        rel_close(grad.numpy(), g_auto.numpy(), 1e-6, "analytic vs autograd gradient")
        assert abs(float(e_auto_t) - float(e_auto)) < 1e-12 * abs(float(e_auto))
        e0, g0 = tn.cloth_energy_and_grad(x, y_target, masses, mesh, mat, h, None)
        e0a, g0a = tn.compute_potential_and_grad(
            x, lambda xx: tn.cloth_incremental_potential(xx, y_target, masses, mesh, mat, h, None),
            mesh.fixed_mask)
        assert abs(float(e0) - float(e0a)) <= 1e-6 * abs(float(e0a))
        rel_close(g0.numpy(), g0a.numpy(), 1e-6, "no-ctx analytic vs autograd gradient")
        print(f"  case {kind}: N={n} fric={ctx.fric_v_idx.numel()} (quad {n_quad}, lin {n_lin}) "
              f"E_cap={e_cap:.3e} E_floor={e_floor:.3e} E_self={e_self:.3e} E={float(energy):.6e}")

        cloth_cases.append({
            "kind": kind, "mesh": mesh_idx, "h": h, "material": mat_dict(mat),
            "masses": flat(masses), "x": flat(x), "y_target": flat(y_target),
            "cap_a": flat(cap_a_next), "cap_b": flat(cap_b_next), "cap_r": flat(cap_r),
            "floor_y": 0.0,
            "fric_v_idx": flat_int(ctx.fric_v_idx), "fric_normal": flat(ctx.fric_normal),
            "fric_N": flat(ctx.fric_N), "fric_ref_disp": flat(ctx.fric_ref_disp),
            "self_pairs": flat_int(ctx.self_pairs),
            "energy": float(energy), "grad": flat(grad),
            "energy_autograd": float(e_auto), "grad_autograd": flat(g_auto),
            "energy_no_ctx": float(e0), "grad_no_ctx": flat(g0),
        })
    dump({"cases": cloth_cases}, out_dir, "cloth_energy.json")
    dump({"cases": ctx_cases}, out_dir, "contact_context.json")


# ---------------------------------------------------------------- (e) tets

def gen_tet(out_dir: str) -> None:
    rng = np.random.default_rng(31)
    rest, tets, bm, vols, masses, _ = tn.build_tet_bar_mesh(3, 3, 4, CPU)
    rest64 = rest.double()
    ang = math.radians(20.0) * rest64[:, 2]  # linear twist, 20 degrees at z = 1
    ca, sa = torch.cos(ang), torch.sin(ang)
    x = rest64.clone()
    x[:, 0] = rest64[:, 0] * ca - rest64[:, 1] * sa
    x[:, 1] = rest64[:, 0] * sa + rest64[:, 1] * ca
    x = x + torch.tensor(1e-3 * rng.standard_normal(x.shape), dtype=F64)
    y_target = rest64.clone()
    mu, lam, h = 5e3, 1e4, 1.0 / 60.0
    masses64, bm64, vols64 = masses.double(), bm.double(), vols.double()
    x_req = x.clone().requires_grad_(True)
    e = tn.tet_incremental_potential(x_req, y_target, masses64, tets, bm64, vols64, mu, lam, h)
    g = torch.autograd.grad(e, x_req)[0]
    dump({
        "rest": flat(rest64), "tets": flat_int(tets), "masses": flat(masses64), "vols": flat(vols64),
        "bm": flat(bm64.reshape(-1, 9)), "x": flat(x), "y_target": flat(y_target),
        "mu": mu, "lam": lam, "h": h, "rho": 1000.0,
        "energy": float(e.detach()), "grad": flat(g),
    }, out_dir, "tet_energy.json")


# ---------------------------------------------------------------- (f) motion

def gen_motion(out_dir: str) -> None:
    param_sets = [
        dict(speed=1.3, phase=0.8, amp=1.1, yaw_rate=-3.4, dir_angle=0.6),
        dict(speed=0.9, phase=2.9, amp=0.8, yaw_rate=4.4, dir_angle=4.0),
    ]
    cases = []
    for kind in tn.MOTION_TYPES:
        for ps in param_sets:
            for t in (0.0, 0.13, 0.37, 0.9, 1.7, 2.6):
                m = tn.CharacterMotion(kind, **ps)
                a, b, r, pelvis, collar, rot = m.evaluate(t)
                cases.append({
                    "kind": kind, **ps, "t": t,
                    "cap_a": flat(a), "cap_b": flat(b), "cap_r": flat(r),
                    "pelvis": flat(pelvis), "collar": flat(collar), "rot_y": flat(rot),
                })
    assert len(cases) == 7 * 2 * 6
    dump({"cases": cases}, out_dir, "motion.json")


# ---------------------------------------------------------------- (g) optimizer

def gen_optimizer(out_dir: str) -> None:
    """Muon/AdamW fixtures in two files, 3 steps each.

    optimizer.json    {muon_momentum, ns_steps, weights0, run: weight_decay 0.0}
    optimizer_wd.json {weights0, run: weight_decay 0.01}
    (Two runs of 4 steps would not fit in 300 KB per file.) Inputs (initial
    weights, gradients) are rounded to short decimals, so Go starts from the
    same float32 values; weights after a step are rounded to 8 decimals.
    """
    torch.manual_seed(77)
    model = tn.NeDOv1(tn.NeDOConfig(latent_dim=16))
    attrs = tensor_attr_map(model)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.round(p * 1e6) / 1e6)
    init_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    lrs = [1e-3, 8e-4, 5e-4]

    def snapshot():
        return {k: [round(v, 8) for v in np.asarray(p.detach().numpy(), dtype=np.float64).reshape(-1).tolist()]
                for k, p in attrs.items()}

    def run(weight_decay: float, seed: int):
        model.load_state_dict(init_state)
        params = list(model.parameters())
        opt = tn.MuonAdamW(params, lr=1e-3, muon_momentum=0.95, ns_steps=5, weight_decay=weight_decay)
        gen = torch.Generator().manual_seed(seed)
        steps = []
        for lr in lrs:
            for pg in opt.param_groups:
                pg["lr"] = lr
            for p in params:
                # Gradients are inputs, so round them to 2 decimals (small files).
                p.grad = torch.round(torch.randn(p.shape, generator=gen) * 0.3 * 100.0) / 100.0
            gdict = {k: [round(v, 2) for v in p.grad.reshape(-1).tolist()] for k, p in attrs.items()}
            opt.step()
            steps.append({"lr": lr, "grads": gdict, "weights": snapshot()})
        return {"weight_decay": weight_decay, "steps": steps}

    weights0 = snapshot()
    dump({"muon_momentum": 0.95, "ns_steps": 5, "weights0": weights0,
          "run": run(0.0, 1001)}, out_dir, "optimizer.json")
    dump({"weights0": weights0, "run": run(0.01, 1002)}, out_dir, "optimizer_wd.json")


# ---------------------------------------------------------------- (h) benchmarks

def gen_bench(out_dir: str) -> None:
    torch.manual_seed(5)
    model = tn.NeDOv1(tn.NeDOConfig(latent_dim=16))
    weights = {k: f32_short(v.numpy()) for k, v in model.canonical_tensors(torch.float32).items()}
    bench = tn.run_benchmarks(model, CPU, smoke=True)
    dump({"weights": weights, "benchmarks": bench}, out_dir, "bench_nedo.json")


# ---------------------------------------------------------------- (i) helpers

def gen_sim_helpers(out_dir: str) -> None:
    rng = np.random.default_rng(55)
    out = {}

    # (1) vbd_adaptive_gravity_init
    n, h = 10, 1.0 / 60.0
    x_prev = rng.standard_normal((n, 3))
    v_prev = rng.standard_normal((n, 3))
    cvals = np.array([-0.6, -0.1, 0.0, 0.2, 0.5, 0.9, 1.0, 1.3, 2.0, 0.7])
    a_prev = cvals[:, None] * G_VEC[None, :] + rng.standard_normal((n, 3)) * np.array([1.0, 0.0, 1.0])
    x_init, y_target = tn.vbd_adaptive_gravity_init(
        torch.tensor(x_prev), torch.tensor(v_prev), torch.tensor(a_prev), h, torch.tensor(G_VEC))
    out["vbd_init"] = {
        "h": h, "g_vec": flat(G_VEC), "x_prev": flat(x_prev), "v_prev": flat(v_prev),
        "a_prev": flat(a_prev), "x_init": flat(x_init), "y_target": flat(y_target),
    }

    # (2) _push_out_of_capsules
    n = 14
    cap_a = np.array([[0.0, 0.5, 0.0], [0.3, 0.9, 0.1], [-0.2, 0.3, 0.2]])
    cap_b = np.array([[0.0, 1.1, 0.0], [0.3, 0.9, 0.5], [0.2, 0.4, 0.2]])
    cap_r = np.array([0.15, 0.08, 0.06])
    x = np.column_stack([rng.uniform(-0.4, 0.4, n), rng.uniform(-0.01, 1.2, n), rng.uniform(-0.3, 0.6, n)])
    x[:4] = np.array([cap_a[0] + [0.05, 0.1, 0.02], cap_a[1] + [0.02, 0.0, 0.1],
                      cap_a[2] + [0.0, 0.01, 0.01], cap_b[0] + [0.0, -0.05, 0.1]])
    x[4:7, 1] = [-0.02, 0.003, 0.008]
    fixed = np.zeros(n, dtype=bool)
    fixed[[1, 5, 9]] = True
    floor_y, margin = 0.0, 0.01
    x_out = tn._push_out_of_capsules(
        torch.tensor(x), torch.tensor(fixed), torch.tensor(cap_a), torch.tensor(cap_b),
        torch.tensor(cap_r), floor_y, margin)
    assert float(np.abs(x_out.numpy() - x).max()) > 1e-3
    assert np.array_equal(x_out.numpy()[fixed], x[fixed])
    out["push_out"] = {
        "x": flat(x), "fixed": flat_bool01(fixed), "cap_a": flat(cap_a), "cap_b": flat(cap_b),
        "cap_r": flat(cap_r), "floor_y": floor_y, "margin": margin, "passes": 3, "x_out": flat(x_out),
    }

    # (3) active_horizon_window
    steps = [0, 4999, 5000, 24999, 25000, 30000, 39999, 100000]
    out["horizon_window"] = {
        "interval": 5000, "max_window": 6, "steps": steps,
        "windows": [list(tn.active_horizon_window(s, 5000, 6)) for s in steps],
    }

    # (4) cosine_lr
    csteps = [0, 10, 49, 50, 500, 999]
    out["cosine_lr"] = {
        "total": 1000, "lr_max": 1e-3, "lr_min": 1e-6, "warmup": 50, "steps": csteps,
        "lr": [tn.cosine_lr(s, 1000, 1e-3, 1e-6, 50) for s in csteps],
    }
    dump(out, out_dir, "sim_helpers.json")


# ---------------------------------------------------------------- main

def check_bundle(bundle_dir: str) -> int:
    """Check a trained bundle (from `eos-nedo train` or train_nedo.py) with PyTorch.

    1. Load nedo-H-fp32.safetensors into the PyTorch NeDOv1 and replay
       nedo-H-golden.json (single step and the multi_step rollout).
    2. Rerun the PyTorch benchmarks on those weights and compare the NeDO
       curves with nedo-H-report.json.
    Returns 0 when both agree, 1 otherwise.
    """
    import glob
    from safetensors.torch import load_file

    paths = sorted(glob.glob(os.path.join(bundle_dir, "nedo-*-fp32.safetensors")))
    if len(paths) != 1:
        print(f"check-bundle: want exactly one nedo-*-fp32.safetensors in {bundle_dir}, found {len(paths)}")
        return 1
    prefix = paths[0][: -len("-fp32.safetensors")]
    tensors = load_file(paths[0])
    latent = int(tensors["enc.w1"].shape[0])
    model = tn.NeDOv1(tn.NeDOConfig(latent_dim=latent))
    model.load_canonical_tensors({k: v.float() for k, v in tensors.items()})
    model.eval()
    with open(prefix + "-golden.json", encoding="utf-8") as f:
        golden = json.load(f)
    n = int(golden["num_verts"])
    row_ptr = np.asarray(golden["csr_row_ptr"], dtype=np.int64)
    col_idx = torch.tensor(golden["csr_col_idx"], dtype=torch.long)
    deg = row_ptr[1:] - row_ptr[:-1]
    dst_idx = torch.tensor(np.repeat(np.arange(n), deg), dtype=torch.long)
    inv_deg = torch.tensor(np.where(deg > 0, 1.0 / np.maximum(deg, 1), 0.0), dtype=torch.float32).unsqueeze(-1)

    def forward(g_curr, g_hist, dx_hist, s_prev):
        with torch.no_grad():
            return model.forward_detailed(
                g_curr, g_hist, dx_hist, torch.tensor(s_prev, dtype=torch.float32), col_idx, dst_idx, inv_deg
            )

    ok = True
    f32 = lambda v, shape: torch.tensor(v, dtype=torch.float32).reshape(shape)
    dx, s_new, _, l_val, rms = forward(
        f32(golden["grad_curr"], (n, 3)), f32(golden["grad_hist"], (-1, n, 3)),
        f32(golden["dx_hist"], (-1, n, 3)), golden["scale_prev"],
    )
    want = f32(golden["expected_dx_pred"], (n, 3))
    ref = float(want.abs().max())
    rel = float((dx - want).abs().max()) / ref
    s_rel = abs(float(s_new) - golden["expected_scale"]) / golden["expected_scale"]
    print(f"check-bundle: golden single step: max|dx diff| / max|dx| = {rel:.3e}, s_new rel diff = {s_rel:.3e}")
    ok &= rel < 1e-4 and s_rel < 1e-5

    gh = torch.zeros((3, n, 3)); dh = torch.zeros((3, n, 3))
    for step in golden.get("multi_step", []):
        gk = f32(step["g_curr"], (n, 3))
        dx_k, sn_k, _, _, _ = forward(gk, gh, dh, step["s_prev"])
        want_k = f32(step["dx"], (n, 3))
        rel_k = float((dx_k - want_k).abs().max()) / float(want_k.abs().max())
        s_rel_k = abs(float(sn_k) - step["s_new"]) / step["s_new"]
        print(f"check-bundle: golden rollout iter {step['iter']}: dx rel diff = {rel_k:.3e}, s_new rel diff = {s_rel_k:.3e}")
        ok &= rel_k < 1e-4 and s_rel_k < 1e-5
        gh = torch.stack([gk, gh[0], gh[1]], dim=0)
        dh = torch.stack([want_k, dh[0], dh[1]], dim=0)

    with open(prefix + "-report.json", encoding="utf-8") as f:
        report = json.load(f)
    smoke = report["benchmarks"]["hanging_sheet"]["num_vertices"] == 64
    bench = tn.run_benchmarks(model, torch.device("cpu"), smoke=smoke)
    for key in ("hanging_sheet", "volumetric_tet_twist_zero_shot"):
        got = np.asarray(bench[key]["nedo"]["energy"])
        ref_e = np.asarray(report["benchmarks"][key]["nedo"]["energy"])
        e_rel = float(np.max(np.abs(got - ref_e) / np.maximum(np.abs(ref_e), 1e-12)))
        rr_py = bench[key]["nedo"]["rel_residual"][-1]
        rr_rep = report["benchmarks"][key]["nedo"]["rel_residual"][-1]
        print(f"check-bundle: {key}: NeDO energy curve max rel diff = {e_rel:.3e}; final rel_residual PyTorch {rr_py:.4e} vs report {rr_rep:.4e}")
        ok &= e_rel < 1e-2  # PyTorch runs the solve in float32, the Go trainer in float64
    print("check-bundle: PASS" if ok else "check-bundle: FAIL")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "runtime", "nedo", "nedotrain", "testdata"))
    ap.add_argument("--check-bundle", default="", metavar="DIR",
                    help="do not write fixtures; check a trained bundle directory with PyTorch instead")
    args = ap.parse_args()
    torch.set_num_threads(2)
    if args.check_bundle:
        return check_bundle(args.check_bundle)
    os.makedirs(args.out, exist_ok=True)

    gen_model_grad(args.out)
    meshes, _ = gen_meshes(args.out)
    gen_cloth(args.out, meshes)
    gen_tet(args.out)
    gen_motion(args.out)
    gen_optimizer(args.out)
    gen_bench(args.out)
    gen_sim_helpers(args.out)
    print("all fixtures written")
    return 0


if __name__ == "__main__":
    sys.exit(main())
