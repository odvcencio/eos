#!/usr/bin/env python3
"""Verify Eos Go NemotronH CPU reference (model_cpu.go) against PyTorch FP32 reference.

Compares all 5 core modules to < 1e-5 max_abs error:
  1. NemotronHRMSNorm
  2. MambaRMSNormGated (norm_before_gate=False, group_size=inter/n_groups)
  3. NemotronHMamba2Mixer (SSD chunk prefill AND single-step decode + conv1d + states)
  4. NemotronHTopkRouter (sigmoid + e_score_correction_bias + group top-k + norm + scale)
  5. NemotronHMOE (2-matrix ReLU^2 routed + shared expert, sparse vs dense)
  6. NemotronHAttention (NoPE GQA, causal SDPA)
"""

import json
import math
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F


def ref_rmsnorm(x, weight, eps):
    x_f = x.float()
    var = x_f.pow(2).mean(-1, keepdim=True)
    return (weight.float() * x_f * torch.rsqrt(var + eps)).float()


def ref_mamba_rmsnorm_gated(x, z, weight, group_size, eps):
    # norm_before_gate=False: silu(z) * x THEN per-group RMSNorm * weight
    orig = x.shape
    x = x.float()
    if z is not None:
        x = x * F.silu(z.float())
    n_groups = orig[-1] // group_size
    xg = x.view(*orig[:-1], n_groups, group_size)
    var = xg.pow(2).mean(-1, keepdim=True)
    out = xg * torch.rsqrt(var + eps)
    return (out.view(*orig) * weight.float()).float()


def ref_segment_sum(x):
    chunk_size = x.size(-1)
    x = x[..., None].expand(*x.size(), chunk_size)
    mask_strict = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=-1)
    x = x.masked_fill(~mask_strict, 0)
    ss = torch.cumsum(x, dim=-2)
    mask_incl = torch.tril(torch.ones(chunk_size, chunk_size, dtype=torch.bool), diagonal=0)
    return ss.masked_fill(~mask_incl, -torch.inf)


def ref_mamba2_prefill(
    hidden, in_proj_w, conv_w, conv_b, dt_bias, A_log, D, norm_w, out_proj_w,
    num_heads, head_dim, state_size, n_groups, conv_kernel, chunk_size, eps
):
    seq_len = hidden.shape[0]
    inter = num_heads * head_dim
    conv_dim = inter + 2 * n_groups * state_size
    proj = F.linear(hidden, in_proj_w)
    gate, xbc, dt = torch.split(proj, [inter, conv_dim, num_heads], dim=-1)

    # Save conv state (last conv_kernel raw frames, left-padded)
    xbc_t = xbc.unsqueeze(0).transpose(1, 2)  # [1, conv_dim, seq]
    pad_l = max(0, conv_kernel - seq_len)
    conv_state = F.pad(xbc_t, (pad_l, 0))[..., -conv_kernel:].squeeze(0)

    # Causal depthwise conv1d + bias + SiLU
    conv_out = F.conv1d(xbc_t, conv_w.unsqueeze(1), bias=conv_b, padding=conv_kernel - 1, groups=conv_dim)
    xbc_act = F.silu(conv_out[..., :seq_len].transpose(1, 2).squeeze(0))

    x, B, C = torch.split(xbc_act, [inter, n_groups * state_size, n_groups * state_size], dim=-1)

    # SSD matching /tmp/hf_modeling_nemotron_h.py lines 620-696
    A = -torch.exp(A_log.float())
    dt = F.softplus(dt + dt_bias).clamp(min=0.0)
    x = x.view(1, seq_len, num_heads, head_dim).float()
    B = B.view(1, seq_len, n_groups, state_size).float().repeat_interleave(num_heads // n_groups, dim=2)
    C = C.view(1, seq_len, n_groups, state_size).float().repeat_interleave(num_heads // n_groups, dim=2)
    dt = dt.unsqueeze(0)

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    x_pad = F.pad(x, (0, 0, 0, 0, 0, pad_size))
    D_res = D[..., None] * x_pad

    x_dt = x_pad * F.pad(dt, (0, 0, 0, pad_size))[..., None]
    A_dt = A * F.pad(dt, (0, 0, 0, pad_size))
    B_pad = F.pad(B, (0, 0, 0, 0, 0, pad_size))
    C_pad = F.pad(C, (0, 0, 0, 0, 0, pad_size))

    nc = (seq_len + pad_size) // chunk_size
    x_c = x_dt.view(1, nc, chunk_size, num_heads, head_dim)
    A_c = A_dt.view(1, nc, chunk_size, num_heads).permute(0, 3, 1, 2)
    B_c = B_pad.view(1, nc, chunk_size, num_heads, state_size)
    C_c = C_pad.view(1, nc, chunk_size, num_heads, state_size)

    A_cumsum = torch.cumsum(A_c, dim=-1)
    L = torch.exp(ref_segment_sum(A_c))
    G = (C_c[:, :, :, None, :, :] * B_c[:, :, None, :, :, :]).sum(dim=-1)
    M = (G[..., None] * L.permute(0, 2, 3, 4, 1)[..., None]).sum(dim=-1)
    Y_diag = (M[..., None] * x_c[:, :, None]).sum(dim=3)

    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)
    B_decay = B_c * decay_states.permute(0, -2, -1, 1)[..., None]
    states = (B_decay[..., None, :] * x_c[..., None]).sum(dim=2)

    prev = torch.zeros_like(states[:, :1])
    states = torch.cat([prev, states], dim=1)
    decay_chunk = torch.exp(ref_segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))).transpose(1, 3)
    new_states = (decay_chunk[..., None, None] * states[:, :, None, ...]).sum(dim=1)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    state_decay_out = torch.exp(A_cumsum).permute(0, 2, 3, 1)
    Y_off = (C_c[..., None, :] * states[:, :, None, ...]).sum(-1) * state_decay_out[..., None]
    y = (Y_diag + Y_off).reshape(1, -1, num_heads, head_dim) + D_res
    y = y[:, :seq_len, :, :].reshape(seq_len, inter)

    normed = ref_mamba_rmsnorm_gated(y, gate, norm_w, inter // n_groups, eps)
    out = F.linear(normed, out_proj_w)
    return out, conv_state, final_state.squeeze(0)


def ref_mamba2_step(
    hidden_tok, conv_state, ssm_state, in_proj_w, conv_w, conv_b, dt_bias, A_log, D, norm_w, out_proj_w,
    num_heads, head_dim, state_size, n_groups, eps
):
    inter = num_heads * head_dim
    conv_dim = inter + 2 * n_groups * state_size
    proj = F.linear(hidden_tok, in_proj_w)
    gate, xbc, dt = torch.split(proj, [inter, conv_dim, num_heads], dim=-1)

    cs = conv_state.roll(shifts=-1, dims=-1)
    cs[:, -1] = xbc
    xbc_act = F.silu((cs * conv_w).sum(dim=-1) + conv_b)
    x, B, C = torch.split(xbc_act, [inter, n_groups * state_size, n_groups * state_size], dim=-1)

    dt = F.softplus(dt + dt_bias).clamp(min=0.0)
    A = -torch.exp(A_log.float())
    dA = torch.exp(dt[:, None, None] * A[:, None, None])
    B_exp = B.view(n_groups, state_size).repeat_interleave(num_heads // n_groups, dim=0)
    C_exp = C.view(n_groups, state_size).repeat_interleave(num_heads // n_groups, dim=0)
    x_h = x.view(num_heads, head_dim)
    new_ssm = ssm_state * dA + dt[:, None, None] * B_exp[:, None, :] * x_h[:, :, None]
    y = (new_ssm * C_exp[:, None, :]).sum(dim=-1) + x_h * D[:, None]
    normed = ref_mamba_rmsnorm_gated(y.reshape(inter), gate, norm_w, inter // n_groups, eps)
    out = F.linear(normed, out_proj_w)
    return out, cs, new_ssm


def ref_router(hidden, weight, bias, top_k, n_group, topk_group, norm_topk_prob, scaling):
    n_experts = weight.shape[0]
    logits = F.linear(hidden.float(), weight.float())
    scores = torch.sigmoid(logits)
    choice = scores + bias.unsqueeze(0)
    group_scores = choice.view(-1, n_group, n_experts // n_group).topk(2, dim=-1)[0].sum(dim=-1)
    g_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=True)[1]
    g_mask = torch.zeros_like(group_scores).scatter_(1, g_idx, 1.0)
    s_mask = g_mask.unsqueeze(-1).expand(-1, n_group, n_experts // n_group).reshape(-1, n_experts)
    choice = choice.masked_fill(~s_mask.bool(), 0.0)
    topk_idx = torch.topk(choice, k=top_k, dim=-1, sorted=True)[1]
    topk_w = scores.gather(1, topk_idx)
    if norm_topk_prob:
        topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
    topk_w = topk_w * scaling
    return topk_idx, topk_w


def ref_mlp(x, up_w, down_w):
    return F.linear(F.relu(F.linear(x, up_w)).pow(2), down_w)


def ref_moe(hidden, router_w, router_b, experts_up, experts_down, shared_up, shared_down,
            top_k, n_group, topk_group, norm_topk_prob, scaling):
    idx, w = ref_router(hidden, router_w, router_b, top_k, n_group, topk_group, norm_topk_prob, scaling)
    out = torch.zeros_like(hidden)
    for t in range(hidden.shape[0]):
        for k in range(top_k):
            ei = int(idx[t, k].item())
            ew = w[t, k]
            out[t] = out[t] + ew * ref_mlp(hidden[t], experts_up[ei], experts_down[ei])
    out = out + ref_mlp(hidden, shared_up, shared_down)
    return out, idx, w


def ref_attention(hidden, q_w, k_w, v_w, o_w, n_heads, n_kv, head_dim):
    seq_len = hidden.shape[0]
    q = F.linear(hidden, q_w).view(1, seq_len, n_heads, head_dim).transpose(1, 2)
    k = F.linear(hidden, k_w).view(1, seq_len, n_kv, head_dim).transpose(1, 2)
    v = F.linear(hidden, v_w).view(1, seq_len, n_kv, head_dim).transpose(1, 2)
    rep = n_heads // n_kv
    k = k.repeat_interleave(rep, dim=1)
    v = v.repeat_interleave(rep, dim=1)
    y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    y = y.transpose(1, 2).contiguous().view(seq_len, n_heads * head_dim)
    return F.linear(y, o_w)


def max_abs(a, b):
    return float((a.float() - b.float()).abs().max().item())


def main():
    torch.set_default_dtype(torch.float32)
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with tempfile.TemporaryDirectory() as td:
        fix_path = os.path.join(td, "nemotronh_fixture.json")
        env = os.environ.copy()
        env["EOS_EXPORT_FIXTURE"] = fix_path
        env["TMPDIR"] = "/tmp"
        env["CGO_ENABLED"] = "0"
        subprocess.run(
            ["go", "test", "-run", "TestExportParityFixture", "./runtime/nemotronh"],
            cwd=repo_root, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        with open(fix_path, "r") as f:
            fx = json.load(f)

    t = lambda k: torch.tensor(k, dtype=torch.float32)
    errors = {}

    # 1. NemotronHRMSNorm
    rn = fx["rmsnorm"]
    py_rn = ref_rmsnorm(t(rn["x"]).view(rn["seq"], rn["hidden"]), t(rn["w"]), rn["eps"])
    go_rn = t(rn["out"]).view(rn["seq"], rn["hidden"])
    errors["NemotronHRMSNorm"] = max_abs(py_rn, go_rn)

    # 2. MambaRMSNormGated
    gm = fx["gated_norm"]
    py_gn = ref_mamba_rmsnorm_gated(
        t(gm["x"]).view(gm["seq"], gm["inter"]),
        t(gm["z"]).view(gm["seq"], gm["inter"]),
        t(gm["w"]), gm["group"], gm["eps"]
    )
    go_gn = t(gm["out"]).view(gm["seq"], gm["inter"])
    errors["MambaRMSNormGated"] = max_abs(py_gn, go_gn)

    # 3. NemotronHMamba2Mixer (prefill SSD + 1 decode step)
    m2 = fx["mamba2"]
    H, HD, N, G, K, Q = m2["num_heads"], m2["head_dim"], m2["state_size"], m2["n_groups"], m2["conv_kernel"], m2["chunk_size"]
    hid = m2["hidden"]
    inter = H * HD
    conv_dim = inter + 2 * G * N
    in_proj_dim = inter + conv_dim + H
    py_p_out, py_cs, py_ss = ref_mamba2_prefill(
        t(m2["x"]).view(m2["seq"], hid),
        t(m2["in_proj_w"]).view(in_proj_dim, hid),
        t(m2["conv_w"]).view(conv_dim, K),
        t(m2["conv_b"]),
        t(m2["dt_bias"]),
        t(m2["a_log"]),
        t(m2["d"]),
        t(m2["norm_w"]),
        t(m2["out_proj_w"]).view(hid, inter),
        H, HD, N, G, K, Q, m2["eps"]
    )
    errors["Mamba2_PrefillSSD_Out"] = max_abs(py_p_out, t(m2["prefill_out"]).view(m2["seq"], hid))
    errors["Mamba2_PrefillSSD_ConvState"] = max_abs(py_cs, t(m2["conv_state"]).view(conv_dim, K))
    errors["Mamba2_PrefillSSD_SSMState"] = max_abs(py_ss, t(m2["ssm_state"]).view(H, HD, N))

    py_s_out, py_s_cs, py_s_ss = ref_mamba2_step(
        t(m2["step_x"]), py_cs, py_ss,
        t(m2["in_proj_w"]).view(in_proj_dim, hid),
        t(m2["conv_w"]).view(conv_dim, K),
        t(m2["conv_b"]),
        t(m2["dt_bias"]),
        t(m2["a_log"]),
        t(m2["d"]),
        t(m2["norm_w"]),
        t(m2["out_proj_w"]).view(hid, inter),
        H, HD, N, G, m2["eps"]
    )
    errors["Mamba2_Step_Out"] = max_abs(py_s_out, t(m2["step_out"]))
    errors["Mamba2_Step_SSMState"] = max_abs(py_s_ss, t(m2["step_ssm_state"]).view(H, HD, N))

    # 4 & 5. NemotronHTopkRouter + NemotronHMOE
    me = fx["moe"]
    mh, mi, ms = me["hidden"], me["inter"], me["shared_inter"]
    E = me["n_experts"]
    py_moe, py_idx, py_w = ref_moe(
        t(me["x"]).view(me["seq"], mh),
        t(me["router_w"]).view(E, mh),
        t(me["router_b"]),
        [t(u).view(mi, mh) for u in me["experts_up"]],
        [t(d).view(mh, mi) for d in me["experts_down"]],
        t(me["shared_up"]).view(ms, mh),
        t(me["shared_down"]).view(mh, ms),
        me["top_k"], me["n_group"], me["topk_group"], me["norm_topk_prob"], me["scaling"]
    )
    go_idx = torch.tensor(me["router_idx"], dtype=torch.long).view(me["seq"], me["top_k"])
    go_w = t(me["router_w_out"]).view(me["seq"], me["top_k"])
    idx_match = bool(torch.equal(py_idx, go_idx))
    errors["NemotronHTopkRouter_Weights"] = max_abs(py_w, go_w)
    errors["NemotronHMOE_Dense"] = max_abs(py_moe, t(me["dense_out"]).view(me["seq"], mh))
    errors["NemotronHMOE_Sparse"] = max_abs(py_moe, t(me["sparse_out"]).view(me["seq"], mh))

    # 6. NemotronHAttention (NoPE GQA)
    at = fx["attention"]
    ah, nq, nk, ad = at["hidden"], at["num_heads"], at["num_kv"], at["head_dim"]
    py_at = ref_attention(
        t(at["x"]).view(at["seq"], ah),
        t(at["q_w"]).view(nq * ad, ah),
        t(at["k_w"]).view(nk * ad, ah),
        t(at["v_w"]).view(nk * ad, ah),
        t(at["o_w"]).view(ah, nq * ad),
        nq, nk, ad
    )
    errors["NemotronHAttention_NoPE_GQA"] = max_abs(py_at, t(at["out"]).view(at["seq"], ah))

    tol = 1e-5
    print(f"Router indices exact match: {idx_match}")
    failed = not idx_match
    for name, err in errors.items():
        status = "PASS" if err < tol else "FAIL"
        print(f"  [{status}] {name:32s} max_abs = {err:.3e}")
        if err >= tol:
            failed = True
    if failed:
        sys.exit(1)
    print(f"ALL {len(errors)} PyTorch vs Go NemotronH FP32 checks PASSED (< {tol:.0e})")


if __name__ == "__main__":
    main()
