"""Deployment arithmetic ablation. Does not change training or the original Q4 control."""

import numpy as np


def unpacked_weights(x, levels, group=64):
    # A group is independent within a row, including the last partial group.
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all() or levels not in (7, 127):
        raise ValueError("need a finite weight matrix and four or eight bits")
    rows, cols = a.shape
    grouped = np.pad(a, ((0, 0), (0, -cols % group))).reshape(rows, -1, group)
    scale = np.max(np.abs(grouped), axis=-1, keepdims=True) / np.float32(levels)
    inv = np.divide(np.float32(1), scale, where=scale != 0, out=np.zeros_like(scale))
    # Deployment rounds the float32 product, including exact ties, away from zero.
    values = grouped * inv
    codes = np.floor(np.abs(values).astype(np.float64) + 0.5).astype(np.float32)
    recovered = np.copysign(np.minimum(codes, levels), values) * scale
    return np.ascontiguousarray(recovered.reshape(rows, -1)[:, :cols])


def simulated_input(module, inputs):
    import torch

    (x,) = inputs
    rows = x.reshape(-1, 64)
    peak = rows.abs().amax(-1, keepdim=True)
    unit = (peak / 127).clamp_min(1.0e-24)
    inv = unit.reciprocal()
    q = torch.floor(rows.abs().double() * inv.double() + 0.5).float().clamp_max(127.0)
    return ((q * rows.sign() * unit).view_as(x),)


def apply_rounding(model, with_inputs):
    import torch
    from qa_common import q4

    total = large = 0
    for p in model.parameters():
        if p.ndim == 2:
            native = torch.from_numpy(unpacked_weights(p.detach().cpu().numpy(), 7)).to(p.device)
            large += int(((native - q4(p)).abs() > 1.0e-6).sum())
            total += p.numel()
            p.copy_(native)
    if with_inputs:
        for module in model.modules():
            if isinstance(module, torch.nn.Linear):
                module.register_forward_pre_hook(simulated_input)
    print("changed Q4 entries beyond 1e-6", large, "of", total, "round inputs", with_inputs)
