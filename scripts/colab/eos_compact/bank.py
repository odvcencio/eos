"""Load frozen PEFT factors with a shared selection tensor and optional new LoRA."""

import json
import math
from pathlib import Path

from safetensors.torch import load_file
import torch
from torch import nn
import torch.nn.functional as F

from qa_common import source_id
from train_needles import TARGETS


def quant_rows(x, levels=127):
    if x.ndim != 2:
        return x
    cols = x.shape[1]
    data = F.pad(x, (0, -cols % 64)).reshape(len(x), -1, 64)
    scale = (data.abs().amax(-1, keepdim=True) / levels).clamp_min(1.0e-12)
    q = (data.abs() * scale.reciprocal() + 0.5).floor().clamp_max(levels)
    return (q * data.sign() * scale).reshape(len(x), -1)[:, :cols].contiguous()


def read_bank(root, base, names, bits=8):
    identity = source_id(Path(base))
    bank = {}
    for name in names:
        path = Path(root) / name
        spec = json.loads((path / "needle_spec.json").read_text())
        if spec["base_model"] != identity or spec["id"] != name:
            raise ValueError(f"base or adapter identity mismatch: {name}")
        if set(spec["targets"]) != set(TARGETS):
            raise ValueError("unexpected LoRA projections")
        raw = load_file(path / "adapter_model.safetensors", device="cuda")
        weights = {k: quant_rows(w, 2 ** (bits - 1) - 1) if bits else w for k, w in raw.items()}
        bank[name] = (spec, weights)
    return bank


class BankLinear(nn.Module):
    def __init__(self, base, qualified, bank, active, rank=0, alpha=0.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.active = active
        self.scale = alpha / rank if rank else 0.0
        prefix = "base_model.model." + qualified + ".lora_"
        frozen_a, frozen_b = [], []
        for spec, state in bank.values():
            a, b = state[prefix + "A.weight"], state[prefix + "B.weight"]
            if a.shape != (spec["rank"], base.in_features) or b.shape != (base.out_features, spec["rank"]):
                raise ValueError(f"inconsistent factors at {qualified}")
            frozen_a.append(a)
            frozen_b.append(b * (spec["alpha"] / spec["rank"]))
        device = base.weight.device
        self.register_buffer(
            "frozen_a",
            torch.cat(frozen_a) if frozen_a else torch.empty((0, base.in_features), device=device),
        )
        self.register_buffer(
            "frozen_b",
            torch.cat(frozen_b, dim=1) if frozen_b else torch.empty((base.out_features, 0), device=device),
        )
        if rank:
            self.a = nn.Parameter(torch.empty(rank, base.in_features, device=device))
            self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=device))
            nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        else:
            self.a = self.b = None

    def forward(self, x):
        y = self.base(x)
        if self.active[0] is None:
            return y
        a, b = self.frozen_a, self.frozen_b
        if self.a is not None:
            a = torch.cat([a, self.a])
            b = torch.cat([b, self.b * self.scale], 1)
        z = F.linear(x, a)
        return y + F.linear(z * self.active[0].to(z.dtype), b)


def install(model, bank, rank=0, alpha=0.0):
    model.requires_grad_(False)
    active = [None]
    for name, module in list(model.named_modules()):
        parent, _, key = name.rpartition(".")
        if key in TARGETS and isinstance(module, nn.Linear):
            layer = BankLinear(module, name, bank, active, rank, alpha)
            setattr(model.get_submodule(parent), key, layer)
    return active


def coefficients(routing, ranks):
    if any(set(choice) - set(ranks) for choice in routing):
        raise ValueError("selection contains a missing adapter")
    return torch.tensor(
        [[choice.get(key, 0.0) for key, r in ranks.items() for _ in range(r)] for choice in routing],
        device="cuda",
    )[:, None, :]


def new_state(model):
    weights = {}
    for name, layer in model.named_modules():
        if isinstance(layer, BankLinear) and layer.a is not None:
            prefix = "base_model.model." + name + ".lora_"
            weights[prefix + "A.weight"] = layer.a.detach().cpu()
            weights[prefix + "B.weight"] = layer.b.detach().cpu()
    return weights


@torch.no_grad()
def warm_start(model, weights):
    """Load a previously trained needle into the sole trainable pair of factors."""
    targets = {}
    for name, layer in model.named_modules():
        if isinstance(layer, BankLinear) and layer.a is not None:
            prefix = "base_model.model." + name + ".lora_"
            targets[prefix + "A.weight"] = layer.a
            targets[prefix + "B.weight"] = layer.b
    if not targets or set(targets) != set(weights):
        raise ValueError("incomplete or unexpected LoRA keys")
    for name, p in targets.items():
        w = weights[name]
        if p.shape != w.shape or p.dtype != w.dtype or not torch.isfinite(w).all():
            raise ValueError(f"invalid LoRA matrix {name}")
    for name, p in targets.items():
        p.copy_(weights[name])
