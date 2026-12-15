"""Measure long-text salience and reduced-precision document storage independently."""

import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT
from word_bench import beir_suite, chunks, packed
from word_domains import domains
from word_focus import CORE
from word_fresh import test
from word_pool import blocks
from word_rotate import Center


def variants(stem, vec, order, n):
    """Primary comparison fades salience past 160, the replay document cap."""
    size = n.float().clamp_min(1)[:, None]
    weights = {
        "fade": (160 / size).clamp_max(1),
        "smooth": 1 / (1 + (size / 160).square()),
        "linear": ((256 - size) / 160).clamp(0, 1),
    }
    result = {"original": F.normalize(vec + order)}
    for key, amount in weights.items():
        adjusted = torch.lerp(stem, vec, amount)
        result[key] = F.normalize(adjusted + order)
    return result


def quantized(x, bits, mode="maxabs"):
    """Simulate storing signed codes without a scale. Keep zero vectors zero."""
    if x.ndim != 2 or x.shape[1] != 512 or x.dtype != torch.float32:
        raise ValueError("expected float32 document vectors of width 512")
    if bits not in (1, 4, 8) or mode not in ("maxabs", "rms3", "fit"):
        raise ValueError("unknown compression")
    if bits != 4 and mode != "maxabs":
        raise ValueError("only Q4 supports clipping")
    bound = x.abs().amax(1, keepdim=True)
    if bits == 1:
        signs = torch.where(x >= 0, 1.0, -1.0)
        return F.normalize(torch.where(bound > 0, signs, 0.0))
    maximum = (1 << (bits - 1)) - 1
    if mode != "maxabs":
        bound = torch.minimum(bound, 3 * x.square().mean(1, keepdim=True).sqrt())
    scale = bound / maximum
    codes = (x / scale.clamp_min(1e-20)).round().clamp(-maximum, maximum)
    if mode == "fit":
        for _ in range(3):
            # Fit scale for the current codes, then round again. The final
            # vector is a direction, so the index never stores this scale.
            scale = (x * codes).sum(1, keepdim=True) / codes.square().sum(
                1, keepdim=True
            ).clamp_min(1)
            codes = (x / scale.clamp_min(1e-20)).round().clamp(-maximum, maximum)
    return F.normalize(codes)


class Compression(Center):
    def __init__(self):
        super().__init__()
        self.storage = {
            "q8": (8, "maxabs"),
            "q4": (4, "maxabs"),
            "clip4": (4, "rms3"),
            "fit4": (4, "fit"),
            "sign": (1, "maxabs"),
        }
        self.configs = {
            k: {"base": "focus", "salience": k}
            for k in ("original", "fade", "linear", "smooth")
        }
        for k, (bits, mode) in self.storage.items():
            self.configs[k] = {"base": "focus", "document_bits": bits, "mode": mode}

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        docs = cache is not None and cache.endswith("-documents")
        out = {
            k: torch.empty(len(texts), 512, device="cuda")
            for k in self.configs
            if docs or k not in self.storage
        }
        for i, j, ids, n in chunks(packed(self.tok, texts, cache)):
            f = blocks(ids, n, self.net.signs, self.net.w, CORE)
            cfg = self.base
            tf = 1 / (1 + (n[:, None].float() / cfg["tf_length"]).square())
            stem = f[:, 0] + f[:, 1] * (tf * cfg["repeat"]) + f[:, 2] * cfg["front"]
            order = sum(
                cfg[k] * f[:, CORE.index(k)]
                for k in ("position", "role", "next", "skip")
            )
            order /= 1 + (n[:, None].float() / cfg["order_length"]).square()
            vec = self.net.encode(ids, n)[0] if len(ids) else stem
            rows = variants(stem, vec, order, n)
            if docs:
                for key, (bits, mode) in self.storage.items():
                    rows[key] = quantized(rows["original"], bits, mode)
            for key, value in rows.items():
                out[key][i:j] = value
        if not docs:
            for key in self.storage:
                out[key] = out["original"]
        return out


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    model = Compression()
    beir_suite(model, ARCHIVES | HELD_OUT, "size")
    test(model, "size", "nano")
    domains(model, "size")
