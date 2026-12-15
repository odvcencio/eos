"""Standalone 512-D search. Frozen, query-independent chunk and spectral controls."""

import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT
from word_bench import packed, chunks, beir_suite
from word_rotate import Center
from word_span import components


class Segments(Center):
    def __init__(self):
        super().__init__()
        self.configs = {
            name: {}
            for name in (
                "original",
                "segments",
                "blend",
                "lead",
                "spectral",
                "sharpen",
                "context",
                "context_lead",
            )
        }
        # A fixed operator derived solely from the model. No test corpus fitting.
        signs = self.net.signs
        cov = signs.T @ signs / len(signs)
        eig, U = torch.linalg.eigh(cov)
        self.filter = (U * (eig.clamp_min(0.05) ** (-0.125))) @ U.T
        self.reverse = (U * (eig.clamp_min(0.05) ** 0.125)) @ U.T

    def variants(self, ids, n):
        if not len(ids):
            return {k: self.net.signs.new_zeros(len(n), 512) for k in self.configs}
        _, _, raw = components(self, ids, n)
        base = F.normalize(raw)
        counts = (n + 95) // 96
        doc = torch.repeat_interleave(torch.arange(len(n), device=n.device), counts)
        pos = torch.arange(len(doc), device=n.device) - (counts.cumsum(0) - counts)[doc]
        lengths = (n[doc] - pos * 96).clamp_max(96)
        parts = F.normalize(components(self, ids, lengths)[2])

        def combine(weight):
            return F.normalize(
                torch.zeros_like(base).index_add_(0, doc, parts * weight[:, None])
            )

        pooled = combine(lengths.float().sqrt())
        lead = combine(lengths.float().sqrt() / (1 + pos * 0.4))
        blend = F.normalize(base + pooled)
        # Vary relative weighting within long inputs only.
        alpha = ((n.float() - 96) / 160).clamp(0, 1)[:, None]

        def mix(v):
            return F.normalize(base + alpha * (v - base))

        return dict(
            original=base,
            segments=pooled,
            blend=blend,
            lead=mix(lead),
            spectral=F.normalize(base @ self.filter),
            sharpen=F.normalize(base @ self.reverse),
            context=F.normalize(blend @ self.filter),
            context_lead=F.normalize(mix(lead) @ self.filter),
        )

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        out = {k: torch.empty(len(texts), 512, device="cuda") for k in self.configs}
        for i, j, ids, n in chunks(packed(self.tok, texts, cache)):
            for k, v in self.variants(ids, n).items():
                out[k][i:j] = v
        return out


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    model = Segments()
    probe = ["", "two words", "this sentence is repeated. " * 85, "one", ""]
    together = model.encode(probe)
    for i, s in enumerate(probe):
        for name, v in model.encode([s]).items():
            torch.testing.assert_close(together[name][i], v[0], rtol=2e-5, atol=5e-6)
    beir_suite(model, ARCHIVES | HELD_OUT, "segments")
