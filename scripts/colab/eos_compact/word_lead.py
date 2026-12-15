"""Explore length-dependent lead weighting, without index terms or query signals."""

import torch
import torch.nn.functional as F
from beir import ARCHIVES, HELD_OUT
from word_bench import beir_suite
from word_segments import Segments
from word_span import components


class Lead(Segments):
    def __init__(self):
        super().__init__()
        self.configs = {
            k: {}
            for k in (
                "original",
                "slight",
                "medium",
                "heavy",
                "early",
                "smooth",
                "short",
                "spectral_lead",
                "decay",
                "blend",
            )
        }

    def variants(self, ids, n):
        if not len(ids):
            return {k: self.net.signs.new_zeros(len(n), 512) for k in self.configs}
        _, _, raw = components(self, ids, n)
        base = F.normalize(raw)

        def parts(size):
            counts = (n + size - 1) // size
            doc = torch.repeat_interleave(torch.arange(len(n), device=n.device), counts)
            pos = (
                torch.arange(len(doc), device=n.device)
                - (counts.cumsum(0) - counts)[doc]
            )
            lengths = (n[doc] - pos * size).clamp_max(size)
            v = F.normalize(components(self, ids, lengths)[2])

            def pool(power):
                weights = lengths.float().sqrt() / (1 + pos.float()) ** power
                return F.normalize(
                    torch.zeros_like(base).index_add_(0, doc, v * weights[:, None])
                )

            return pool

        small = parts(48)
        large = parts(96)
        taper = ((n.float() - 64) / 96).clamp(0, 1)[:, None]

        def gated(v):
            return F.normalize(base + taper * (v - base))

        medium = large(1)
        return dict(
            original=base,
            slight=large(0.5),
            medium=medium,
            heavy=large(2),
            early=small(1),
            smooth=gated(medium),
            short=gated(small(0.6)),
            spectral_lead=F.normalize(gated(medium) @ self.filter),
            decay=gated(large(1.5)),
            blend=F.normalize(base + small(1.25)),
        )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    beir_suite(Lead(), ARCHIVES | HELD_OUT, "lead")
