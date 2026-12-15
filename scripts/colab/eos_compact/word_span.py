"""Measure what complete WordPiece spans can add to a frozen 512-D encoder."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from word_pool import blocks
from word_rotate import Center

MASK = (1 << 32) - 1
PHI = 0x9E3779B1
TERMS = ("position", "role", "next", "skip")


def mix(x):
    """MurmurHash3 fmix32 with logical shifts and low 32-bit products."""
    x = x & MASK
    # Both products below have the same low bits with signed constants.
    x = ((x ^ (x >> 16)) * (0x85EBCA6B - (1 << 32))) & MASK
    x = ((x ^ (x >> 13)) * (0xC2B2AE35 - (1 << 32))) & MASK
    return x ^ (x >> 16)


@dataclass
class Words:
    doc: torch.Tensor
    word: torch.Tensor
    begin: torch.Tensor
    offset: torch.Tensor
    size: torch.Tensor
    code: torch.Tensor
    count: torch.Tensor

    def sum(self, values):
        return values.new_zeros(len(self.size)).scatter_add_(0, self.word, values)

    def mean(self, values):
        return self.sum(values) / self.size


def split_words(ids, n, continuation):
    """Index words per document. A leading continuation starts a new span."""
    doc = torch.repeat_interleave(
        torch.arange(len(n), device=ids.device), n, output_size=len(ids)
    )
    index = torch.arange(len(ids), device=ids.device)
    begin = (index == (n.cumsum(0) - n)[doc]) | ~continuation[ids]
    word = begin.long().cumsum(0) - 1
    starts = index[begin]
    offset = index - starts[word]
    size = torch.diff(F.pad(starts, (0, 1), value=len(ids)))
    parts = mix(ids.long() ^ ((offset + 1) * PHI))
    codes = torch.zeros_like(starts).scatter_add_(0, word, parts) & MASK
    # Keep an empty document empty and never run a pair across it.
    wdoc = doc[starts]
    _, inv, counts = torch.unique(
        (wdoc << 32) | codes, return_inverse=True, return_counts=True
    )
    return Words(wdoc, word, starts, offset, size, codes, counts[inv])


def sketch(codes):
    """One counter per 32 coordinates. No per-word learned state."""
    lane = torch.arange(1, 17, device=codes.device)
    bits = torch.arange(32, device=codes.device, dtype=torch.int32)
    values = mix(codes[:, None] + lane * PHI).int()
    return (((values[..., None] >> bits) & 1).flatten(1).float() * 2) - 1


def aggregate(ids, n, signs, w):
    return F.embedding_bag(
        ids, signs, (n.cumsum(0) - n).int(), mode="sum", per_sample_weights=w
    )


def ordered(net, ids, n):
    return blocks(ids, n, net.signs, net.w, TERMS) / (
        1 + (n[:, None, None].float() / net.config["order_length"]).square()
    )


def components(center, ids, n):
    net = center.net
    x, w = net.features(ids, n)
    scale = w * (1 + 0.75 * net.net(x).flatten().tanh())
    ft = ordered(net, ids, n)
    raw = aggregate(ids, n, net.signs, scale) + sum(
        ft[:, k] * center.base[t] for k, t in enumerate(TERMS)
    )
    return x, scale, raw


class Span(Center):
    """Fixed interventions, each scored against the same unchanged control."""

    def __init__(self):
        super().__init__()
        self.configs = {"original": {}}
        for name, weights in {
            "whole": (0.15, 0.3, 0.5, 0.75),
            "split": (0.15, 0.3, 0.5),
            "pairs": (0.15, 0.3, 0.5),
            "length": (-0.5, -0.25, 0.25),
            "rare": (-0.25, 0.25, 0.5),
            "saturate": (-0.5, 0.5, 1.0),
            "smooth": (-0.5, 0.5, 1.0),
        }.items():
            for a in weights:
                self.configs[name + str(a)] = {name: a}

    def vectors(self, ids, n):
        if not len(ids):
            return {k: self.net.signs.new_zeros(len(n), 512) for k in self.configs}
        x, weights, raw = components(self, ids, n)
        vec = F.normalize(raw)
        ws = split_words(ids, n, self.net.continuation)
        # Square-root TF and weak position dependence inherited from Focus.
        energy = ws.sum(weights.square()).sqrt()
        rarity = ws.mean(x[:, 13])
        w = energy * (1 + 0.50 * rarity)
        shift = {}
        signs = sketch(ws.code)

        def pool(s, wt):
            rows = s.new_zeros(len(n), 512)
            return F.normalize(rows.index_add_(0, ws.doc[: len(wt)], s * wt[:, None]))

        shift["whole"] = pool(signs, w)
        shift["split"] = pool(signs, w * (ws.size > 1))
        pairs = mix(ws.code[:-1] ^ mix(ws.code[1:] + 4099))
        pw = (w[:-1] * w[1:]).sqrt() * (ws.doc[:-1] == ws.doc[1:])
        shift["pairs"] = pool(sketch(pairs), pw)
        for name, multiplier in {
            "length": ws.size[ws.word].float().log2().clamp_max(2),
            "rare": rarity[ws.word],
            "saturate": ws.count[ws.word].float().rsqrt() - x[:, 4] - 1,
            "smooth": rarity[ws.word] - x[:, 13],
        }.items():
            aux = aggregate(ids, n, self.net.signs, weights * multiplier)
            shift[name] = aux / raw.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return {
            name: F.normalize(vec + sum(shift[k] * a for k, a in cfg.items()))
            if cfg
            else vec
            for name, cfg in self.configs.items()
        }
