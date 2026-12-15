"""Combine a quantized document frequency prior and local context at constant row size."""

import argparse
import numpy as np
import torch
import torch.nn.functional as F

from word_bench import chunks, packed
from word_gate import Gate, chosen, Contextual, train
from word_pool import blocks
from word_adapt import CORE
from word_prepare import OUT, reference


def document_frequency(groups, held):
    df = torch.zeros(8192, device="cuda")
    seen = 0
    for q, d, _ in groups.values():
        for data in (q[held:], d[held:]):
            for subset in data.split(2048):
                idx = torch.arange(len(subset), device="cuda")[:, None]
                raw = (idx * 8192 + subset).flatten().unique()
                tokens = raw % 8192
                df.scatter_add_(0, tokens, torch.ones_like(tokens, dtype=torch.float32))
                seen += len(subset)
    result = (-torch.log((df + 1) / (seen + 1)) - 2).round().clamp(0, 7).to(torch.int32)
    result[:5] = 0
    return result


def pack_rows(scales, bins):
    magnitude = (scales * 8192).round().int()
    if (
        (magnitude < 0).any()
        or (magnitude > 2047).any()
        or (bins < 0).any()
        or (bins > 7).any()
    ):
        raise ValueError("out of range")
    return ((magnitude << 3) | bins.int()).cpu().numpy().astype("<u2")


class Focus(Gate):
    def __init__(self, cfg, rows):
        super().__init__(cfg)
        if (
            rows.shape != (8192,)
            or rows.dtype != np.dtype("<u2")
            or rows.max() >= 1 << 14
        ):
            raise ValueError("invalid rows")
        packed_rows = torch.as_tensor(rows.astype(np.int32), device=self.w.device)
        self.w = (packed_rows >> 3).float() / 8192
        self.relative = (self.w / self.w.median()).clamp(0, 3) - 1
        self.idf = (packed_rows & 7).float() / 3.5 - 1
        tok = reference().tok
        words = [tok.id_to_token(i).removeprefix("##") for i in range(len(self.w))]
        flags = [
            [
                float(w.isascii() and w.isdigit()),
                float(len(w) == 1 and w.isascii() and not w.isalnum()),
                min(len(w), 10) / 5 - 1,
            ]
            for w in words
        ]
        self.kind = torch.tensor(flags, device=self.w.device, dtype=torch.float32)
        self.constant = self.signs * self.w[:, None]
        self.net = torch.nn.Sequential(
            torch.nn.Linear(20, 10), torch.nn.Tanh(), torch.nn.Linear(10, 1)
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def features(self, ids, lengths):
        base, weight = super().features(ids, lengths)
        doc = torch.repeat_interleave(
            torch.arange(len(lengths), device=ids.device), lengths, output_size=len(ids)
        )
        pos = torch.arange(len(ids), device=ids.device)
        starts = lengths.cumsum(0) - lengths
        n = lengths[doc].float()
        idx = pos - starts[doc]
        # Cosine with all other word pieces, removing every occurrence of
        # this exact token, so repetition cannot masquerade as coherence.
        aggregate = F.embedding_bag(ids, self.constant, starts.int(), mode="sum")
        size = aggregate.square().mean(1)
        # Direct indexing is cheaper than materializing a B x vocabulary
        # matrix during long-document evaluation.
        dot = (aggregate[doc] * self.signs[ids]).mean(1)
        same = self.w[ids] / (base[:, 4] + 1).square()
        numer = dot - same
        denom = (size[doc] - same * (2 * dot - same)).clamp_min(1e-9).sqrt()
        cosine = torch.where(denom > 0.001, (numer / denom).clamp(-1, 1), 0.0)
        after = F.pad(doc[:-1] == doc[1:], (0, 1))
        before = F.pad(after[:-1], (1, 0))
        prior = self.idf[ids]
        nearby = (
            F.pad(prior[:-1], (1, 0)) * before + F.pad(prior[1:], (0, 1)) * after
        ) * 0.5
        extra = torch.stack(
            [
                cosine * 3,
                prior,
                nearby,
                torch.log2(n).clamp(0, 10) / 5 - 1,
                (idx < 5).float() * ((n - 5) / 15).clamp(0, 1),
            ],
            1,
        )
        return torch.cat((base, extra, self.kind[ids]), dim=1), weight


def create(groups, held):
    enc = reference()
    bins = document_frequency(groups, held)
    rows = pack_rows(torch.as_tensor(enc.weights, device="cuda"), bins)
    np.save(OUT / "focus-rows.npy", rows)
    return Focus(chosen(), rows)


class Enhanced(Contextual):
    def __init__(self):
        super().__init__()
        self.configs.update(focus={"mix": 1.0}, partial={"mix": 0.5})
        self.focus = Focus(self.base, np.load(OUT / "focus-rows.npy")).cuda().eval()
        self.focus.assign(torch.as_tensor(np.load(OUT / "focus.npy"), device="cuda"))

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        # Reuse exact original weights for fixed/half/learned. Recompute
        # the order terms from the exported quantized scales for Focus.
        data = packed(self.tok, texts, cache)
        output = {k: torch.empty(len(texts), 512, device="cuda") for k in self.configs}
        for i, j, ids, n in chunks(data):
            for net, keys in (
                (self.gate, ("learned", "half")),
                (self.focus, ("focus", "partial")),
            ):
                f = blocks(ids, n, self.signs, net.w, CORE)
                cfg = self.base
                tf = 1 / (1 + (n[:, None].float() / cfg["tf_length"]).square())
                stem = f[:, 0] + f[:, 1] * (tf * cfg["repeat"]) + f[:, 2] * cfg["front"]
                order = sum(
                    cfg[k] * f[:, CORE.index(k)]
                    for k in ("position", "role", "next", "skip")
                )
                order = order / (
                    1 + (n[:, None].float() / cfg["order_length"]).square()
                )
                if net is self.gate:
                    output["original"][i:j] = F.normalize(f[:, 0])
                    output["fixed"][i:j] = F.normalize(stem + order)
                vec = net.encode(ids, n)[0] if len(ids) else stem
                output[keys[0]][i:j] = F.normalize(vec + order)
                output[keys[1]][i:j] = F.normalize((stem + vec) * 0.5 + order)
        return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.train:
        train(make_gate=create, tag="focus")
    else:
        from word_bench import beir_suite
        from beir import ARCHIVES, HELD_OUT

        beir_suite(Enhanced(), ARCHIVES | HELD_OUT, "focus")
