"""Try sparse changes to the sign dictionary with no new model parameters."""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from word_bench import chunks, packed
from word_gain import write_json
from word_joint import batches, corpus, grade, objective, pack_batch
from word_prepare import OUT
from word_rotate import Center
from word_screen import screen
from word_span import components


def gradients(center, seed):
    """Accumulate the gradient through the main sum only, holding all cues
    and ordered products fixed. Rebuild them from scratch for each evaluation.
    """
    sources, aux = corpus()
    net = center.net
    first = torch.zeros_like(net.signs)
    second = torch.zeros_like(net.signs)
    squares = torch.zeros_like(net.signs)
    counts = torch.zeros_like(net.w)
    begin = time.monotonic()
    for step, (source, rows) in enumerate(batches(sources, aux, seed, 1), 1):
        if source == "paws":
            continue
        factor = {"hard": 0.3, "quora": 0.3, "nli": 0.3}.get(source, 1.0)
        ids, n = pack_batch(rows[:-1])
        with torch.no_grad():
            _, weights, raw = components(center, ids, n)
            counts.index_add_(0, ids, torch.ones_like(weights))
        raw.requires_grad_(True)
        loss = objective(F.normalize(raw), rows[-1], source)
        grad = torch.autograd.grad(loss, raw)[0]
        docs = torch.repeat_interleave(
            torch.arange(len(n), device="cuda"), n, output_size=len(ids)
        )
        # Same sign reused in many documents, scaled by each actual gate.
        g = torch.zeros_like(net.signs)
        g.index_add_(0, ids, grad[docs] * weights[:, None])
        g.mul_(factor)
        (first if step % 2 else second).add_(g)
        squares.addcmul_(g, g)
        if step % 130 == 0:
            print("updates", step, round(time.monotonic() - begin, 1), flush=True)

    # Flipping sign s produces a first-order improvement of 2*s*gradient.
    # Require both interleaved halves to agree. Normalize with batch energy.
    score = (first + second) * net.signs / squares.sqrt().clamp_min(1e-10)
    valid = (
        (first * net.signs > 0) & (second * net.signs > 0) & (counts[:, None] >= 128)
    )
    valid[:5] = False
    return score.masked_fill(~valid, -torch.inf)


def candidates(score, cap=48):
    """Global budget plus per-row cap, stable row and bit order for ties."""
    by_row = score.argsort(dim=1, descending=True, stable=True)
    masked = score.scatter(1, by_row[:, cap:], -torch.inf)
    order = masked.flatten().argsort(descending=True, stable=True)
    total = int(torch.isfinite(masked).sum())
    for basis_points in (25, 100, 300, 600):
        n = min(total, score.numel() * basis_points // 10000)
        if n > 0:
            yield basis_points, order[:n]


class Flip:
    def __init__(self, changes):
        self.models = {"original": Center()}
        self.tok = self.models["original"].tok
        self.configs = {"original": {"flips": 0}}
        for name, index in changes.items():
            center = Center()
            net = center.net
            signs = net.signs.clone().contiguous()
            signs.view(-1)[index] *= -1
            assert int((signs != net.signs).sum()) == len(index)
            net.signs = signs
            net.constant = signs * net.w[:, None]
            half = signs.half()
            net.agreement = (half @ half.T) / 512
            self.models[name] = center
            self.configs[name] = {"flips": len(index)}

    def vectors(self, ids, n):
        return {k: m.base_vectors(ids, n) for k, m in self.models.items()}

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        out = {k: torch.empty(len(texts), 512, device="cuda") for k in self.models}
        for i, j, ids, n in chunks(packed(self.tok, texts, cache)):
            for k, v in self.vectors(ids, n).items():
                out[k][i:j] = v
        return out


def study(seed):
    torch.manual_seed(seed)
    score = gradients(Center(), seed)
    changes = {f"bits{bp}": idx for bp, idx in candidates(score)}
    name = f"flip-{seed}"
    selection = screen(Flip(changes), name)
    scores = {k: grade(v) for k, v in selection.items()}
    winner = max(scores, key=scores.get)
    print("selected", winner, scores, flush=True)
    write_json(name + "-selection.json", dict(scores=scores, winner=winner))
    if winner != "original":
        from beir import ARCHIVES, HELD_OUT
        from word_bench import beir_suite
        from word_fresh import test

        np.save(OUT / (name + ".npy"), changes[winner].cpu().numpy())
        model = Flip({winner: changes[winner]})
        test(model, name, "nano")
        beir_suite(model, ARCHIVES | HELD_OUT, name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1441)
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    study(args.seed)
