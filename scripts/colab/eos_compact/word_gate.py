"""A tiny salience network shared by all tokens and documents."""

import argparse
import json
import math
import time
import numpy as np
import torch
import torch.nn.functional as F

from word_adapt import Adaptive, CORE
from word_bench import chunks, packed
from word_gain import SEED, initial, write_json
from word_prepare import OUT, reference
from word_pool import blocks


def chosen():
    report = json.loads((OUT / "choice.json").read_text())
    return report["configs"][report["selected"]]


class Gate(torch.nn.Module):
    """113 scalar weights. No embedding coordinates or token biases to store."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        signs, w = initial()
        self.register_buffer("signs", signs, persistent=False)
        self.register_buffer("w", w, persistent=False)
        tok = reference().tok
        cont = torch.tensor(
            [tok.id_to_token(i).startswith("##") for i in range(len(w))],
            device=w.device,
        )
        self.register_buffer("continuation", cont, persistent=False)
        self.register_buffer(
            "relative", (w / w.median()).clamp(0, 3) - 1, persistent=False
        )
        # Exact 512-bit agreement. Cache only for training and GPU evaluation.
        # At deployment each comparison takes eight XOR + popcount operations.
        bits = signs.half()
        self.register_buffer("agreement", (bits @ bits.T) / 512, persistent=False)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(12, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def features(self, ids, lengths):
        doc = torch.repeat_interleave(
            torch.arange(len(lengths), device=ids.device), lengths, output_size=len(ids)
        )
        n = lengths[doc].float()
        idx = torch.arange(len(ids), device=ids.device)
        offset = idx - (lengths.cumsum(0) - lengths)[doc]
        pos = (n - 1 - 2 * offset) / (n - 1).clamp_min(1)
        _, inv, count = torch.unique(
            doc * len(self.w) + ids, return_inverse=True, return_counts=True
        )
        repeat = count[inv].float().rsqrt() - 1
        scale = self.relative[ids]
        after = F.pad(doc[:-1] == doc[1:], (0, 1))
        before = F.pad(after[:-1], (1, 0))
        right = F.pad(self.agreement[ids[:-1], ids[1:]].float(), (0, 1)) * after
        prev = F.pad(right[:-1], (1, 0))
        cont = self.continuation[ids].float()
        length = ((n - 8) / 24).clamp(0, 1)
        tf = 1 / (1 + (n / self.config["tf_length"]).square())
        values = [
            pos,
            pos * length,
            (offset < 16).float() * length,
            tf,
            repeat,
            scale,
            cont,
            F.pad(cont[1:], (0, 1)) * after,
            F.pad(scale[:-1], (1, 0)) * before,
            F.pad(scale[1:], (0, 1)) * after,
            prev * 4,
            right * 4,
        ]
        baseline = self.w[ids] * (
            1
            + self.config["repeat"] * repeat * tf
            + self.config["front"] * pos * length
        )
        return torch.stack(values, 1), baseline

    def encode(self, ids, lengths):
        feat, weights = self.features(ids, lengths)
        delta = self.net(feat).squeeze(1).tanh() * 0.75
        start = lengths.cumsum(0) - lengths
        out = F.embedding_bag(
            ids,
            self.signs,
            start.int(),
            mode="sum",
            per_sample_weights=weights * (1 + delta),
        )
        return out, delta.square().mean()

    def forward(self, rows):
        mask = rows != 0
        ids = rows[mask]
        vec, change = self.encode(ids, mask.sum(1))
        return F.normalize(vec), change

    def flat(self):
        return (
            torch.nn.utils.parameters_to_vector(self.net.parameters()).detach().half()
        )

    def assign(self, weights):
        if weights.shape != self.flat().shape or not torch.isfinite(weights).all():
            raise ValueError("invalid salience parameters")
        torch.nn.utils.vector_to_parameters(
            weights.float().clone(), self.net.parameters()
        )


def objective(gate, rows):
    q, p, g = rows
    a, x = gate(q)
    b, y = gate(p)
    idx = torch.arange(len(a), device=a.device)
    same = g[:, 1, None] == g[None, :, 1]
    same.fill_diagonal_(False)
    logits = (a @ b.T) * 28
    loss = F.cross_entropy(logits.masked_fill(same, -torch.inf), idx)
    reg = (x + y) / 2
    return loss, reg


def replay(size):
    groups = {}
    for p in sorted(OUT.glob("replay-*.npz")):
        with np.load(p) as f:
            q, d, g = f["q"], f["p"], f["groups"]
            if len(q) % size != 0:
                raise ValueError("incomplete batch")
            groups[p.stem] = [
                torch.as_tensor(
                    v.astype(np.int32) if v.dtype == np.uint16 else v, device="cuda"
                )
                for v in (q, d, g)
            ]
    assert len(groups) == 9
    return groups


@torch.no_grad()
def check(gate, groups, size, held):
    score = {}
    for key, data in groups.items():
        metrics = []
        for i in range(0, held, size):
            loss, delta = objective(gate, [a[i : i + size] for a in data])
            metrics.append(torch.stack((loss, delta)))
        loss, delta = torch.stack(metrics).mean(0).tolist()
        score[key] = [loss, math.sqrt(delta)]
    return score


def train(epochs=2, make_gate=None, tag="gate", seed=SEED, penalty=0.95):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    size, held = 512, 2048
    groups = replay(size)
    gate = (Gate(chosen()) if make_gate is None else make_gate(groups, held)).cuda()
    optim = torch.optim.AdamW(gate.parameters(), lr=0.009, weight_decay=0.01)
    history = []

    def record(tag):
        metrics = check(gate, groups, size, held)
        mean, change = np.mean(list(metrics.values()), axis=0).tolist()
        print(
            tag,
            round(mean, 6),
            round(change, 5),
            round(time.monotonic() - t0, 1),
            flush=True,
        )
        history.append(dict(step=tag, loss=mean, rms=change, metrics=metrics))
        return mean

    t0 = time.monotonic()
    base = record(0)
    best = math.inf
    step = 0
    for epoch in range(epochs):
        seq = []
        for k, rows in groups.items():
            idx = held + torch.randperm(len(rows[0]) - held, device="cuda")
            seq.extend((k, s) for s in idx.split(size))
        rng.shuffle(seq)
        for i, (key, idx) in enumerate(seq, 1):
            step += 1
            optim.param_groups[0]["lr"] = (
                0.001 + 0.008 * (1 + math.cos(math.pi * step / (epochs * len(seq)))) / 2
            )
            loss, delta = objective(gate, [a[idx] for a in groups[key]])
            optim.zero_grad(set_to_none=True)
            (loss + penalty * delta).backward()
            torch.nn.utils.clip_grad_norm_(
                gate.parameters(), 1.0, error_if_nonfinite=True
            )
            optim.step()
            if i % (len(seq) // 4) == 0:
                updated = record(step)
                if updated < best:
                    best = updated
                    np.save(OUT / f"{tag}.npy", gate.flat().cpu().numpy())
                write_json(
                    f"{tag}.json",
                    dict(
                        seed=seed,
                        penalty=penalty,
                        train=len(seq) * size,
                        held=held * len(groups),
                        base=base,
                        best=best,
                        params=len(gate.flat()),
                        history=history,
                    ),
                )


class Contextual(Adaptive):
    def __init__(self):
        self.base = chosen()
        super().__init__(
            {
                "original": {},
                "fixed": self.base,
                "learned": {"gate": 1},
                "half": {"gate": 0.5},
            }
        )
        self.gate = Gate(self.base).cuda().eval()
        self.gate.assign(torch.as_tensor(np.load(OUT / "gate.npy"), device="cuda"))

    @torch.inference_mode()
    def data(self, texts, cache=None):
        data = packed(self.tok, texts, cache)
        out = {k: self.weights.new_zeros((len(texts), 512)) for k in self.configs}
        for i, j, ids, n in chunks(data):
            values = blocks(ids, n, self.signs, self.weights, CORE)
            base = values[:, 0]
            tf = 1 / (1 + (n[:, None].float() / self.base["tf_length"]).square())
            salience = (
                base
                + self.base["repeat"] * values[:, 1] * tf
                + self.base["front"] * values[:, 2]
            )
            order = sum(
                self.base[k] * values[:, CORE.index(k)]
                for k in ("position", "next", "skip", "role")
            )
            order = order / (
                1 + (n[:, None].float() / self.base["order_length"]).square()
            )
            learned = self.gate.encode(ids, n)[0] if len(ids) else base
            out["original"][i:j] = F.normalize(base)
            out["fixed"][i:j] = F.normalize(salience + order)
            out["learned"][i:j] = F.normalize(learned + order)
            out["half"][i:j] = F.normalize((salience + learned) * 0.5 + order)
        return out

    def encode(self, texts, cache=None):
        return self.data(texts, cache)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.train:
        train()
    else:
        from word_bench import beir_suite
        from beir import ARCHIVES, HELD_OUT

        beir_suite(Contextual(), ARCHIVES | HELD_OUT, "gate")
