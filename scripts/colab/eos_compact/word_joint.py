"""Train the shipped encoder end to end above its frozen one-bit dictionary.

Every arm sees the same rows. The first arm is the unmodified Focus control.
Only development slices select a candidate for subsequent transfer testing.
"""

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F

from word_bench import chunks, packed
from word_gain import write_json
from word_gate import replay
from word_pool import blocks
from word_prepare import OUT
from word_rotate import Center
from word_screen import screen, tensors
from word_span import TERMS, aggregate

# Weights for auxiliary tasks and the mean squared shift from Focus.
# Source labels balance the nine domains, regardless of document length.
ARMS = {
    "original": (0.0, 0.0, 0.0, 0.0, 0.0),
    "anchor": (0.0, 0.0, 0.0, 0.0, 3.0),
    "search": (0.7, 0.12, 0.20, 0.10, 1.0),
    "joint": (0.4, 0.35, 0.25, 0.8, 1.8),
    "meaning": (0.1, 1.0, 0.40, 1.8, 2.5),
}
AUX = ("hard", "nli", "quora", "paws")
PARAMS = ("front", "repeat", *TERMS, "tf_length", "order_length")


def inputs(center, ids, n):
    net = center.net
    x, _ = net.features(ids, n)
    ft = blocks(ids, n, net.signs, net.w, TERMS)
    lengths = torch.repeat_interleave(n, n, output_size=len(ids))
    return ids, n, x, ft, lengths


def parameters(center):
    return torch.cat(
        [
            center.net.flat().float(),
            torch.tensor([center.base[k] for k in PARAMS], device="cuda"),
        ]
    )


def forward(net, params, data):
    ids, n, x, ft, lengths = data
    tf = 1 / (1 + (lengths.float() / params[-2]).square())
    # tf is the only gate feature that changes with the pooling settings.
    z = F.linear(x, params[:200].view(10, 20), params[200:210])
    z = z + (tf - x[:, 3])[:, None] * params[:200].view(10, 20)[:, 3]
    delta = (
        F.linear(z.tanh(), params[210:220][None, :], params[220:221]).flatten().tanh()
        * 0.75
    )
    weight = net.w[ids] * (1 + params[221] * x[:, 1] + params[222] * x[:, 4] * tf)
    raw = aggregate(ids, n, net.signs, weight * (1 + delta))
    order = (ft * params[223:227][None, :, None]).sum(1)
    return F.normalize(raw + order / (1 + (n[:, None].float() / params[-1]).square()))


class Joint(Center):
    def __init__(self, states):
        super().__init__()
        self.states = {
            "original": parameters(self),
            **{
                k: torch.as_tensor(v, device="cuda", dtype=torch.float32)
                for k, v in states.items()
                if k != "original"
            },
        }
        self.configs = {
            k: dict(zip(PARAMS, w[221:].tolist(), strict=True))
            for k, w in self.states.items()
        }

    def vectors(self, ids, n):
        if not len(ids):
            return {k: self.net.signs.new_zeros(len(n), 512) for k in self.states}
        data = inputs(self, ids, n)
        return {k: forward(self.net, w, data) for k, w in self.states.items()}

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        out = {k: torch.empty(len(texts), 512, device="cuda") for k in self.configs}
        for i, j, ids, n in chunks(packed(self.tok, texts, cache)):
            for k, v in self.vectors(ids, n).items():
                out[k][i:j] = v
        return out


def corpus():
    replay_data = replay(512)
    all_aux = {k: tensors(k, ("q", "p", "n", "groups")) for k in AUX[:-1]}
    all_aux["paws"] = tensors("paws_train", ("a", "b", "labels"))
    return replay_data, all_aux


def batches(sources, aux, seed, epochs, batch=512):
    rng = np.random.default_rng(seed)
    # Each block contains the nine domains and four independent auxiliaries.
    for _ in range(epochs):
        positions = {}
        for k, (q, _, _) in sources.items():
            positions[k] = torch.as_tensor(
                rng.permutation(len(q) - 2048) + 2048, device="cuda"
            ).view(-1, batch)
        count = len(next(iter(positions.values())))
        for step in range(count):
            for source in rng.permutation([*sources, *aux]).tolist():
                if source in positions:
                    rows = sources[source]
                    index = positions[source][step]
                else:
                    rows = aux[source]
                    index = torch.as_tensor(
                        rng.choice(len(rows[0]), batch, replace=False), device="cuda"
                    )
                yield source, [a.index_select(0, index) for a in rows]


def pack_batch(rows):
    mask = [a != 0 for a in rows]
    ids = torch.cat([a[m] for a, m in zip(rows, mask, strict=True)])
    n = torch.cat([m.sum(1) for m in mask])
    return ids, n


def objective(y, groups, source):
    if source == "paws":
        a, b = y.chunk(2)
        sim = (a * b).sum(1)
        mask = (groups[:, None] == 1) & (groups[None, :] == 0)
        loss = F.softplus(12 * (sim[None, :] - sim[:, None]))
        return (loss * mask).sum() / mask.sum().clamp_min(1)
    count = len(groups)
    q = y[:count]
    keys = torch.cat([groups[:, i] for i in range(1, groups.shape[1])])
    labels = torch.arange(count, device=q.device)
    copies = groups[:, 1, None] == keys[None, :]
    copies[labels, labels] = False
    logits = 28 * (q @ y[count:].T)
    ce = F.cross_entropy(logits.masked_fill(copies, -torch.inf), labels)
    if len(y) == 2 * count:
        return ce
    gap = (q * (y[count : 2 * count] - y[2 * count :])).sum(1)
    return ce + 0.45 * F.softplus(18 * (0.045 - gap)).mean()


def fit(seed=1441, epochs=2, limit=None):
    t0 = time.monotonic()
    torch.manual_seed(seed)
    center = Center()
    sources, aux = corpus()
    init = parameters(center)
    # Use common units for the two lengths and the six interpolation weights.
    units = torch.ones_like(init)
    units[-2:] = 48
    low = init.new_tensor([0, 0, 0, 0, 0, 0, 8, 8])
    high = init.new_tensor([0.65, 1, 1, 1, 1, 1, 256, 192])
    names = list(ARMS)[1:]
    delta = torch.nn.Parameter(torch.zeros((len(names), len(init)), device="cuda"))
    opt = torch.optim.Adam([delta], lr=0.004)
    steps = epochs * 80 * (9 + len(AUX))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0002)
    history = []
    buffer = []
    for step, (source, rows) in enumerate(batches(sources, aux, seed, epochs), 1):
        ids, n = pack_batch(rows[:-1])
        with torch.no_grad():
            data = inputs(center, ids, n)
            ref = forward(center.net, init, data)
            if step == 1:
                torch.testing.assert_close(
                    ref, center.base_vectors(ids, n), atol=4e-6, rtol=1e-5
                )
        params = init + units * delta
        losses = []
        for k, state in zip(names, params, strict=True):
            active = 1.0 if source not in AUX else ARMS[k][AUX.index(source)]
            if not active:
                losses.append(state.sum() * 0)
                continue
            y = forward(center.net, state, data)
            fitloss = objective(y, rows[-1], source)
            change = (y - ref).square().sum(1).mean()
            losses.append(active * (fitloss + ARMS[k][-1] * change))
        costs = torch.stack(losses)
        opt.zero_grad(set_to_none=True)
        costs.sum().backward()
        opt.step()
        sch.step()
        with torch.no_grad():
            delta[:, 221:].copy_(
                torch.clamp(
                    delta[:, 221:],
                    (low - init[221:]) / units[221:],
                    (high - init[221:]) / units[221:],
                )
            )
            buffer.append(costs.detach())
            if step % 130 == 0 or step == limit:
                report = dict(
                    step=step,
                    loss=torch.stack(buffer).mean(0).tolist(),
                    seconds=round(time.monotonic() - t0, 2),
                )
                print("fit", report, flush=True)
                buffer.clear()
                history.append(report)
            if step % 1040 == 0 or step == limit:
                packed = (init + delta * units).detach()
                packed[:, :221] = packed[:, :221].half().float()
                if not torch.isfinite(packed).all():
                    raise ValueError("nonfinite checkpoint")
                for name, v in zip(names, packed, strict=True):
                    stem = f"joint-{seed}-{step}-{name}"
                    np.save(OUT / (stem + ".npy"), v.cpu().numpy())
            if step == limit:
                break
    write_json(
        f"joint-{seed}-training.json",
        dict(seed=seed, arms=ARMS, history=history, steps=step, epochs=epochs),
    )


def states(seed, steps):
    return {
        f"{key}-{step}": np.load(OUT / f"joint-{seed}-{step}-{key}.npy")
        for step in steps
        for key in list(ARMS)[1:]
    }


def grade(m):
    # Units are absolute. The original has a score in this same comparison.
    return (
        m["rr"]
        - 0.04 * m["loss"]
        + 0.45 * m["marco"]["mrr10"]
        + 0.10 * m["marco"]["accuracy"]
        + 0.05 * m["nli"]["accuracy"]
        + 0.10 * m["paws"]
    )


def select(seed, epochs):
    results = screen(
        Joint(states(seed, range(1040, 1040 * epochs + 1, 1040))), f"joint-{seed}"
    )
    scores = {k: grade(m) for k, m in results.items()}
    winners = {
        "balanced": max(scores, key=scores.get),
        "retrieval": max(
            scores, key=lambda k: results[k]["rr"] - 0.04 * results[k]["loss"]
        ),
        "similarity": max(
            scores, key=lambda k: results[k]["paws"] + results[k]["nli"]["accuracy"]
        ),
    }
    write_json(f"joint-{seed}-selection.json", dict(winners=winners, grades=scores))
    print("selected", winners, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1441)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--evaluate", action="store_true")
    options = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    if not options.evaluate:
        fit(options.seed, options.epochs, options.limit)
    if not options.limit:
        select(options.seed, options.epochs)
