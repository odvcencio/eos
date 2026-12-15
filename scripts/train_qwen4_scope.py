"""Train an optional word-level scope tagger for the Qwen4 evidence head.

The target at each word is control, desired or excluded. Only a confident
exclusion changes the underlying projection. The Qwen4 weights stay frozen.
"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from qwen4_scope_data import curriculum_examples, examples, read_roles, role_examples, supplement_examples
from train_qwen4_intent import checked_pairs, table_encoder, HIDDEN


class Scope(nn.Module):
    def __init__(self, hidden=2048, width=12):
        super().__init__()
        self.width = width
        self.rnn = nn.RNN(hidden, width, batch_first=True, bidirectional=True, nonlinearity="tanh")
        self.out = nn.Linear(2 * width, 3)

    def forward(self, ids, lengths, x):
        p = nn.utils.rnn.pack_padded_sequence(ids, lengths, batch_first=True, enforce_sorted=False)
        p = nn.utils.rnn.PackedSequence(x[p.data], p.batch_sizes, p.sorted_indices, p.unsorted_indices)
        y, _ = self.rnn(p)
        y, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=ids.shape[1])
        return self.out(y)

    def to_dict(self):
        r = self.rnn

        def g(t):
            return t.detach().cpu().numpy().ravel().tolist()

        return {
            "width": self.width,
            "input": g(torch.cat([r.weight_ih_l0, r.weight_ih_l0_reverse])),
            "recurrent": g(torch.cat([r.weight_hh_l0, r.weight_hh_l0_reverse])),
            "bias": g(torch.cat([r.bias_ih_l0 + r.bias_hh_l0, r.bias_ih_l0_reverse + r.bias_hh_l0_reverse])),
            "output": g(self.out.weight),
            "offset": g(self.out.bias),
        }


def span_loss_value(z, t):
    """Equal-weight spans: target-vs-other and target-vs-neutral softplus."""
    labeled = t > 0
    if not bool(labeled.any()):
        return z.sum() * 0.0
    b, steps = t.shape
    changed = torch.ones_like(labeled)
    changed[:, 1:] = t[:, 1:] != t[:, :-1]
    start = labeled & changed
    span = torch.cumsum(start.to(torch.long), dim=1) - 1
    row = torch.arange(b, device=z.device).unsqueeze(1)
    flat = (row * steps + span.clamp(min=0))[labeled]
    counts = torch.bincount(flat, minlength=b * steps).to(z.dtype)
    weight = torch.zeros(t.shape, dtype=z.dtype, device=z.device)
    weight[labeled] = 1.0 / counts[flat]
    tc = t.clamp(0, 2)
    target = z.gather(-1, tc.unsqueeze(-1)).squeeze(-1)
    other = z.gather(-1, (3 - tc).clamp(1, 2).unsqueeze(-1)).squeeze(-1)
    per = 0.5 * (nn.functional.softplus(other - target) +
                nn.functional.softplus(z[..., 0] - target))
    return (weight * per).sum() / start.sum().clamp(min=1)


def fit(x, train, dev, seed=41, curriculum=False, lr=.007, width=12, span_loss=0.0):
    if width not in (12, 24) or not 0 < lr <= .1 or not 0 <= span_loss <= 2 or not train:
        raise ValueError("invalid scope width, learning rate or training data")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    V = torch.tensor(np.asarray(x, dtype=np.float32)).detach()
    V.requires_grad_(False)
    m = Scope(V.shape[1], width)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss(ignore_index=-100)
    g = torch.Generator().manual_seed(seed)

    def batch(data, idx):
        seq = [data[i] for i in idx]
        lens = torch.tensor([len(a[0]) for a in seq])
        T = int(lens.max()) if len(seq) else 0
        ix = torch.zeros(len(seq), T, dtype=torch.long)
        tg = torch.full((len(seq), T), -100, dtype=torch.long)
        for j, (a, b) in enumerate(seq):
            ix[j, : len(a)] = torch.tensor(a)
            tg[j, : len(b)] = torch.tensor(b)
        return ix, lens, tg

    def run(data, tr):
        m.train(tr)
        idx = torch.randperm(len(data), generator=g).tolist() if tr else list(range(len(data)))
        tot = 0.0
        n = 0
        ok = 0
        with torch.set_grad_enabled(tr):
            for s in range(0, len(idx), 96):
                ids, lengths, t = batch(data, idx[s : s + 96])
                if tr and curriculum:
                    # Row zero is a zero vector. Mask descriptor context only.
                    end = t > 0
                    end[:, :-1] &= t[:, 1:] != t[:, :-1]
                    ids[(t > 0) & ~end & (torch.rand(t.shape, generator=g) < .2)] = 0
                z = m(ids, lengths, V)
                loss = ce(z.reshape(-1, 3), t.reshape(-1))
                # Track unweighted cross entropy in both training and validation.
                ce_value = loss.item()
                if tr and curriculum and bool(end.any()):
                    delta = (z[..., 1] - z[..., 2])[end]
                    sign = torch.where(t[end] == 1, 1., -1.)
                    loss = loss + 0.25 * nn.functional.softplus(-sign * delta).mean()
                if tr and span_loss:
                    loss = loss + span_loss * span_loss_value(z, t)
                if tr:
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                c = int((t != -100).sum())
                tot += ce_value * c
                n += c
                ok += int(((z.argmax(-1) == t) & (t != -100)).sum())
        return tot / max(n, 1), ok / max(n, 1)

    best = 1e30
    state = None
    p = 0
    best_ep = 0
    best_da = 0.0
    best_tr = 0.0
    for ep in range(36):
        tr, _ = run(train, True)
        dv, da = run(dev, False) if len(dev) else (tr, 0.0)
        if not np.isfinite(dv):
            raise ValueError("nonfinite loss")
        if dv < best - 1e-6:
            best = dv
            state = deepcopy(m.state_dict())
            best_ep = ep
            best_da = da
            best_tr = tr
            p = 0
            print(ep, round(tr, 5), round(dv, 5), round(da, 5), flush=True)
        else:
            p += 1
            if p >= 6:
                break
    if state:
        m.load_state_dict(state)
    return m.to_dict(), {
        "best_epoch": best_ep,
        "epochs": ep + 1,
        "dev_loss": float(best),
        "dev_accuracy": float(best_da),
        "train_loss": float(best_tr),
    }


def train(adapter, model_dir, training, validation, output, curriculum=False,
          supplement=False, seed=41, lr=.007, width=12, roles=None, span_loss=0.0):
    if not 0 <= span_loss <= 2:
        raise ValueError("span loss weight must be in [0, 2]")
    base = json.loads(adapter.read_text())
    if (
        base["revision"] != model_dir.name
        or base["version"] != 2
        or base["hidden"] != HIDDEN
        or "scope" in base["intent"]
    ):
        raise ValueError("expected an unmodified intent adapter of the supplied revision")
    pairs = checked_pairs(training, [])
    dev = checked_pairs(
        validation, [{"question": "Follow the chain for " + phrase} for pair in pairs for phrase in pair]
    )
    if not pairs or not dev:
        raise ValueError("need disjoint training and validation pairs")
    rows = table_encoder(model_dir)
    vocab = {}
    matrix = [np.zeros(HIDDEN)]

    def encode(data):
        result = []
        for words, labels in data:
            ids = []
            for word in words:
                if word not in vocab:
                    vocab[word] = len(matrix)
                    matrix.append(rows(word)[0].mean(0))
                ids.append(vocab[word])
            result.append((ids, labels))
        return result

    fitting = encode(curriculum_examples(pairs, seed) if curriculum else examples(pairs))
    if supplement:
        fitting.extend(encode(supplement_examples(pairs, seed)))
    if roles:
        fitting.extend(encode(role_examples(pairs, read_roles(roles), seed)))
    checking = encode(examples(dev, validation=True))
    scope, report = fit(np.stack(matrix), fitting, checking, curriculum=curriculum,
                        seed=seed, lr=lr, width=width, span_loss=span_loss)
    base["intent"]["scope"] = scope
    if roles or span_loss:
        report["span_loss"] = span_loss
    report.update(
        curriculum=curriculum, supplement=supplement, seed=seed, lr=lr, width=width,
        train_sequences=len(fitting),
        validation_sequences=len(checking),
        words=len(vocab),
        revision=base["revision"],
        parameters=sum(len(v) for k, v in scope.items() if k != "width"),
        inputs={
            str(p.name): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (training, validation, adapter, roles) if p is not None
        },
    )
    output.mkdir()
    for name, obj in [("adapter", base), ("metrics", report)]:
        (output / (name + ".json")).write_text(json.dumps(obj, allow_nan=False) + "\n")
    print(report)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("model-dir", "adapter", "training", "validation", "output"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--curriculum", action="store_true",
                    help="mix topics, mask context words and emphasize role boundaries")
    ap.add_argument("--supplement", action="store_true", help="vary contrast syntax independently")
    ap.add_argument("--roles", type=Path, help="JSON role templates for OOD role grounding")
    ap.add_argument("--span-loss", type=float, default=0.0, help="equal-per-span loss weight in [0, 2]")
    ap.add_argument("--lr", type=float, default=.007)
    ap.add_argument("--seed", type=int, default=41)
    ap.add_argument("--width", type=int, choices=[12, 24], default=12)
    train(**vars(ap.parse_args()))
