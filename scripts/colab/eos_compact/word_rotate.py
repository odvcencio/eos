"""Fit a small meaning-sensitive rotation with controls for NLI shortcuts."""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT
from word_bench import packed, chunks, beir_suite
from word_domains import domains
from word_focus import Focus, chosen, CORE
from word_gain import write_json
from word_pool import blocks, rotate
from word_prepare import reference, OUT
from word_transfer import evaluate

V = 8192


def patterns(tok):
    mined = json.loads((OUT / "meaning-cues.json").read_text())["features"]
    # This is a deliberately small English prior, independent of the
    # learned dictionary. Apostrophe+t covers contracted auxiliaries.
    markers = (
        "no",
        "not",
        "never",
        "without",
        "nothing",
        "neither",
        "nor",
        "none",
        "unable",
        "cannot",
        "'t",
        "’t",
    )

    def encode(text):
        ids = tok.encode(text, add_special_tokens=False).ids
        if len(ids) not in (1, 2) or any(i < 5 for i in ids):
            raise ValueError(f"unsupported cue {text!r}")
        return ids[-1] + (V * ids[0] if len(ids) == 2 else 0)

    return dict(
        mined=[x["code"] for x in mined], english=sorted(set(map(encode, markers)))
    )


def signal(codes, ids, n):
    terms = torch.as_tensor(codes, device=ids.device, dtype=torch.int32)
    if not len(ids):
        return torch.zeros_like(n, dtype=torch.float32)
    doc = torch.repeat_interleave(
        torch.arange(len(n), device=n.device), n, output_size=len(ids)
    )
    pair = ids[1:] + V * ids[:-1]
    hit = torch.isin(ids, terms)
    hit[1:] |= (doc[:-1] == doc[1:]) & torch.isin(pair, terms)
    # A repeated cue does not multiply the penalty. Ambiguous longer
    # texts can contain many different claims of either polarity.
    raw = torch.zeros_like(n, dtype=torch.float32).scatter_reduce_(
        0, doc, hit.float(), "amax"
    )
    return raw / (1 + ((n.float() - 20).clamp_min(0) / 24).square())


def turn(v, angle):
    a = angle[:, None]
    return a.cos() * v + a.sin() * rotate(v)


class Center:
    def __init__(self, checkpoint="focus"):
        self.tok = reference().tok
        self.base = chosen()
        self.net = Focus(self.base, np.load(OUT / "focus-rows.npy")).cuda().eval()
        self.net.assign(
            torch.as_tensor(np.load(OUT / (checkpoint + ".npy")), device="cuda")
        )

    def base_vectors(self, ids, n):
        f = blocks(ids, n, self.net.signs, self.net.w, CORE)
        order = sum(
            self.base[k] * f[:, CORE.index(k)]
            for k in ("position", "role", "next", "skip")
        )
        order /= 1 + (n[:, None].float() / self.base["order_length"]).square()
        result = self.net.encode(ids, n)[0] if len(ids) else f[:, 0]
        return F.normalize(result + order)


@torch.inference_mode()
def metrics(center, spec, source):
    # The identities dot(R_a q, R_b d) = dot(R_(a-b) q, d)
    # let us fit a single angle on compact per-pair statistics.
    parts = []
    with np.load(OUT / (source + ".npz")) as raw:
        size = len(raw["q"])
        data = np.stack([raw[k] for k in ("q", "p", "n")], 1)
    for i in range(0, size, 512):
        block = torch.as_tensor(
            data[i : i + 512].reshape(-1, data.shape[-1]).astype(np.int32),
            device="cuda",
        )
        mask = block != 0
        ids, n = block[mask], mask.sum(1)
        x = center.base_vectors(ids, n)
        q, p, t = x.view(-1, 3, 512).unbind(1)
        values = [
            (q * p).sum(1),
            (q * t).sum(1),
            (rotate(q) * p).sum(1),
            (rotate(q) * t).sum(1),
        ]
        for codes in spec.values():
            a, b, c = signal(codes, ids, n).view(-1, 3).unbind(1)
            values.extend([a - b, a - c])
        parts.append(torch.stack(values))
    scores = torch.cat(parts, 1)
    report = {}
    for i, k in enumerate(spec):
        angles = torch.arange(0, 17, device="cuda").float()[:, None] / 16
        x, y = angles * scores[4 + 2 * i], angles * scores[5 + 2 * i]
        qp = x.cos() * scores[0] + x.sin() * scores[2]
        qn = y.cos() * scores[1] + y.sin() * scores[3]
        # Penalize damage to an entailing pair as well as wrong ranking.
        gap = qp - qn
        cost = F.softplus((0.04 - gap) * 16) / 16 + 0.4 * (qp - scores[0]).abs()
        history = torch.stack(
            [
                angles[:, 0],
                cost.mean(1),
                (gap > 0).float().mean(1),
                gap.mean(1),
                (qp - scores[0]).abs().mean(1),
            ],
            dim=1,
        ).tolist()
        report[k] = [
            dict(angle=a, cost=c, accuracy=acc, gap=g, positive_shift=s)
            for a, c, acc, g, s in history
        ]
    return report, size


def fit():
    center = Center()
    spec = patterns(center.tok)
    train, count = metrics(center, spec, "nli")
    best = {
        key: min(rows, key=lambda row: row["cost"])["angle"]
        for key, rows in train.items()
    }
    dev, n = metrics(center, spec, "nli_dev")
    for name, a in best.items():
        print(name, a, "dev", dev[name][0], dev[name][round(a * 16)], flush=True)
    write_json(
        "meaning.json",
        dict(codes=spec, selected=best, train=train, dev=dev, n=count, dev_n=n),
    )


class Meaning(Center):
    def __init__(self):
        super().__init__()
        data = json.loads((OUT / "meaning.json").read_text())
        self.configs = {"original": {"base": "focus"}}
        for k, a in data["selected"].items():
            self.configs[k] = {"angle": a, "codes": data["codes"][k]}
        self.configs["moderate"] = {"angle": 0.5, "codes": data["codes"]["english"]}

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        out = {k: torch.empty(len(texts), 512, device="cuda") for k in self.configs}
        for i, j, ids, n in chunks(packed(self.tok, texts, cache)):
            v = self.base_vectors(ids, n)
            out["original"][i:j] = v
            for name, cfg in self.configs.items():
                if name == "original":
                    continue
                a = signal(cfg["codes"], ids, n) * cfg["angle"]
                out[name][i:j] = turn(v, a)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.train:
        fit()
    else:
        from word_fresh import test

        enc = Meaning()
        evaluate(enc, "meaning")
        domains(enc, "meaning")
        test(enc, "meaning", "nano")
        beir_suite(enc, ARCHIVES | HELD_OUT, "meaning")
