"""Three seeds per regularization level with a validation-only selection rule."""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F

from beir import ARCHIVES, HELD_OUT
from word_bench import beir_suite, packed, chunks
from word_domains import domains
from word_focus import Focus
from word_fresh import test
from word_gain import write_json
from word_gate import chosen, train
from word_pool import blocks
from word_prepare import OUT, reference
from word_transfer import evaluate
from word_wide import evaluate_wide

SEEDS = (1337, 1441, 1607)
PENALTIES = {"standard": 0.95, "flex": 0.18, "free": 0.03}


def factory(groups, held):
    # All repeats use the same bins from the training portion of replay.
    return Focus(chosen(), np.load(OUT / "focus-rows.npy"))


def fit():
    trials = {}
    for label, penalty in PENALTIES.items():
        scores = []
        for seed in SEEDS:
            tag = (
                "focus"
                if seed == 1337 and label == "standard"
                else f"trial-{label}-{seed}"
            )
            log = OUT / (tag + ".json")
            if not log.exists():
                train(make_gate=factory, tag=tag, seed=seed, penalty=penalty)
            data = json.loads(log.read_text())
            if (
                data["seed"] != seed
                or data.get("penalty", 0.95) != penalty
                or data["params"] != 221
                or data["history"][-1]["step"] != 1440
            ):
                raise ValueError("incomplete or inconsistent trial")
            best = min(data["history"][1:], key=lambda r: r["loss"])
            if best["loss"] != data["best"]:
                raise ValueError("saved checkpoint mismatch")
            scores.append(
                dict(
                    tag=tag,
                    seed=seed,
                    step=best["step"],
                    loss=best["loss"],
                    rms=best["rms"],
                )
            )
            print(label, scores[-1], flush=True)
        # Freeze the median run in each arm. No test score selects a seed.
        ordered = sorted(scores, key=lambda s: s["loss"])
        trials[label] = dict(
            penalty=penalty,
            seeds=ordered,
            chosen=ordered[1]["tag"],
            mean=float(np.mean([s["loss"] for s in scores])),
        )
    winner = min(trials, key=lambda k: trials[k]["mean"])
    write_json("trial-selection.json", dict(trials=trials, winner=winner))
    print("selected", winner, trials[winner]["chosen"], flush=True)


class Sweep:
    def __init__(self):
        self.tok = reference().tok
        self.base = chosen()
        self.net = Focus(self.base, np.load(OUT / "focus-rows.npy")).cuda().eval()
        selection = json.loads((OUT / "trial-selection.json").read_text())
        names = {
            "original": "focus",
            **{k: v["chosen"] for k, v in selection["trials"].items()},
        }
        self.configs = {k: {"checkpoint": v} for k, v in names.items()}
        # Concatenate the three tiny neural networks. Coherence, frequency
        # features, word order and tokenization are shared across variants.
        w = torch.as_tensor(
            np.stack([np.load(OUT / (v + ".npy")) for v in names.values()]),
            device="cuda",
        ).float()
        self.w1 = w[:, :200].reshape(-1, 20)
        self.b1 = w[:, 200:210].reshape(-1)
        self.w2 = w[:, 210:220]
        self.b2 = w[:, 220]

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        out = {k: torch.empty(len(texts), 512, device="cuda") for k in self.configs}
        for i, j, ids, n in chunks(packed(self.tok, texts, cache)):
            if not len(ids):
                for v in out.values():
                    v[i:j] = 0
                continue
            cfg = self.base
            terms = ("position", "role", "next", "skip")
            ft = blocks(ids, n, self.net.signs, self.net.w, terms)
            order = sum(ft[:, k] * cfg[name] for k, name in enumerate(terms))
            order /= 1 + (n[:, None].float() / cfg["order_length"]).square()
            x, w = self.net.features(ids, n)
            hidden = F.linear(x, self.w1, self.b1).tanh().view(len(ids), -1, 10)
            score = (hidden * self.w2).sum(-1) + self.b2
            weights = w[:, None] * (1 + 0.75 * score.tanh())
            offsets = (n.cumsum(0) - n).int()
            for k, v in enumerate(out.values()):
                raw = F.embedding_bag(
                    ids,
                    self.net.signs,
                    offsets,
                    mode="sum",
                    per_sample_weights=weights[:, k].contiguous(),
                )
                v[i:j] = F.normalize(raw + order)
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.train:
        fit()
    else:
        enc = Sweep()
        evaluate(enc, "trial")
        evaluate_wide(enc, "trial")
        domains(enc, "trial")
        test(enc, "trial", "nano")
        beir_suite(enc, ARCHIVES | HELD_OUT, "trial")
