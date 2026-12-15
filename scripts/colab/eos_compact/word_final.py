"""Combine validation-selected salience and an NLI-calibrated cosine transform."""

import argparse
import json
import numpy as np
import torch

from beir import ARCHIVES, HELD_OUT
from word_bench import packed, chunks, beir_suite
from word_domains import domains
from word_fresh import test
from word_gain import write_json
from word_prepare import OUT
from word_rotate import Center, metrics, patterns, signal, turn
from word_transfer import evaluate
from word_wide import evaluate_wide


def calibrate(refit=False):
    if refit:
        from word_sweep import factory, PENALTIES
        from word_gate import train

        winner, selected = "free", "trial-free-1441"
        train(make_gate=factory, tag=selected, seed=1441, penalty=PENALTIES[winner])
    else:
        choice = json.loads((OUT / "trial-selection.json").read_text())
        winner = choice["winner"]
        selected = choice["trials"][winner]["chosen"]
    np.save(OUT / "tuned.npy", np.load(OUT / (selected + ".npy")))
    result = {"winner": winner, "checkpoint": selected, "models": {}}
    for name, checkpoint in (("sense", "focus"), ("refined", "tuned")):
        core = Center(checkpoint)
        codes = patterns(core.tok)["english"]
        # A second objective targets entailment accuracy and caps the
        # mean displacement of the positive-pair cosine at one point.
        dev, n = metrics(core, {"english": codes}, "nli_dev")
        eligible = [x for x in dev["english"] if x["positive_shift"] <= 0.01]
        pick = max(eligible, key=lambda r: (r["accuracy"], -r["cost"], -r["angle"]))
        print(name, pick, flush=True)
        result["models"][name] = dict(
            source=checkpoint, codes=codes, angle=pick["angle"], n=n, dev=dev["english"]
        )
    write_json("release.json", result)


class Combined:
    def __init__(self):
        self.recipe = json.loads((OUT / "release.json").read_text())["models"]
        self.base = Center()
        self.tuned = Center("tuned")
        self.configs = {
            "original": {"checkpoint": "focus"},
            "tuned": {"checkpoint": "tuned"},
            **{
                k: {a: v[a] for a in ("source", "codes", "angle")}
                for k, v in self.recipe.items()
            },
        }
        self.tok = self.base.tok

    @torch.inference_mode()
    def encode(self, texts, cache=None):
        out = {k: torch.empty(len(texts), 512, device="cuda") for k in self.configs}
        for i, j, ids, n in chunks(packed(self.tok, texts, cache)):
            for key, other, family in (
                ("original", "sense", self.base),
                ("tuned", "refined", self.tuned),
            ):
                v = family.base_vectors(ids, n)
                cfg = self.recipe[other]
                out[key][i:j] = v
                out[other][i:j] = turn(v, signal(cfg["codes"], ids, n) * cfg["angle"])
        return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    if args.train or args.refit:
        calibrate(args.refit)
    elif args.full:
        test(Combined(), "release", "full")
    else:
        enc = Combined()
        evaluate(enc, "release")
        domains(enc, "release")
        test(enc, "release", "nano")
        evaluate_wide(enc, "release")
        beir_suite(enc, ARCHIVES | HELD_OUT, "release")
