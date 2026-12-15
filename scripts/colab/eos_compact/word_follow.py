"""Freeze validation winners, package native-compatible data and run transfer panels."""

import argparse
import json

import numpy as np
import torch

from beir import ARCHIVES, HELD_OUT
from word_bench import beir_suite
from word_domains import domains
from word_export import pack
from word_fresh import test
from word_joint import Joint, PARAMS, states
from word_prepare import BASE, OUT
from word_rotate import signal, turn
from word_transfer import evaluate


class Follow(Joint):
    def __init__(self, seed):
        winners = json.loads((OUT / f"joint-{seed}-selection.json").read_text())[
            "winners"
        ]
        weights = states(seed, (1040, 2080))
        keys = list(dict.fromkeys(winners.values()))
        self.winners = winners
        super().__init__({k: weights[k] for k in keys if k != "original"})
        self.rotation = json.loads((OUT / "release.json").read_text())["models"][
            "sense"
        ]
        self.meaning = winners["similarity"]
        self.configs["rotation"] = dict(
            self.configs[self.meaning],
            angle=self.rotation["angle"],
            codes=self.rotation["codes"],
        )

    def vectors(self, ids, n):
        out = super().vectors(ids, n)
        theta = signal(self.rotation["codes"], ids, n) * self.rotation["angle"]
        out["rotation"] = turn(out[self.meaning], theta)
        return out

    def export(self, seed):
        rows = np.load(OUT / "focus-rows.npy")
        folder = OUT / f"next-{seed}"
        folder.mkdir(exist_ok=True)
        for name in self.configs:
            if name == "original":
                continue
            base = self.meaning if name == "rotation" else name
            params = self.states[base].cpu().numpy()
            cfg = dict(zip(PARAMS, params[221:].tolist(), strict=True))
            dest = folder / ("omni-563k-" + name + ".omni")
            pack(
                BASE,
                cfg,
                dest,
                params[:221],
                1.0,
                rows,
                self.rotation if name == "rotation" else None,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1441)
    parser.add_argument(
        "panels",
        nargs="+",
        choices=("export", "beir", "transfer", "nano", "domains", "full"),
    )
    args = parser.parse_args()
    torch.set_float32_matmul_precision("highest")
    tag = f"joint-{args.seed}"
    family = Follow(args.seed)
    print("frozen", family.winners, flush=True)
    for panel in args.panels:
        if panel == "export":
            family.export(args.seed)
        elif panel == "beir":
            beir_suite(family, ARCHIVES | HELD_OUT, tag)
        elif panel == "transfer":
            evaluate(family, tag)
        elif panel == "domains":
            domains(family, tag)
        else:
            test(family, tag, panel)
