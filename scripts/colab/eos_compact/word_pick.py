"""Freeze length-aware pooling before reading the five new test tasks."""

import json

from word_prepare import OUT, batches
from word_adapt import Adaptive
from word_gain import write_json
from word_study import auc
from word_bench import contrast, seen_texts, sts


def choose():
    scan = json.loads((OUT / "adapt-beir.json").read_text())
    variants = (
        "original",
        "short",
        "short-order-0.4",
        "short-order-0.7",
        "short-order-1.0",
    )
    family = Adaptive({name: scan["configs"][name] for name in variants})
    labels, lines = [], []
    for b in batches("paws_validation"):
        labels.extend(b["label"])
        lines.extend(
            x for pair in zip(b["sentence1"], b["sentence2"], strict=True) for x in pair
        )
    dev = {}
    for name, v in family.encode(lines).items():
        score = (v[::2] * v[1::2]).sum(1)
        dev[name] = auc(labels, score.cpu().numpy())
    similarity = sts(family, seen_texts())
    probes = contrast(family)
    # Secondary decisions after seeing the initial six-way scan.
    # Treat all six corpora and the short probes as explored.
    best = max(x["macro"] for x in scan["paired"].values())
    options = [
        name
        for name in variants
        if name.startswith("short-order")
        and scan["paired"][name]["macro"] >= best - 0.001
        and similarity[name]["stsb"]["spearman"]
        >= similarity["original"]["stsb"]["spearman"] - 0.01
    ]
    if not options:
        raise ValueError("no model clears the search and similarity floors")
    selected = max(options, key=dev.get)
    for name in variants:
        print(
            name,
            round(dev[name], 4),
            *(round(x["spearman"], 4) for x in similarity[name].values()),
            {k: v["wins"] for k, v in probes[name].items()},
        )
    print("selected", selected)
    write_json(
        "choice.json",
        dict(
            selected=selected,
            best=best,
            eligible=options,
            paws_validation=dev,
            similarity=similarity,
            contrast=probes,
            configs=family.configs,
        ),
    )
    write_json("frozen.json", family.configs)


if __name__ == "__main__":
    choose()
