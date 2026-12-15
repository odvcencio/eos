"""Compute paired intervals for the frozen Focus experiments from exported scores."""

import argparse
import json
from pathlib import Path

from word_report import balanced


def read(p):
    return json.loads(p.read_bytes())


def prior(root, panel, name):
    base = root / "colab"
    if panel == "beir":
        return {
            k: v
            for folder in ("verified", "colab/secondary/held_out")
            for k, v in read(root / folder / f"ref-{name}.json")["scores"].items()
        }
    (path,) = base.glob(f"word-*/{name}-{panel}.json")
    return read(path)["search"][name]


def extract(raw):
    return {task: r["per_query"] for task, r in raw.items()}


def evaluate(root, previous, panel):
    source = (
        root
        / {
            "beir": "roundone",
            "nano": "roundone",
            "domains": "roundtwo",
            "full": "broad",
        }[panel]
    )
    sketch = read(source / f"sketch-{panel}.json")
    if sketch["selected"] != {"3": 0.2, "4": 0.2}:
        raise ValueError("expected development calibration at 0.2")
    tasks = sketch["scores"]
    scores = {
        name: {task: values[name]["per_query"] for task, values in tasks.items()}
        for name in ("4dense", "3dense", "3terms", "4terms")
    }
    if panel != "full":
        other = read(source / f"joint-1441-{panel}.json")
        raw = other["scores" if panel == "beir" else "search"]
        for k, v in raw.items():
            scores["focus" if k == "original" else k] = extract(v)
    scores["minilm"] = extract(prior(previous, panel, "minilm"))
    scores["staticmrl"] = extract(prior(previous, panel, "staticmrl"))

    # Confidence intervals are paired within task, with equal task weights.
    # Each public reference was scored earlier on the same query IDs.
    def report(subset):
        report = balanced(subset, reference="4dense")
        names = ["minilm", "staticmrl", "3dense"]
        if "focus" in subset:
            names.append("focus")
        challenger = balanced(
            {k: subset[k] for k in ["3terms", *names]}, reference="3terms"
        )
        report["comparisons"].update(challenger["comparisons"])
        if "focus" in subset:
            swaps = balanced(
                {
                    k: v
                    for k, v in subset.items()
                    if k in ("focus", "search-2080", "meaning-1040", "rotation")
                },
                reference="focus",
            )
            report["comparisons"].update(swaps["comparisons"])
        return report

    if panel == "full":
        return {
            task: report({k: {task: v[task]} for k, v in scores.items()})
            for task in tasks
        }
    result = report(scores)
    if panel in ("nano", "domains"):
        # Reuse the same exclusion list for every method, including Q4.
        blocked = {k: set(v["exclude_from_clean"]) for k, v in other["overlap"].items()}
        filtered = {
            key: {
                task: {qid: s for qid, s in values.items() if qid not in blocked[task]}
                for task, values in rows.items()
            }
            for key, rows in scores.items()
        }
        if all(filtered["4dense"].values()):
            result["filtered"] = report(filtered)
    return {panel: result}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("panels", nargs="+", choices=("beir", "nano", "domains", "full"))
    options = p.parse_args()
    results = {}
    for key in options.panels:
        updates = evaluate(options.run, options.previous, key)
        for k, v in updates.items():
            print(k, v["n"], v["macro"], v["comparisons"]["3terms-4dense"], flush=True)
        results.update(updates)
    (options.run / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
