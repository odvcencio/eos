"""Cross-check all six retrieval tasks before reporting paired, task-balanced comparisons."""

import argparse
import json
import math
from pathlib import Path
from statistics import fmean

from compare_retrieval import compare, exclude, read
from run import LOW_BIT_SOURCES, SECONDARY, WIDE_VOCABS, low_bit_choices, digest

PRIMARY = {"fiqa": 648, "scifact": 300, "nfcorpus": 323}
SECOND = {"scidocs": 1000, "arguana": 1406, "trec-covid": 50}
CONTROLS = ("minilm", "bge", "qwen", "potion2", "potion8", "staticmrl")


def checked(data, expected):
    if set(data) != set(expected):
        raise ValueError(f"incomplete task set {list(data)}")
    for task, values in data.items():
        if len(values) != expected[task] or not all(
            math.isfinite(x) and 0 <= x <= 1.000001 for x in values.values()
        ):
            raise ValueError(f"invalid scores on {task}")
    return data


def macro(data):
    return fmean(fmean(v.values()) for v in data.values())


def pairs():
    for name in CONTROLS:
        file = Path("ref-" + name + ".json")
        yield name, file, Path("held_out") / file, None
    for name in SECONDARY:
        file = Path("bench-" + name + ".json")
        yield name, Path("retrieval/32768") / file, Path("held_out") / file, None
    for wide, sizes in [(False, LOW_BIT_SOURCES), (True, (*WIDE_VOCABS, 32768))]:
        for size in sizes:
            folder = Path("wide_planes" if wide else "planes") / str(size)
            fitted = json.loads((folder / "fit.json").read_text())
            for name, _, _ in low_bit_choices(size, wide):
                package = folder / (name + ".pyz")
                if digest(package) != fitted[name]["sha256"]:
                    raise ValueError(f"corrupt model {package}")
                file = "bench-" + name + ".json"
                yield f"{size}/{name}", folder / "main" / file, folder / "second" / file, package


def report():
    overlap = json.loads(Path("held_out/overlap.json").read_text())
    evidence = {}
    predictions = {}
    filtered = {}
    anchor = None
    for key, first, last, package in pairs():
        main = checked(read(first), PRIMARY)
        second = checked(read(last), SECOND)
        clean = exclude(second, overlap)
        combined = {**main, **second}
        if anchor is None:
            anchor = {k: set(v) for k, v in combined.items()}
        if any(set(v) != anchor[k] for k, v in combined.items()):
            raise ValueError(f"different query ids for {key}")
        if key in predictions:
            # The 512d reference is independently packed by both export recipes.
            if predictions[key] != combined or digest(package) != evidence[key]["model_sha256"]:
                raise ValueError(f"duplicate outputs differ for {key}")
            continue
        predictions[key] = combined
        filtered[key] = {**main, **clean}
        row = {
            "ndcg_at_10": {k: fmean(v.values()) for k, v in combined.items()},
            "first_three": macro(main),
            "next_three": macro(second),
            "all_six": macro(combined),
            "all_six_excluding_overlaps": macro(filtered[key]),
            "files": {str(p): digest(p) for p in (first, last)},
        }
        if package:
            row.update(model_path=str(package), model_sha256=digest(package), bytes=package.stat().st_size)
        evidence[key] = row
    tests = [
        ("8192/full-tiny-vectors-128-q1", "potion2"),
        ("8192/full-tiny-vectors-128-q1", "potion8"),
        ("8192/full-vectors-256-q1", "potion8"),
        ("8192/full-vectors-512-q1", "potion8"),
        ("8192/full-vectors-512-q1", "staticmrl"),
        ("16384/full-vectors-512-q1", "potion8"),
        ("32768/full-vectors-512-q1", "potion8"),
        ("32768/full-vectors-512-q1", "staticmrl"),
        ("32768/full-vectors-512-q1", "minilm"),
        ("32768/full-vectors-512-q1", "full-vectors-512"),
        ("32768/full-vectors-512-q1", "8192/full-vectors-512-q1"),
        ("both-vectors-256", "vectors-256"),
        ("inkling-vectors-256", "vectors-256"),
        ("qwen4-vectors-256", "vectors-256"),
        ("fused-256", "vectors-256"),
        ("full-qwen4-vectors-256", "full-vectors-256"),
    ]
    contrasts = []
    for a, b in tests:
        item = {"model": a, "control": b}
        for key, group in [("all", predictions), ("excluding_overlaps", filtered)]:
            item[key] = compare(group[a], group[b])
        contrasts.append(item)
        print(a, b, "delta", round(item["all"]["delta"], 5), item["all"]["ci95"])
    return {
        "primary": PRIMARY,
        "secondary": SECOND,
        "excluded": {k: len(v["exclude_from_clean"]) for k, v in overlap.items()},
        "models": evidence,
        "paired": contrasts,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("retrieval-comparison.json"))
    args = ap.parse_args()
    args.out.write_text(json.dumps(report(), indent=2, allow_nan=False) + "\n")
