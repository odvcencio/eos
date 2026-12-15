"""Compare direct answer generation with generating a position in the same three notes."""

from collections import Counter
from pathlib import Path
import random

from check_gates import rows
from evaluate_lm import normalized

LABELS = "ABC"


def train_label(item, rng=None):
    lines = item["context"].split("\n")
    if not 1 <= len(lines) <= 3 or any(not s.startswith("Q: ") or s.count(" A: ") != 1 for s in lines):
        return None
    if rng is not None and rng.random() < 0.25:
        rng.shuffle(lines)
    gold = {normalized(v, "open_nq") for v in [item["answer"], *item["aliases"]]} - {""}
    possible = [i for i, s in enumerate(lines) if normalized(s.split(" A: ")[1], "open_nq") in gold]
    if not possible:
        return None
    return {
        **item,
        "context": "\n".join(lines),
        "answer": LABELS[possible[0]],
        "tags": ["choose"],
        "aliases": [],
    }


def extract(label, ids, notes):
    if len(label) != 1 or label not in LABELS:
        return ""
    i = LABELS.index(label)
    return notes[ids[i]][1] if i < len(ids) else ""


def build():
    from tasks import SEED, save_examples

    rng = random.Random(SEED + 199)
    root = Path("examples")
    for part in ("train", "dev"):
        cases = rows(root / f"notes_{part}.jsonl")
        cases = [y for x in cases if (y := train_label(x, rng if part == "train" else None)) is not None]
        print(part, Counter(y["answer"] for y in cases))
        save_examples("pick_" + part, cases)
    # All final questions remain in the denominator, including retrieval misses.
    for part in ("closed_dev", "closed"):
        queries = rows(root / f"notes_{part}.jsonl")
        save_examples("pick_" + part, [{**x, "tags": ["choose"]} for x in queries])


if __name__ == "__main__":
    build()
