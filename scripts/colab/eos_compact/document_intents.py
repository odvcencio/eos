"""Refit only document gates, with equal weight per instruction and explicit near misses."""

import json
from pathlib import Path
import random
import re
import shutil

from tokenizers import Tokenizer

import numpy as np

from document_gates import measure
from qa_common import read_cases
from robust_gates import fit_gates
from tasks import SEED


def norm(q):
    return re.sub("[^a-z0-9]", "", q.lower())


def prompts(group):
    result = []
    for key, rows in group.items():
        tags = {"negative": [], "news": ["news"], "review": ["review"], "pair": ["news", "review"]}[key]
        result.extend({"question": q, "tags": tags} for q in rows)
    return result


def expand(forms, reserved):
    articles = [
        "the article",
        "this news story",
        "the news item above",
        "this story",
        "the report",
        "the article above",
        "the following news article",
        "this headline",
    ]
    reviews = [
        "this review",
        "the movie review",
        "the book review",
        "the review above",
        "this customer review",
    ]
    shared = ["the text", "this passage", "the document above", "this paragraph", "this piece"]
    splits = [[], []]
    for label, frames in forms.items():
        subjects = {
            "news": articles + shared,
            "review": reviews + shared,
            "negative": articles + reviews + shared,
        }[label]
        for i, f in enumerate(frames):
            if f.count("{doc}") != 1:
                raise ValueError("expected one slot")
            for doc in subjects:
                q = f.format(doc=doc)
                k = norm(q)
                if k in reserved:
                    continue
                reserved.add(k)
                splits[int(i % 5 == 0)].append(
                    {"question": q, "tags": [] if label == "negative" else [label]}
                )
    return splits


def compose(extra, reserved, rng):
    splits = [[], []]

    def add(i, q, tags):
        k = norm(q)
        if k not in reserved:
            splits[int(i % 5 == 0)].append({"question": q, "tags": tags})
            reserved.add(k)

    for i, f in enumerate(extra["abstract"]):
        for concept in [
            "sentiment",
            "news coverage",
            "writing reviews",
            "media studies",
            "a newspaper column",
            "review polarity",
            "topic classification",
            "positive feedback",
            "news reporting",
            "literary criticism",
            "an article",
            "a headline",
            "social media",
            "consumer reviews",
            "critical writing",
        ]:
            add(i, f.format(concept=concept), [])
    phrases = extra["compose"]
    for i, f in enumerate(phrases["mixed"]):
        for j in range(40):
            a, b = (rng.choice(phrases[x]) for x in ("news", "review"))
            if j % 2:
                a, b = b, a
            add(i, f.format(a=a, b=b), ["news", "review"])
    return splits


def cutoff(scores, y):
    if not y.any() or y.all():
        raise ValueError("calibration needs positives and negatives")

    def quality(t):
        selected = scores >= t
        correct = (selected & y).sum()
        # Precision weighs slightly more than recall. Evaluate the trade-off
        # on held-out instruction frames, never on document labels.
        return correct / (selected.sum() + 0.64 * y.sum()), -abs(t - 0.65)

    return float(max(np.linspace(0.1, 0.995, 180), key=quality))


def refit():
    extra = json.loads(Path("document_intents.json").read_text())
    rng = random.Random(SEED + 28)
    held = {norm(x["question"]) for x in prompts(extra["test"])}
    for q in json.loads(Path("plain_questions.json").read_text())["negative"]:
        held.add(norm(q))
    for x in read_cases("plain"):
        held.add(norm(x["question"]))
    train, dev = {}, {}
    for part, dest in [("train", train), ("dev", dev)]:
        for task in ("news", "review"):
            for x in read_cases(f"plain_{task}_{part}"):
                key = norm(x["question"])
                if key in held:
                    raise ValueError("held instruction in training")
                if part == "dev" and key in train:
                    continue
                dest[key] = {"question": x["question"], "tags": x["tags"]}
    extra_rows = prompts(extra["train"])
    rng.shuffle(extra_rows)
    for i, x in enumerate(extra_rows):
        k = norm(x["question"])
        if k in held or k in train or k in dev:
            raise ValueError("duplicate or test prompt")
        (dev if i % 5 == 0 else train)[k] = x
    blocked = held | train.keys() | dev.keys()

    def background(split, n):
        return [
            {"question": x["question"], "tags": []}
            for x in rng.sample(read_cases(split), n)
            if norm(x["question"]) not in blocked
        ]

    negatives = background("instructions", 3600) + background("specialists", 1600)
    valid = background("dev", 256)
    # Balance source diversity without allowing repeated label menus to
    # dominate the learned weights. Only dev selects cutoffs.
    data = list(train.values()) * 32 + negatives
    valid += list(dev.values()) * 4
    synthetic, validation = expand(extra["frames"], blocked)
    pairs, held_pairs = compose(extra, blocked, rng)
    data += synthetic * 8 + pairs * 4
    valid += validation + held_pairs
    base = Path("small_general")
    tok = Tokenizer.from_file(str(base / "tokenizer.json"))
    groups = ["news", "review"]
    fitted = fit_gates(groups, data, valid, tok, cap=512, cut_fn=cutoff)
    dest = Path("document_bank")
    for name in groups:
        src = Path("plain_" + name) / "adapters" / name
        spec = json.loads((src / "needle_spec.json").read_text())
        out = dest / name
        out.mkdir(exist_ok=True, parents=True)
        for file in ("adapter_config.json", "adapter_model.safetensors"):
            shutil.copyfile(src / file, out / file)
            if (src / file).read_bytes() != (out / file).read_bytes():
                raise ValueError("changed adapter factors")
        spec["token_gate"] = {**fitted[name], "requires_context": True}
        (out / "needle_spec.json").write_text(json.dumps(spec, allow_nan=False))
    paired = Path("document_gates")
    probe_sets = {"new_" + k: prompts({k: v}) for k, v in extra["test"].items()}
    before = [Path("updated/adapters"), Path("plain_news/adapters"), Path("plain_review/adapters")]
    measure(before, base, paired / "control", probe_sets)
    measure([before[0], dest], base, paired / "balanced", probe_sets)


if __name__ == "__main__":
    refit()
