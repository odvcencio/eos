"""Evaluate the effect of removing label menus and changing document sources."""

from collections import Counter
import json
from pathlib import Path
import random
import re

from tokenizers import Tokenizer

from prepare import OUT
from qa_common import read_cases
from tasks import SEED, save_examples, render, usable
from text_tasks import combine, norm, part, sample, single


def variant(items, patterns, split, rng):
    # Assign paraphrases independently of the answer and preserve document order.
    count = Counter()
    result = []
    menus = {k: rng.sample(values, len(values)) for k, values in patterns.items()}
    for item in items:
        kind = "pair" if item["kind"] == "classification_pair" else item["kind"]
        # Some training and dev examples retain the original complete label menu.
        if split != "held" and rng.random() < 0.4:
            result.append(item)
            continue
        options = menus[kind]
        index = count[kind]
        count[kind] += 1
        if index and index % len(options) == 0:
            rng.shuffle(options)
        q = options[index % len(options)]
        if kind == "pair" and split == "held":
            q = q[int(item["context"].startswith("Review:"))]
        result.append({**item, "question": q})
    return result


def fresh_documents(tok, blocked, rng):
    groups = {}
    for task, src, limit in [("news", "news_test", 96), ("review", "imdb_test", 192)]:
        candidates = []
        for record in part(src, tok, limit):
            doc = norm(record[0])
            if doc not in blocked:
                blocked.add(doc)
                candidates.append(record)
        groups[task] = sample(candidates, 512, rng)
        print("new", src, len(groups[task]), "clipped", sum(x[2] for x in groups[task]))
    pairs = combine(groups["news"], groups["review"], 256, 2, rng)
    return [single(task, ex, 2, rng) for task, group in groups.items() for ex in group] + pairs


def distinct(patterns):
    seen = set()
    for split in ("train", "dev", "held"):
        for group in patterns[split].values():
            for options in group:
                for q in options if isinstance(options, list) else [options]:
                    key = tuple(re.findall(r"\w+", q.casefold()))
                    if not key or key in seen:
                        raise ValueError(f"ambiguous split for {q!r}")
                    seen.add(key)


def build():
    rng = random.Random(SEED + 2489)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    prompts = json.loads(Path("plain_questions.json").read_text())
    distinct(prompts)
    blocked = set()

    def emit(name, items, split, limit):
        new = variant(items, prompts[split], split, rng)
        for old, x in zip(items, new, strict=True):
            if x["kind"] != "classification_pair":
                blocked.add(norm(x["context"]))
            if not usable(x) or {**old, "question": x["question"]} != x:
                raise ValueError("only the instruction may change")
        seq = tok.encode_batch_fast([render(x) + x["answer"] for x in new])
        if max(len(e.ids) for e in seq) > limit:
            raise ValueError(f"{name} exceeds {limit} tokens")
        save_examples(name, new)
        print(name, len(new), len({x["question"] for x in new}))

    for task, limit in [("news", 144), ("review", 240)]:
        for split in ("train", "dev"):
            key = task + "_" + split
            emit("plain_" + key, read_cases(key), split, limit)
    emit("plain", read_cases("classify"), "held", 256)
    blocked.update(norm(x["context"]) for x in read_cases("imdb"))
    emit("plain_fresh", fresh_documents(tok, blocked, rng), "held", 384)


if __name__ == "__main__":
    build()
