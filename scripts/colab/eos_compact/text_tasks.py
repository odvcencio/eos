"""Independent topic and sentiment needles on held-out documents and ordered pairs."""

from collections import Counter, defaultdict
import hashlib
import json
import random
import re
import unicodedata

from tokenizers import Tokenizer

from prepare import OUT
from tasks import QA, SEED, render, row, save_examples, stream, usable

LABELS = {"news": ("world", "sports", "business", "technology"), "review": ("negative", "positive")}
QUESTIONS = {
    "news": [
        "Classify this news item.",
        "Choose a news topic.",
        "What is the news category?",
        "Give the topic of this news article.",
        "Which topic describes the news best?",
    ],
    "review": [
        "Classify this review.",
        "Give the review sentiment.",
        "Is this review positive or negative?",
        "What is the sentiment of this review?",
        "How would you rate the sentiment of this review?",
    ],
}
# Keep the allowed labels visible to all models, including reference systems.
CHOICES = {
    "news": " News topic: world, sports, business or technology.",
    "review": " Review sentiment: negative or positive.",
}


def clean(text):
    return " ".join(re.sub(r"<br\s*/?>", " ", text, flags=re.I).split())


def norm(text):
    return unicodedata.normalize("NFKC", text).casefold()


def part(name, tokenizer, cap):
    task = "news" if name.startswith("news") else "review"
    for r in stream(name):
        inp = clean(r.get("text") or r.get("sentence") or "")
        if not inp or not 0 <= r["label"] < len(LABELS[task]):
            raise ValueError("expected a labeled document")
        tokens = tokenizer.encode(inp, add_special_tokens=False)
        text = inp
        if len(tokens.ids) > cap:
            end = tokens.offsets[cap - 1][1]
            text = inp[:end].strip()
        yield text, LABELS[task][r["label"]], text != inp


def sample(pool, count, rng):
    if count is None:
        return list(pool)
    grouped = defaultdict(list)
    for item in pool:
        grouped[item[1]].append(item)
    if count % len(grouped):
        raise ValueError("unbalanced request")
    result = [x for k, group in sorted(grouped.items()) for x in rng.sample(group, count // len(grouped))]
    rng.shuffle(result)
    return result


def split(name, tok, rng, blocked):
    task = "news" if name == "news" else "review"
    cap = 96 if task == "news" else 64
    test = list(part(name + "_test", tok, cap))
    blocked.update(norm(x) for x, _, _ in test)
    avail = []
    seen = set()
    for text, label, truncated in part(name + "_train", tok, cap):
        k = norm(text)
        if k in blocked or k in seen or (task == "review" and len(text.split()) < 4):
            continue
        seen.add(k)
        avail.append((text, label, truncated))
    dev = sample(avail, 384, rng)
    keep = {norm(x) for x, _, _ in dev}
    train = sample([r for r in avail if norm(r[0]) not in keep], 38400 if task == "news" else 24000, rng)
    observed = [{norm(x) for x, _, _ in subset} for subset in (train, dev, test)]
    if sum(map(len, observed)) != len(set.union(*observed)):
        raise ValueError("document in more than one split")
    return train, dev, sample(test, 1024 if task == "news" else None, rng)


def single(task, record, mode, rng):
    text, label, _ = record
    options = QUESTIONS[task]
    ask = rng.choice(options[:3]) if mode == 0 else options[mode + 2]
    return row(task, ask + CHOICES[task] + " Give one label.", label, text, tags=[task])


def combine(news, reviews, count, mode, rng):
    # Equal numbers for the 4 x 2 x 2 label and order combinations. Within
    # an evaluation split, an article or review appears in at most one pair.
    if count % 16:
        raise ValueError("need a multiple of 16")
    pools = defaultdict(list)
    for text, label, _ in news + reviews:
        pools[label].append(text)
    for pool in pools.values():
        rng.shuffle(pool)
    result = []
    for topic in LABELS["news"]:
        for rating in LABELS["review"]:
            for reverse in (False, True):
                for _ in range(count // 16):
                    values = [
                        ("news", topic, "Article: " + pools[topic].pop()),
                        ("review", rating, "Review: " + pools[rating].pop()),
                    ]
                    if reverse:
                        values.reverse()
                    first, second = values
                    question = (
                        (
                            "Classify both texts in order.",
                            "Give the classifications in order.",
                            "Label the two texts in the order shown.",
                        )[mode]
                        + CHOICES[first[0]]
                        + CHOICES[second[0]]
                        + " Separate the labels with |."
                    )
                    result.append(
                        row(
                            "classification_pair",
                            question,
                            first[1] + " | " + second[1],
                            first[2] + "\n" + second[2],
                            tags=["news", "review"],
                        )
                    )
    rng.shuffle(result)
    return result


def build():
    rng = random.Random(SEED + 818)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    imdb = sample(list(part("imdb_test", tok, 192)), 512, rng)
    reserved = {norm(x) for x, _, _ in imdb}
    data = {t: split(key, tok, rng, reserved) for t, key in [("news", "news"), ("review", "sentiment")]}
    summary = {"test_truncated": {}, "splits": {}}
    for name, rows in [("news", data["news"][2]), ("review", data["review"][2]), ("imdb", imdb)]:
        summary["test_truncated"][name] = sum(x[2] for x in rows)

    def save(name, items, limit):
        if not all(usable(ex) for ex in items):
            raise ValueError("reserved control token")
        encoded = tok.encode_batch_fast([render(x) + x["answer"] for x in items])
        if max(len(e.ids) for e in encoded) > limit:
            raise ValueError(f"{name} exceeds {limit} tokens")
        save_examples(name, items)
        stats = {
            "n": len(items),
            "labels": Counter(ex["answer"] for ex in items),
            "sha256": hashlib.sha256((QA / (name + ".jsonl")).read_bytes()).hexdigest(),
        }
        summary["splits"][name] = stats
        print(name, stats["n"])

    for i, mode in enumerate(["train", "dev", "test"]):
        news, reviews = (data[k][i] for k in ("news", "review"))
        a = [single("news", x, i, rng) for x in news]
        b = [single("review", x, i, rng) for x in reviews]
        pairs = combine(news, reviews, (12288, 192, 256)[i], i, rng)
        if i < 2:
            save("news_" + mode, a, 144)
            save("review_" + mode, b + pairs, 240)
        else:
            save("classify", a + b + pairs, 240)
            save("imdb", [single("review", x, 2, rng) for x in imdb], 256)
            # A fixed deployment sample, balanced within each benchmark.
            cases = []
            for group in [a, b]:
                for label in sorted({ex["answer"] for ex in group}):
                    cases += rng.sample(
                        [x for x in group if x["answer"] == label], 128 // len({x["answer"] for x in group})
                    )
            cases += rng.sample(pairs, 96)
            save("classify_cpu", cases, 240)
    (QA / "classification.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    build()
