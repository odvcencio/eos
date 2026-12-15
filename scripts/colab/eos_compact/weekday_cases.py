"""Prepare a new weekday plug-in after the initial three needles are frozen."""

from collections import Counter
import random

from qa_common import read_cases
from tasks import SEED, mixed, row, save_examples

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
NUMBERS = ("zero", "one", "two", "three", "four", "five", "six")
TRAIN = [
    "Today is {start}. Which weekday is {span} {direction} that?",
    "Which weekday comes {span} {direction} {start}?",
    "What day of the week is it {span} {direction} {start}?",
    "On a calendar, what day is {span} {direction} {start}?",
    "Find the weekday {span} {direction} {start}.",
    "Count {span} {relative} from {start}. What weekday do you get?",
    "{start} is today. Which day is {span} {direction} today?",
    "It is {start}. Give the day of the week {span} {relative}.",
    "Start on {start}. Move {relative} by {span}. Name the weekday.",
    "Calendar question: {span} {direction} {start} is which weekday?",
    "{span} {direction} {start}: name the day of the week.",
    "Tell me the weekday {span} {direction} {start}.",
]
DEV = [
    "Assume today is {start}. What weekday falls {span} {direction} today?",
    "Name the day {span} {direction} {start}.",
]
TEST = [
    "It's {start} today. Which day of the week is {span} {direction} today?",
    "What day falls exactly {span} {direction} {start}?",
    "What weekday is {span} {direction} {start}?",
    "Please calculate which day comes {span} {direction} {start}.",
]


def partition(start, shift):
    # Withhold both signed versions of the same (start, result) relationship.
    delta = shift % 7
    if delta == 1 + (start * 5 + 2) % 6:
        return "test"
    if delta == 1 + (start * 5 + 4) % 6:
        return "dev"
    return "train"


def countdown(start, shift):
    """Supervise signed state transitions, never compute them in the runtime."""
    step = 1 if shift > 0 else -1
    parts = [f"{DAYS[(start + step * i) % 7]} {shift - step * i:+d}" for i in range(abs(shift) + 1)]
    return " ".join(parts) + " => "


def calendar_cases(split, patterns, kind):
    for i, start in enumerate(DAYS):
        for shift in range(-6, 7):
            if not shift or partition(i, shift) != split:
                continue
            n = abs(shift)
            for pattern in patterns:
                for magnitude in (str(n), NUMBERS[n]):
                    duration = magnitude + (" day" if n == 1 else " days")
                    question = pattern.format(
                        start=start,
                        span=duration,
                        direction="before" if shift < 0 else "after",
                        relative="back" if shift < 0 else "forward",
                    )
                    ex = row(kind, question, DAYS[(i + shift) % 7], tags=["calendar"])
                    yield {**ex, "prefix": countdown(i, shift)}


def combine(single, source, partner, n, rng, mode, kind="mix"):
    others = [r for r in source if r["tags"] == [partner]]
    seen = set()
    while len(seen) < n:
        chosen = rng.choice(single)
        pair = mixed(chosen, rng.choice(others), rng, mode)
        if pair["question"] in seen:
            continue
        seen.add(pair["question"])
        yield {**pair, "kind": kind, "prefix": chosen["prefix"]}


def build():
    rng = random.Random(SEED + 751)
    train = list(calendar_cases("train", TRAIN, "calendar"))
    original = read_cases("specialists")
    # Only geography cooperates with the new adapter during training.
    training = train + list(combine(train, original, "geography", 1800, rng, "train"))
    dev = list(calendar_cases("dev", DEV, "calendar"))
    familiar = list(calendar_cases("train", DEV, "calendar"))
    dev += rng.sample(familiar, 56)
    valid = dev + list(combine(familiar, read_cases("dev"), "geography", 64, rng, "dev"))
    seen = rng.sample(list(calendar_cases("train", TEST, "calendar_seen")), 112)
    novel = list(calendar_cases("test", TEST, "calendar_new"))
    extra = read_cases("paraphrase")
    evaluation = seen + novel
    for partner in ("geography", "elements", "ordering"):
        evaluation += list(combine(seen, extra, partner, 48, rng, "test", "calendar_" + partner))
    partitions = []
    for key, items in [("train", training), ("dev", valid), ("test", evaluation)]:
        prompts = {x["question"] for x in items}
        assert len(prompts) == len(items)
        assert all(not p.intersection(prompts) for p in partitions)
        partitions.append(prompts)
        print(key, Counter(x["kind"] for x in items))
        # The evaluation file contains only prompts, the expected answer and
        # the scoring metadata. Both trials see the same training questions.
        plain = [{k: v for k, v in ex.items() if k != "prefix"} for ex in items]
        save_examples("calendar_" + key, plain)
        if key != "test":
            save_examples(
                "counter_" + key,
                [{**ex, "answer": raw["prefix"] + ex["answer"]} for ex, raw in zip(plain, items)],
            )

    # Equal training budget, varying only the diversity of frozen partners.
    # Use a separate RNG so that adding this ablation cannot change the tests.
    rng = random.Random(SEED + 786)
    for key, base_examples, pool, source, mode, n in [
        ("train", train, train, original, "train", 600),
        ("dev", dev, familiar, read_cases("dev"), "dev", 24),
    ]:
        rows = list(base_examples)
        for partner in ("geography", "ordering", "elements"):
            rows.extend(combine(pool, source, partner, n, rng, mode, "mix_" + partner))
        questions = {r["question"] for r in rows}
        assert len(questions) == len(rows)
        assert not questions.intersection(partitions[-1])
        out = []
        for item in rows:
            item = item.copy()
            item["answer"] = item.pop("prefix") + item["answer"]
            out.append(item)
        save_examples("counter_all_" + key, out)


if __name__ == "__main__":
    build()
