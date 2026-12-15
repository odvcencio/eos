"""A fresh reading test and paraphrase probes kept out of training and calibration."""

from collections import Counter
import hashlib
import json
import random
import re

from tokenizers import Tokenizer

from prepare import OUT
from tasks import QA, SEED, render, row, save_examples, stream


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def reading(tok, rng, seen, count=160):
    # Different contexts from both the SQuAD v1 development and test samples.
    prior = {
        key(json.loads(line)["context"])
        for split in ["dev", "test"]
        for line in (QA / f"{split}.jsonl").open()
    }
    groups = {"squad": [], "absent": []}
    for ex in stream("squad_final"):
        if key(ex["context"]) in prior or key(ex["question"]) in seen:
            continue
        answers = ex["answers"]["text"]
        kind = "squad" if answers else "absent"
        item = row(
            kind, ex["question"], answers[0] if answers else "unknown", ex["context"], aliases=answers[1:]
        )
        if len(tok.encode(render(item)).ids) <= 460:
            groups[kind].append(item)
    for bucket in groups.values():
        yield from rng.sample(bucket, count)


def transfer(rng, count=96):
    # New attribute names and sentence forms. The answer is independently
    # randomized and can only be read from the passage.
    roles = ["painter", "tanner", "pilot", "driver", "baker", "singer", "carpenter"]
    colors = ["amber", "cobalt", "scarlet", "violet", "indigo", "bronze", "lime"]
    places = ["Kelmarsh", "Druvale", "Ostfen", "Mirholme", "Tarnwick", "Voslund", "Elderby"]
    names = ["Tala", "Orvo", "Nemi", "Kost", "Vela", "Sorin", "Tavin", "Ulma", "Wren", "Zev"]
    templates = [
        (roles, "{} has a job as a {}.", "What is the occupation of {}?"),
        (colors, "{} chose a {} card.", "Which color did {} select?"),
        (places, "The hometown of {} is {}.", "Which town is {} from?"),
    ]
    for i in range(count):
        choices, pattern, question = templates[i % len(templates)]
        who = rng.sample(names, 5)
        attributes = rng.sample(choices, 4)
        facts = [pattern.format(k, v) for k, v in zip(who, attributes)]
        rng.shuffle(facts)
        yield row("transfer", question.format(who[0]), attributes[0], " ".join(facts))
        yield row("transfer_missing", question.format(who[-1]), "unknown", " ".join(facts))


def multiword(rng, count=48):
    names = ["Zorvanna", "Kelithra", "Ormandix", "Sylvyl", "Trevomere", "Ulvaris"]
    objects = ["brass astrolabe", "velvet cloak", "jade compass", "silver lyre", "map", "oar"]
    places = ["Port Lissara", "Mount Fenwick", "Lake Orval", "Citadel Brume", "Westford"]
    for _ in range(count):
        who = rng.sample(names, 4)
        what = rng.sample(objects, 4)
        where = rng.sample(places, 4)
        verb = rng.choice(["restored", "carried", "found", "delivered"])
        facts = [f"{person} {verb} the {obj} at {place}." for person, obj, place in zip(who, what, where)]
        rng.shuffle(facts)
        yield row("names", f"Who {verb} the {what[0]}?", who[0], " ".join(facts))


def build():
    rng = random.Random(SEED * 11)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    seen = {
        key(json.loads(s)["question"]) for split in ["dev", "test"] for s in (QA / f"{split}.jsonl").open()
    }
    cases = list(reading(tok, rng, seen)) + list(transfer(rng)) + list(multiword(rng))
    assert len({(x["question"], x["context"]) for x in cases}) == len(cases)
    assert all(x["answer"] == "unknown" or x["answer"] in x["context"] for x in cases)
    save_examples("fresh", cases)
    file = QA / "fresh.jsonl"
    print(Counter(x["kind"] for x in cases), hashlib.sha256(file.read_bytes()).hexdigest())


if __name__ == "__main__":
    build()
