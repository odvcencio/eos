"""Teach copying across field types, then evaluate independent counterfactual triples."""

import json
from pathlib import Path
import random
import string

from reading import record, occurs, name

NAMES = "Ava Maya Jonah Priya Theo Ruth Omar Nina Leo Sara Heidi Brian Jin Giles Odette Celia".split()
SURNAMES = "Brooks Chen Reed Nair Alvarez Osei Haddad Petrova Martin Lindgren Gould Lee Singh Moores Wright".split()
NOUNS = "river dune willow crane moon thorn forest coral dawn cloud garden apple autumn stone rain harbor".split()
ADJECTIVES = (
    "bright old quiet new green hidden open silver little distant joyful unknown silent winter".split()
)
SITES = "square avenue station library tower point park island hall theater".split()
MONTHS = "January February March April May June July August September October November December".split()


def value(rng, kind):
    def word():
        return rng.choice(NOUNS)

    if kind == "code":
        prefix = "".join(rng.choices(string.ascii_uppercase, k=rng.randint(1, 3)))
        suffix = str(rng.randint(10, 9999))
        return rng.choice(
            [
                prefix + "-" + suffix,
                prefix + suffix,
                suffix,
                word().title() + "-" + suffix,
                suffix + "/" + prefix,
                prefix + " " + suffix,
            ]
        )
    if kind == "date":
        day = str(rng.randint(1, 28))
        month = rng.choice(MONTHS)
        return rng.choice(
            [
                month + " " + day,
                day + " " + month,
                str(rng.randint(1980, 2035)) + f"-{rng.randint(1, 12):02d}-{int(day):02d}",
            ]
        )
    if kind == "place":
        return rng.choice([name(rng), word().title()]) + " " + rng.choice(SITES).title()
    phrase = rng.choice(ADJECTIVES) + " " + word()
    return rng.choice([phrase, phrase.title(), word().title(), name(rng), phrase + " " + word()])


def examples(frames, rng):
    while True:
        frame, ask, alternate, kind = rng.choice(frames)
        n = rng.randint(2, 6)
        people = [rng.choice(NAMES) + " " + rng.choice(SURNAMES) for _ in range(n + 1)]
        if rng.random() < 0.4:
            people = [name(rng) for _ in people]
        if rng.random() < 0.18:
            kind = rng.choice(["code", "place", "phrase", "date"])
        answers = [value(rng, kind) for _ in range(n)]
        if len(set(people + answers)) != 2 * n + 1:
            continue
        i = rng.randrange(n)
        q = rng.choice([ask, alternate]).format(name=people[i])
        pos = rng.choice([" ", " ", "\n"])

        def render():
            return pos.join(
                frame.format(name=key, value=v) for key, v in zip(people[:n], answers, strict=True)
            )

        context = render()
        who = people[i]
        if occurs(context, who) != 1 or occurs(context, answers[i]) != 1 or occurs(q, answers[i]):
            continue
        yield record("field_" + kind, q, context, answers[i])
        if rng.random() < 0.6:
            j = (i + rng.randrange(1, n)) % n
            if occurs(context, answers[j]) != 1 or occurs(q, answers[j]):
                continue
            answers[i], answers[j] = answers[j], answers[i]
            yield record("field_" + kind, q, render(), answers[i])
        if rng.random() < 0.23:
            people[i] = people[-1]
            missing = render()
            if not occurs(missing, who):
                yield record("field_missing", q, missing, "unknown")


def test_cases(frames, rng):
    names = [
        "Aline Oak",
        "Piet Garcia",
        "Vina Sparks",
        "Jo Gray",
        "Simon Quinn",
        "Carol Coe",
        "Samira Finch",
        "Brendan Mill",
        "Amira Wolfe",
        "Zander Fox",
        "Eric Heath",
        "Quill Jordan",
    ]
    groups = []
    for case in frames:
        for index in range(5):
            for _ in range(4):
                people = rng.sample(names, 6)
                values = rng.sample(case["values"], 5)
                q = case["ask"].format(name=people[index])
                for mode in ("original", "swapped", "missing"):
                    if mode == "swapped":
                        j = (index + rng.randrange(1, 5)) % 5
                        values[index], values[j] = values[j], values[index]
                    if mode == "missing":
                        people[index] = people[-1]
                    passage = " ".join(
                        case["statement"].format(name=k, value=v)
                        for k, v in zip(people[:5], values, strict=True)
                    )
                    groups.append(
                        record(
                            "fields_" + mode, q, passage, "unknown" if mode == "missing" else values[index]
                        )
                    )
    return groups


def build():
    from tokenizers import Tokenizer
    from prepare import OUT
    from qa_common import read_cases, tokenize_supervised
    from tasks import SEED, save_examples, usable

    frames = json.loads(Path("reading_frames.json").read_text())
    rng = random.Random(SEED + 912)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    test = test_cases(frames["challenge"], random.Random(SEED + 913))
    prior = read_cases("reader_train")
    rehearsal = rng.sample(prior, 16384)
    blocked = set()
    questions = set()
    for split in [test, read_cases("ledger"), read_cases("reading"), read_cases("reader_dev")]:
        blocked.update(x["context"] for x in split)
        questions.update(x["question"] for x in split)
    if any(x["context"] in blocked or x["question"] in questions for x in prior):
        raise ValueError("training collision with an independent holdout")
    g = examples(frames["training"], rng)

    def draw(count):
        new = []
        while len(new) < count:
            batch = [next(g) for _ in range(2048)]
            for x, _, _ in tokenize_supervised(batch, tok, 176):
                if x["question"] in questions or x["context"] in blocked or not usable(x):
                    continue
                blocked.add(x["context"])
                new.append(x)
        questions.update(x["question"] for x in new)
        return new[:count]

    dev = draw(1536)
    train = draw(49152) + rehearsal
    if {x["question"] for x in rehearsal} & {s["question"] for s in dev}:
        raise ValueError("replay collision")
    for key, rows in (("recall_train", train), ("recall_dev", dev), ("fields", test)):
        save_examples(key, rows)
        print(key, len(rows))


if __name__ == "__main__":
    build()
