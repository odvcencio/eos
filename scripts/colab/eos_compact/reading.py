"""A held-out binding test for a pluggable reading adapter on the causal LM.

The novel protocol uses disjoint question and passage patterns. Each triple
only changes the evidence. The question, names and fact order stay fixed.
"""

from collections import Counter
import json
import random
import re

FIRST = [
    "Ari",
    "Milo",
    "Nia",
    "Tau",
    "Ila",
    "Ren",
    "Sora",
    "Pell",
    "Mara",
    "Juno",
    "Kito",
    "Lena",
    "Odo",
    "Vera",
    "Hale",
    "Niko",
    "Tara",
    "Elio",
    "Mina",
    "Ravi",
]
LAST = [
    "Fen",
    "Mar",
    "Sol",
    "Kai",
    "Tor",
    "Vey",
    "Lan",
    "Rook",
    "Sen",
    "Ald",
    "Mir",
    "Kest",
    "Var",
    "Noll",
    "Perr",
    "Sain",
    "Tov",
    "Lisk",
    "Bren",
    "Ash",
]
SYL = [
    "ka",
    "lo",
    "mi",
    "ra",
    "tu",
    "zen",
    "vi",
    "or",
    "bel",
    "tan",
    "sor",
    "pha",
    "nel",
    "qui",
    "dra",
    "men",
]

# Training-only factual frames. Answers are randomly permuted every time.
FRAMES = [
    (
        "{0}'s lunch note says {1}.",
        "What does {} prefer for lunch?",
        "Whose lunch is {}?",
        "plum tart|miso soup|rice bowl|lentil stew|pear salad|herb noodles|fig pastry|seaweed roll",
    ),
    (
        "{0} usually gets off at {1}.",
        "Where does {} get off?",
        "Who stops at {}?",
        "Elm Depot|Harbor Gate|Old Mill|Library Steps|North Bridge|Cedar Yard|Market Square|Beacon Hill",
    ),
    (
        "A library record lists {1} under {0}.",
        "Which book is recorded for {}?",
        "Who borrowed {}?",
        "Quiet Harbor|Winter Ledger|Glass Orchard|Paper Garden|Salt Meridian|Field Notes|Northbound|Autumn Fairs",
    ),
    (
        "{0} drives a car made by {1}.",
        "What car does {} drive?",
        "Who drives a car made by {}?",
        "Ford|Toyota|Honda|Hyundai|Kia|Peugeot|Mazda|Volvo",
    ),
    (
        "{0} plays guitar in a band called {1}.",
        "What band does {} play guitar in?",
        "Who plays guitar in {}?",
        "River Stones|Midnight Parade|Paper Moon|Dark Kites|Sunset Drive|Velvet Owls|Harbor Lights|Copper Foxes",
    ),
    (
        "{0} watered the plants in {1}.",
        "Where did {} water the plants?",
        "Who watered the plants in {}?",
        "the front garden|the back garden|the side yard|the greenhouse|the kitchen|the community garden|the patio|the sunroom",
    ),
    (
        "At the market, {0} bought {1}.",
        "What did {} buy at the market?",
        "Who bought {} at the market?",
        "fresh basil|tomatoes|crisp apples|homemade honey|garden carrots|ripe peaches|sweet strawberries|fresh tulips",
    ),
    ("The guide for {0} was {1}.", "Who guided {}?", "Who was guided by {}?", None),
    ("{0} was given a bicycle by {1}.", "Who gave {} a bicycle?", "Who got a bike from {}?", None),
    (
        "{0} watched a film directed by {1}.",
        "Who directed the film that {} watched?",
        "Who saw a film by {}?",
        None,
    ),
    (
        "The package sent by {0} went to {1}.",
        "Who received a package from {}?",
        "Who sent a package to {}?",
        None,
    ),
    ("{1} sent {0} an invitation.", "Who invited {}?", "Who received an invitation from {}?", None),
    (
        "{0}'s membership number is {1}.",
        "What is the number for {}?",
        "Whose membership number is {}?",
        "number",
    ),
    ("{0} reserved seat {1}.", "Which seat did {} reserve?", "Who has seat {}?", "number"),
    ("{0} signed up on {1}.", "When did {} sign up?", "Who joined on {}?", "day"),
]

HELD = [
    (
        "The ledger entry beside {0} reads {1}.",
        "Which string appears by {0} in the ledger?",
        "QZ-417|BX-902|MR-663|TD-118|KP-745|HJ-531|NB-601|LY-870",
    ),
    (
        "The admission stub for {0} carries the seal {1}.",
        "For {0}, what is the token on the admission stub?",
        "Rowan-9|Harbor-4|Velvet-7|Quartz-2|Ember-6|Pecan-5|Birch-1|Lemon-3",
    ),
    (
        "According to the diary, {0} will arrive on {1}.",
        "On what date is {0} due to arrive?",
        "3 September|18 October|27 November|9 December|14 January|30 July|5 April|19 May",
    ),
    (
        "The itinerary places {0} at {1} for the night.",
        "Where does {0} spend the night?",
        "Kestrel Hollow|Port Sable|Mount Alder|New Lantern|Aster Vale|Birch Bay|Oak Springs|Lake Laurel",
    ),
]
PEOPLE = [
    "Mira Solace",
    "Tomas Venn",
    "Priya Okafor",
    "Jonas Beck",
    "Lena Marlowe",
    "Hector Ames",
    "Bianca Forrester",
    "Valentin Blum",
    "Clara Glass",
    "Isabel Santos",
]


def name(rng):
    first = rng.choice(FIRST)
    if rng.random() < 0.65:
        first = "".join(rng.choice(SYL) for _ in range(rng.randint(2, 4))).capitalize()
    return first if rng.random() < 0.57 else first + " " + rng.choice(LAST)


def record(kind, question, context, answer):
    return {
        "kind": kind,
        "question": question,
        "answer": answer,
        "context": context,
        "aliases": [],
        "tags": ["reader"],
    }


def occurs(text, phrase):
    return len(re.findall(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text, re.I))


def train_groups(rng):
    months = "February March June August".split()
    while True:
        frame, ask, reverse, options = rng.choice(FRAMES)
        count = rng.randint(2, 6)
        people = [name(rng) for _ in range(count + 1)]
        if options is None:
            values = [name(rng) for _ in people]
        elif options == "number":
            values = [str(i) for i in rng.sample(range(100, 100000), count + 1)]
        elif options == "day":
            values = [f"{rng.randint(1, 28)} {rng.choice(months)}" for _ in people]
        else:
            values = rng.sample(options.split("|"), count + 1)
        if len(set(people + values)) != 2 * (count + 1):
            continue
        if rng.random() < 0.18:
            # Decouple the syntactic relation from a fixed inventory of objects.
            frame = rng.choice(
                [
                    "{0}: {1}.",
                    "For {0}, the entry is {1}.",
                    "{1} is matched with {0}.",
                    "{0} was assigned {1}.",
                    "The record for {0} lists {1}.",
                ]
            )
            ask = reverse = rng.choice(
                [
                    "What goes with {}?",
                    "Which entry corresponds to {}?",
                    "Find the match for {}.",
                    "What is listed for {}?",
                ]
            )
        inverse = rng.random() < 0.27
        keys, answers = (values, people) if inverse else (people, values)
        i = rng.randrange(count)
        q = (reverse if inverse else ask).format(keys[i])
        sep = rng.choice([" ", " ", "\n"])

        def build():
            return sep.join(frame.format(people[k], values[k]) for k in range(count))

        original = build()
        ans = answers[i]
        if occurs(original, ans) != 1 or occurs(original, keys[i]) != 1 or occurs(q, ans):
            continue
        group = [record("binding", q, original, ans)]
        if rng.random() < 0.45:
            j = (i + rng.randrange(1, count)) % count
            answers[i], answers[j] = answers[j], answers[i]
            if occurs(original, answers[i]) != 1 or occurs(q, answers[i]):
                continue
            group.append(record("binding", q, build(), answers[i]))
        if rng.random() < 0.32:
            old = keys[i]
            keys[i] = keys[-1]
            missing = build()
            if occurs(missing, old) or occurs(missing, keys[-1]) != 1:
                continue
            group.append(record("binding_missing", q, missing, "unknown"))
        yield group


def challenge(rng, rounds=8):
    rows = []
    for frame, ask, options in HELD:
        for i in range(5):
            for _ in range(rounds):
                names = rng.sample(PEOPLE, 6)
                vals = rng.sample(options.split("|"), 5)
                q = ask.format(names[i])
                for kind in ("original", "swapped", "missing"):
                    if kind == "swapped":
                        j = (i + rng.randrange(1, 5)) % 5
                        vals[i], vals[j] = vals[j], vals[i]
                    if kind == "missing":
                        names[i] = names[5]
                    context = " ".join(frame.format(n, v) for n, v in zip(names[:5], vals, strict=True))
                    rows.append(
                        record("ledger_" + kind, q, context, "unknown" if kind == "missing" else vals[i])
                    )
    return rows


def build():
    from tokenizers import Tokenizer
    from prepare import OUT
    from qa_common import read_cases, tokenize_supervised
    from tasks import QA, SEED, save_examples, usable

    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    length = 160
    rng = random.Random(SEED + 716)
    samples = challenge(random.Random(SEED + 717))
    held = []
    for part in ("fresh", "contrast"):
        for x in read_cases(part):
            if x["context"] and not x["tags"]:
                held.append({**x, "tags": ["reader"]})
    blocks = {x["context"] for x in samples + held}
    questions = {x["question"] for x in samples + held}

    def keep(examples):
        return [x for x, _, _ in tokenize_supervised(examples, tok, length) if usable(x)]

    def generate(count):
        result = []
        g = train_groups(rng)
        used = set()
        while len(result) < count:
            pool = []
            while len(pool) < 2048:
                batch = next(g)
                if any(x["question"] in questions or x["context"] in blocks for x in batch):
                    continue
                pool.extend(batch)
            for x in keep(pool):
                if x["context"] not in blocks and x["context"] not in used:
                    result.append(x)
                    used.add(x["context"])
        split = result[:count]
        blocks.update(x["context"] for x in split)
        questions.update(x["question"] for x in split)
        return split

    dev = generate(1536)
    train = generate(49152)
    # Replay short annotated passages from training only. No benchmark answers.
    passages = []
    with (QA / "general.jsonl").open() as stream:
        for line in stream:
            x = json.loads(line)
            if (
                x["kind"] in ("reading_window", "squad", "absent", "science_evidence")
                and x["context"] not in blocks
                and x["question"] not in questions
            ):
                passages.append({**x, "tags": ["reader"]})
    pool = keep(passages)
    known = [x for x in pool if x["answer"] != "unknown"]
    missing = [x for x in pool if x["answer"] == "unknown"]
    train.extend(rng.sample(known, 12288))
    train.extend(rng.sample(missing, min(3072, len(missing))))
    for split, rows in (
        ("reader_train", train),
        ("reader_dev", dev),
        ("ledger", samples),
        ("reading", held),
    ):
        if any(not usable(x) for x in rows):
            raise ValueError("invalid record")
        save_examples(split, rows)
        print(split, len(rows), dict(Counter(x["kind"] for x in rows)))


if __name__ == "__main__":
    build()
