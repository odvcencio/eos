"""Update one fact needle and test direction, retention and mixing separately."""

from collections import Counter
import json
import random
import re
import unicodedata

from check_gates import rows
from tasks import QA, SEED, get_facts, row, save_examples


TRAIN_PATTERNS = {
    # name -> symbol
    "symbol": [
        "What is the chemical symbol for {}?",
        "Give the symbol of the element {}.",
        "Which symbol stands for {}?",
        "In chemistry, {} is written as which symbol?",
        "Data card -- element name: {}. Symbol:",
        "{}: chemical symbol = ?",
        "The element {} has the symbol ... what?",
        "How is {} represented by its chemical symbol?",
        "Lookup: name = {}, symbol = ?",
    ],
    # symbol -> name
    "element": [
        "Which element has the symbol {}?",
        "What element does {} stand for?",
        "The symbol {} denotes which element?",
        "Data card -- symbol: {}. Element name:",
        "{} is the symbol for which element?",
        "Which chemical element is abbreviated as {}?",
        "Symbol {} refers to what element?",
        "Lookup: symbol = {}, element name = ?",
        "If you saw {} in a chemistry table, which element is it?",
    ],
    # name -> atomic (proton) number
    "atomic": [
        "What is the atomic number of {}?",
        "How many protons does {} have?",
        "Give the proton count for {}.",
        "{} has atomic number ... what?",
        "Data card -- element name: {}. Atomic number:",
        "The element {} has how many protons in its nucleus?",
        "Which atomic number corresponds to {}?",
        "Lookup: name = {}, atomic number = ?",
        "State the proton number of {}.",
    ],
    # atomic number -> name
    "name_from_number": [
        "Which element has atomic number {}?",
        "What element has {} protons?",
        "The element with atomic number {} is called what?",
        "Data card -- atomic number: {}. Element name:",
        "{} protons in the nucleus -- which element is that?",
        "Which element has proton count {}?",
        "Atomic number {} belongs to which element?",
        "Lookup: atomic number = {}, element name = ?",
        "Name the element whose atomic number is {}.",
    ],
}

# ---------------------------------------------------------------------------
# DEV patterns: disjoint phrasings, held out from training augmentation.
# ---------------------------------------------------------------------------
DEV_PATTERNS = {
    "symbol": [
        "Symbol for {}?",
        "Record entry: {} -- short chemical label:",
        "For {}, provide its one- or two-letter symbol.",
    ],
    "element": [
        "Symbol {} -- full element name:",
        "Decode the chemical abbreviation {} into an element name.",
        "Record entry: {} stands for which element?",
    ],
    "atomic": [
        "Proton count of {}?",
        "Record entry: {} -- protons:",
        "For {}, provide its atomic (proton) number.",
    ],
    "name_from_number": [
        "Atomic number {} -- element name:",
        "Decode atomic number {} into an element name.",
        "Record entry: proton count {} corresponds to which element?",
    ],
}

# Challenge questions came from a separate writer who was not given the
# training patterns. Exclude repeats against the original bank and the update.
CHALLENGE = {
    "element": [
        "What element is represented by the chemical symbol {}?",
        "Which chemical element does {} stand for?",
        "Name the element whose symbol is {}.",
    ],
    "symbol": [
        "What is the chemical symbol for the element {}?",
        "Which symbol denotes the element called {}?",
        "Give the chemical symbol for {}.",
    ],
    "name_from_number": [
        "Which element has atomic number {}?",
        "What element contains {} protons in its nucleus?",
        "Name the element with proton number {}.",
    ],
    "atomic": [
        "How many protons are in the nucleus of {}?",
        "What is the atomic number of the element {}?",
        "State the proton count for the element {}.",
    ],
}


# Cover both slot orders in all four relations. Keep names and numbers
# syntactically distinct when they request the same kind of answer.
TRAIN_PATTERNS["element"] += [
    "I have the abbreviation {}. What is its full element name?",
    "Element symbol {}. Please spell out the name.",
    "Periodic table code {}. Which element?",
    "If the symbol for an element is {}, what is the full name?",
    "The chemical abbreviation is {}. Identify this element by name.",
]
TRAIN_PATTERNS["symbol"] += [
    "The full element name is {}. Please give the chemical abbreviation.",
    "Element name {}. Which symbol?",
]
TRAIN_PATTERNS["atomic"] += [
    "In an atom of {}, how many protons would you find?",
    "Element name {}. Return the proton count.",
    "Think of the element {} and report its atomic number.",
]
TRAIN_PATTERNS["name_from_number"] += [
    "Number of protons {}. Which element?",
    "The proton count is {}. Please spell out the element name.",
]


def key(item):
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFKC", item["question"]).casefold()))


def directions():
    for x in get_facts("elements")["elements"]:
        if 1 <= x["number"] <= 118:
            name, symbol, number = x["name"], x["symbol"], str(x["number"])
            yield "atomic", name.lower(), number
            yield "element", symbol, name
            yield "symbol", name.lower(), symbol
            yield "name_from_number", number, name


def unique_rows(patterns, blocked):
    for kind, value, answer in directions():
        for fmt in patterns[kind]:
            ex = row("relation_" + kind, fmt.format(value), answer, tags=["elements"])
            k = key(ex)
            if k not in blocked:
                blocked.add(k)
                yield ex


def build():
    rng = random.Random(SEED + 762)
    old = rows(QA / "specialists.jsonl")
    prior = [
        x for split in ("dev", "test", "paraphrase", "calendar_test") for x in rows(QA / (split + ".jsonl"))
    ]
    blocked = {key(x) for x in old + prior}
    train = list(unique_rows(TRAIN_PATTERNS, blocked))
    valid = list(unique_rows(DEV_PATTERNS, blocked))
    challenge = list(unique_rows(CHALLENGE, blocked))
    if len({x["kind"] for x in challenge}) != 4:
        raise ValueError("not enough new relations")

    # Replay paired examples with each trained partner and single questions.
    def replay(items):
        return [x for x in items if "elements" in x["tags"]]

    train += rng.sample(replay(old), 6000)
    valid += replay(rows(QA / "dev.jsonl"))
    hold = {key(x) for x in valid + challenge}
    train = [x for x in train if key(x) not in hold]
    splits = [train, valid, challenge]
    for i, data in enumerate(splits):
        if not data or any(set(map(key, data)) & set(map(key, other)) for other in splits[:i]):
            raise ValueError("invalid question split")
        rng.shuffle(data)
        name = ["update_train", "update_dev", "relations"][i]
        save_examples(name, data)
        print(name, len(data), json.dumps(Counter(x["kind"] for x in data)))


if __name__ == "__main__":
    build()
