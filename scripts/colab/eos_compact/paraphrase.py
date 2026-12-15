"""Extra specialist tests with new wording and topic-adjacent negatives."""

import json
import random
import re
from collections import Counter

from tasks import QA, SEED, TEMPLATES, SPECIALISTS, get_facts, mixed, row, save_examples

ALTS = {
    "capital": [
        "Where does the government of {} sit? Give its capital.",
        "Name the capital of {}.",
        "Which city serves as the capital of {}?",
        "If I travel to {}, what is its capital?",
    ],
    "country": [
        "{} is the capital of which country?",
        "Which nation calls {} its capital?",
        "The capital {} belongs to what nation?",
        "Name the country whose capital is {}.",
    ],
    "element": [
        "Which chemical element has the symbol {}?",
        "What element is represented by {}?",
        "The symbol {} stands for which element?",
        "Name the element denoted by {}.",
    ],
    "symbol": [
        "What is the chemical symbol for {}?",
        "How is {} written as an element symbol?",
        "Give the symbol used for the element {}.",
        "By what letters is {} represented on the periodic table?",
    ],
    "atomic": [
        "How many protons are in an atom of {}?",
        "What is the atomic number of {}?",
        "What proton count does {} have?",
        "Tell me the atomic number for {}.",
    ],
    "name_from_number": [
        "Which element has atomic number {}?",
        "What element corresponds to proton count {}?",
        "Name the element with atomic number {}.",
        "An atom with {} protons is which element?",
    ],
    "minimum": [
        "What is the smallest number in this list: {}?",
        "Find the minimum value among {}.",
        "Which of these numbers is the least: {}?",
        "What is the lowest figure in {}?",
    ],
    "maximum": [
        "What is the largest number in this list: {}?",
        "Find the maximum value among {}.",
        "Which of these numbers is the greatest: {}?",
        "What is the highest figure in {}?",
    ],
}

NEGATIVES = [
    "What is the currency of Japan?",
    "Which planet is known as the Red Planet?",
    "Who wrote the play Romeo and Juliet?",
    "What is the chemical formula for water?",
    "How many continents are there on Earth?",
    "What is the largest ocean on Earth?",
    "In what year did humans first land on the Moon?",
    "What gas do plants absorb for photosynthesis?",
    "Who painted the Mona Lisa?",
    "Which river runs through Cairo?",
    "How many sides does a hexagon have?",
    "What language is primarily spoken in Brazil?",
]

NEGATIVE_ANSWERS = [
    "Yen",
    "Mars",
    "William Shakespeare",
    "H2O",
    "7",
    "Pacific Ocean",
    "1969",
    "carbon dioxide",
    "Leonardo da Vinci",
    "Nile",
    "6",
    "Portuguese",
]


def key(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def build():
    rng = random.Random(SEED * 7)
    seen = set()
    numbers = set()
    for split in ["specialists", "dev", "test"]:
        for line in (QA / f"{split}.jsonl").open():
            ex = json.loads(line)
            seen.add(key(ex["question"]))
            if ex["tags"] == ["ordering"]:
                numbers.add(tuple(sorted(map(int, re.findall(r"\b\d+\b", ex["question"])))))
    facts = {k: [] for k in ALTS}
    for country in get_facts("geo"):
        if country.get("unMember") and len(country.get("capital", [])) == 1:
            name, cap = country["name"]["common"], country["capital"][0]
            facts["capital"].append((name, cap))
            facts["country"].append((cap, name))
    for el in get_facts("elements")["elements"]:
        if 1 <= el["number"] <= 118:
            name, symbol, z = el["name"], el["symbol"], str(el["number"])
            facts["symbol"].append((name.lower(), symbol))
            facts["element"].append((symbol, name))
            facts["atomic"].append((name.lower(), z))
            facts["name_from_number"].append((z, name))
    for name, op in (("minimum", min), ("maximum", max)):
        while len(facts[name]) < 64:
            nums = rng.sample(range(100), rng.randint(3, 6))
            ident = tuple(sorted(nums))
            if ident not in numbers:
                numbers.add(ident)
                facts[name].append((", ".join(map(str, nums)), str(op(nums))))
    groups = {s: [] for s in SPECIALISTS}
    for kind, values in facts.items():
        old, dev, test = TEMPLATES[kind]
        blocked = {key(s) for s in old + [dev, test]}
        patterns = [p for p in ALTS[kind] if key(p) not in blocked]
        if not patterns:
            raise ValueError("all prompts used for " + kind)
        task = (
            "geography"
            if kind in ("capital", "country")
            else ("ordering" if kind in ("minimum", "maximum") else "elements")
        )
        limit = 24 if task == "elements" else 48
        rng.shuffle(values)
        count = 0
        for argument, answer in values:
            question = patterns[count % len(patterns)].format(argument)
            if key(question) in seen:
                continue
            seen.add(key(question))
            groups[task].append(row(kind, question, answer, tags=[task]))
            count += 1
            if count == limit:
                break
        assert count == limit
    tests = [ex for group in groups.values() for ex in group]
    for i, task in enumerate(SPECIALISTS):
        partner = SPECIALISTS[(i + 1) % len(SPECIALISTS)]
        for a, b in zip(rng.sample(groups[task], 32), rng.sample(groups[partner], 32)):
            tests.append(mixed(a, b, rng, "test"))
    for q, answer in zip(NEGATIVES, NEGATIVE_ANSWERS, strict=True):
        tests.append(row("near_topic", q, answer))
    print(Counter(ex["kind"] for ex in tests))
    save_examples("paraphrase", tests)


if __name__ == "__main__":
    build()
