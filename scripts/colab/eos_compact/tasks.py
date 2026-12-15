"""English task and reading examples. All answers are used only for training or scoring."""

from collections import defaultdict
from pathlib import Path
import hashlib
import itertools
import json
import random

import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

from prepare import ASSISTANT, EOT, OUT, USER, prompt

FACTS = {
    "geo": (
        "https://raw.githubusercontent.com/mledoze/countries/5d15c0ff8c87ef2f1f8e944093522d4b2de2dd5b/countries.json",
        "c48c0d479fc71799c8f5b1b1a6eee4a4a6a86f626c29b9db62b542bf1b8d8741",
    ),
    "elements": (
        "https://raw.githubusercontent.com/Bowserinator/Periodic-Table-JSON/a4859536499c2cb7ddf2666d8273e4ec98084d0a/PeriodicTableJSON.json",
        "e34d5ea4c20c3fd5c51cef52360d1527e4fbdcaebc141f3b74f4dabd3d910638",
    ),
}
QA = Path("examples")
SPECIALISTS = ("geography", "elements", "ordering")
SEED = 10583

# Different language for development and final evaluation. The facts themselves
# are taught. The ordering examples also hold out the actual numeric lists.
TEMPLATES = {
    "capital": (
        [
            "What is the capital of {}?",
            "Name the capital city of {}.",
            "Capital of {}?",
            "Which city serves as the capital of {}?",
            "What is {}'s capital?",
            "What is the capital city of {}?",
            "Tell me the capital of {}.",
            "In {}, which city is the capital?",
            "What's the capital of {}?",
            "For {}, give its national capital.",
            "What city is the capital of {}?",
            "Which city is the capital of {}?",
            "What city is {}'s capital?",
            "Name the capital of {}.",
            "I'd like to know the capital of {}.",
        ],
        "For the country {}, what is its capital?",
        "Can you tell me which city is the capital of {}?",
    ),
    "country": (
        [
            "{} is the capital of which country?",
            "What country has the capital {}?",
            "Which country's capital is {}?",
            "Whose capital is {}?",
            "What country has {} as its capital?",
            "Name the country whose capital is {}.",
            "Which country has {} as its capital city?",
            "Which country has the capital {}?",
            "{} is the capital city of what country?",
            "What country is {} the capital of?",
        ],
        "To which country does the capital {} belong?",
        "If the capital is {}, which country is it?",
    ),
    "symbol": (
        [
            "What is the chemical symbol for {}?",
            "Chemical symbol of {}?",
            "What's the symbol for {}?",
            "Give the element symbol of {}.",
            "What is the symbol for {}?",
            "What is the chemical symbol of {}?",
            "Write the symbol of the element {}.",
            "What symbol represents {}?",
            "What is the element symbol for {}?",
            "What symbol stands for {} on the periodic table?",
            "Name the chemical symbol for {}.",
            "How is {} abbreviated on the periodic table?",
        ],
        "Which chemical symbol represents {}?",
        "On the periodic table, what symbol is used for {}?",
    ),
    "element": (
        [
            "Which element has the symbol {}?",
            "What element has chemical symbol {}?",
            "What element does {} represent?",
            "Name the element with the symbol {}.",
            "{} is the chemical symbol for which element?",
            "What does the symbol {} stand for?",
            "What is the name of the element {}?",
            "Which element uses the symbol {}?",
            "What does {} mean on the periodic table?",
            "What element is {}?",
        ],
        "Which element is represented by the symbol {}?",
        "Given the chemical symbol {}, name the element.",
    ),
    "atomic": (
        [
            "What is the atomic number of {}?",
            "What's the atomic number for {}?",
            "How many protons does {} have?",
            "Give the atomic number for {}.",
            "What atomic number does {} have?",
            "What is {}'s atomic number?",
            "Atomic number of {}?",
            "What is the proton count of {}?",
            "How many protons are in an atom of {}?",
            "Tell me the atomic number of {}.",
        ],
        "What is the atomic number for the element {}?",
        "For {}, what number of protons is in its nucleus?",
    ),
    "name_from_number": (
        [
            "Which element has atomic number {}?",
            "What element has {} protons?",
            "What is the element with atomic number {}?",
            "What element is number {}?",
            "Name element {}.",
            "Which element has the atomic number {}?",
            "Which element on the periodic table has {} protons?",
            "What is element {} on the periodic table?",
        ],
        "Which element is number {} in the periodic table?",
        "A nucleus contains {} protons. Name the element.",
    ),
    "maximum": (
        [
            "Which number is the largest: {}?",
            "What is the maximum of {}?",
            "Largest of {}?",
            "Find the biggest number in {}.",
            "Which is greatest: {}?",
            "Return the maximum: {}.",
            "Which value is highest among {}?",
            "Which of {} is the largest?",
        ],
        "Give the maximum among these values: {}.",
        "Out of these numbers, which is greatest: {}?",
    ),
    "minimum": (
        [
            "Which number is the smallest: {}?",
            "What is the minimum of {}?",
            "Smallest of {}?",
            "Find the smallest number in {}.",
            "Which is least: {}?",
            "Return the minimum: {}.",
            "Which value is lowest among {}?",
            "Which of {} is the smallest?",
        ],
        "Give the minimum among these values: {}.",
        "Out of these numbers, which is least: {}?",
    ),
}


def get_facts(name):
    path = Path("public") / (name + ".json")
    url, digest = FACTS[name]
    if not path.exists():
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(name)
        path.write_bytes(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(name)
    return json.loads(path.read_text())


def row(kind, question, answer, context="", *, tags=(), aliases=()):
    return {
        "kind": kind,
        "question": question.strip(),
        "context": context.strip(),
        "answer": str(answer).strip(),
        "aliases": list(aliases),
        "tags": sorted(tags),
    }


def render(item):
    q = item["question"]
    if item["context"]:
        q = item["context"] + "\n" + q
    return prompt(q)


def usable(item):
    return (
        item["answer"]
        and item["question"]
        and not any(t in item[k] for t in (USER, ASSISTANT, EOT) for k in ("question", "context", "answer"))
    )


def templates(kind, mode):
    choices, dev, test = TEMPLATES[kind]
    return choices if mode == "train" else [dev if mode == "dev" else test]


def make_specialists(mode, rng, seen_numbers):
    groups = defaultdict(list)

    def add(needle, kind, key, value):
        for pattern in templates(kind, mode):
            q = pattern.format(key)
            groups[needle].append(row(kind, q, value, tags=[needle]))
            if mode == "train" and rng.random() < 0.23:
                groups[needle].append(row(kind, q.lower().rstrip("?."), value, tags=[needle]))

    for country in get_facts("geo"):
        if country.get("unMember") and len(country.get("capital", [])) == 1:
            name, cap = country["name"]["common"], country["capital"][0]
            add("geography", "capital", name, cap)
            add("geography", "country", cap, name)
    for element in get_facts("elements")["elements"]:
        z = int(element["number"])
        if 1 <= z <= 118:
            name, symbol = element["name"], element["symbol"]
            add("elements", "symbol", name.lower(), symbol)
            add("elements", "element", symbol, name)
            add("elements", "atomic", name.lower(), str(z))
            add("elements", "name_from_number", str(z), name)
    n = 18000 if mode == "train" else 640
    target = groups["ordering"]
    while len(target) < n:
        numbers = rng.sample(range(100), rng.randint(3, 6))
        key = tuple(sorted(numbers))
        if key in seen_numbers:
            continue
        seen_numbers.add(key)
        kind, op = rng.choice([("maximum", max), ("minimum", min)])
        values = ", ".join(map(str, numbers))
        q = rng.choice(templates(kind, mode)).format(values)
        target.append(row(kind, q, op(numbers), tags=["ordering"]))
    for entries in groups.values():
        if mode == "train":
            for ex in list(entries):
                if rng.random() < 0.5:
                    q = ex["question"]
                    prefix = rng.choice(
                        [
                            "Hello, ",
                            "Please help. ",
                            "For my homework, ",
                            "Let's check this. ",
                            "Give just the answer. ",
                        ]
                    )
                    entries.append({**ex, "question": prefix + q[0].lower() + q[1:]})
        rng.shuffle(entries)
    return groups


def mixed(a, b, rng, mode):
    if rng.random() < 0.5:
        a, b = b, a
    sep = rng.choice([" ", " And ", "\n", " Also, "]) if mode == "train" else " "
    return row(
        "mix",
        a["question"] + sep + b["question"],
        a["answer"] + " | " + b["answer"],
        tags=a["tags"] + b["tags"],
    )


def stream(name):
    pf = pq.ParquetFile(f"public/{name}.parquet")
    for batch in pf.iter_batches(batch_size=1024):
        yield from batch.to_pylist()


def reading(split, rng):
    for item in stream("squad" if split == "train" else "devsquad"):
        correct = item["answers"]["text"]
        if correct:
            yield row("squad", item["question"], correct[0], item["context"], aliases=correct[1:])
    for item in stream("boolq" if split == "train" else "devboolq"):
        question = item["question"].capitalize().rstrip("?") + "? Answer yes or no."
        yield row("boolq", question, "yes" if item["answer"] else "no", item["passage"])
    for key in ["arc", "arc_hard"] if split == "train" else ["devarc"]:
        for item in stream(key):
            opts = item["choices"]
            ans = item["answerKey"]
            if ans not in opts["label"]:
                continue
            choices = list(zip(opts["label"], opts["text"]))
            n = 3 if split == "train" else 1
            for _ in range(n):
                if split == "train":
                    rng.shuffle(choices)
                question = item["question"] + "\n"
                for idx, (label, value) in enumerate(choices):
                    letter = chr(65 + idx)
                    question += f"{letter}) {value}\n"
                    if label == ans:
                        correct = letter
                yield row("arc", question + "Answer with the letter.", correct)


def novel(rng, count):
    # New names and random attributes prevent using world knowledge. Each item
    # has one or more distractors, including distractors with the same relation.
    forms = [
        ("{} lives in {}.", "Where does {} live?"),
        ("{} works in {}.", "Where does {} work?"),
        ("{} is registered in {}.", "Where is {} registered?"),
        ("{} visited {}.", "Which place did {} visit?"),
        ("{} has the code {}.", "What is the code for {}?"),
        ("{} stored the parcel at {}.", "Where did {} store the parcel?"),
    ]

    def name():
        return "".join(
            rng.choice("bcdfghjklmnprstvwz") + rng.choice("aeiou") for _ in range(rng.randint(2, 4))
        ).capitalize()

    for _ in range(count):
        n = rng.randint(2, 5)
        names = []
        while len(names) < n + 1:
            token = name()
            if token not in names:
                names.append(token)
        values = [name() if rng.random() < 0.7 else str(rng.randrange(1000, 99999)) for _ in range(n)]
        pattern, question = rng.choice(forms)
        sentences = [pattern.format(k, v) for k, v in zip(names, values)]
        rng.shuffle(sentences)
        missing = rng.random() < 0.2
        yield row(
            "absent" if missing else "novel",
            question.format(names[-1 if missing else 0]),
            "unknown" if missing else values[0],
            " ".join(sentences),
        )


def instruction_data(rng):
    yield from reading("train", rng)
    yield from novel(rng, 40000)
    for item in stream("squad2"):
        if not item["answers"]["text"] and rng.random() < 0.27:
            yield row("absent", item["question"], "unknown", item["context"])
    for key, cap in [("chat", 3000), ("talk", 26000)]:
        used = 0
        for r in stream(key):
            turns = [x for x in r["messages"] if x["role"] in ("user", "assistant")]
            if len(turns) < 2 or [v["role"] for v in turns[:2]] != ["user", "assistant"]:
                continue
            q, a = turns[0]["content"], turns[1]["content"]
            if len(q) < 380 and 1 <= len(a) <= 720:
                yield row("chat", q, a)
                used += 1
            if used == cap:
                break
    used = 0
    for r in stream("goo"):
        q, a = r["question"], r["answer"]
        if q and a and len(q) < 155 and 4 < len(a) <= 250 and "http" not in a:
            yield row("qa", q, a)
            used += 1
        if used >= 115000:
            break


def save_examples(name, rows):
    with (QA / f"{name}.jsonl").open("w") as f:
        for ex in rows:
            if usable(ex):
                print(json.dumps(ex, ensure_ascii=False), file=f)


def build():
    from collections import Counter

    QA.mkdir(exist_ok=True)
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    seen_numbers = set()
    all_train_questions = set()
    mixed_seen = set()
    from check_gates import rows as read_rows

    informal = read_rows(Path("informal.jsonl"))
    excluded_text = {x["question"].lower() for x in informal}
    for i, mode in enumerate(["train", "dev", "test"]):
        rng = random.Random(SEED + i)
        groups = make_specialists(mode, rng, seen_numbers)
        cases = []
        for key, values in groups.items():
            cases += values if mode == "train" else values[: (96 if mode == "dev" else 180)]
        for a, b in itertools.combinations(SPECIALISTS, 2):
            remaining = 9000 if mode == "train" else 60
            for _ in range(100000):
                left, right = rng.choice(groups[a]), rng.choice(groups[b])
                key = (a, left["answer"], b, right["answer"])
                if mode != "train" and key in mixed_seen:
                    continue
                mixed_seen.add(key)
                cases.append(mixed(left, right, rng, mode))
                remaining -= 1
                if not remaining:
                    break
            assert remaining == 0
        cases = [r for r in cases if r["question"].lower() not in excluded_text]
        if mode == "train":
            all_train_questions = {r["question"] for r in cases}
            save_examples("specialists", cases)
            print(mode, Counter(r["kind"] for r in cases))
            continue
        assert all(x["question"] not in all_train_questions for x in cases)
        reading_rng = random.Random(SEED + 8)
        readings = defaultdict(list)
        for item in itertools.chain(reading("eval", reading_rng), novel(reading_rng, 2000)):
            if len(tok.encode(render(item)).ids) <= 440:
                readings[item["kind"]].append(item)
        for key, rows in readings.items():
            reading_rng.shuffle(rows)
            cases += rows[:48] if mode == "dev" else rows[48:176]
        if mode == "test":
            cases.extend(informal)
        save_examples(mode, cases)
        print(mode, Counter(r["kind"] for r in cases))
    save_examples("instructions", instruction_data(random.Random(SEED + 42)))


if __name__ == "__main__":
    build()
