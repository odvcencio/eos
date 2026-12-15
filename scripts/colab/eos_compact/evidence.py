"""Public instruction mixture for reading, short QA and science questions."""

from collections import Counter
import hashlib
import json
import random
import re

from concise import key, REJECT
from tasks import QA, SEED, row, stream, usable


def stem(q):
    return key(q.split("\nA) ", 1)[0])


def blocked_questions():
    out = set()
    for name in ("arc_c_final", "arc_e_final", "openbook", "sciq_dev", "book_dev"):
        for item in stream(name):
            out.add(stem(item.get("question") or item["question_stem"]))
    for name in ("test", "dev", "fresh", "paraphrase", "calendar_test", "contrast"):
        path = QA / f"{name}.jsonl"
        for line in path.open():
            out.add(stem(json.loads(line)["question"]))
    return out


def science_examples(rng):
    """Shuffle each four-way question so that the answer occupies every slot.

    Always move the gold option by its original label. Free answers use
    separate prompts without choices.
    """
    for name in ("sciq", "book_train"):
        for item in stream(name):
            if name == "sciq":
                q = item["question"]
                gold = item["correct_answer"]
                wrong = [item["distractor" + str(i)] for i in range(1, 4)]
                passage = item.get("support") or ""
            else:
                q = item["question_stem"]
                options = item["choices"]
                labels = options["label"]
                if len(set(labels)) != 4 or len(options["text"]) != 4 or item["answerKey"] not in labels:
                    continue
                wrong = options["text"].copy()
                gold = wrong.pop(labels.index(item["answerKey"]))
                passage = item.get("fact1") or ""
            if not q or not gold or not all(wrong):
                continue
            q, gold, *wrong = [" ".join(x.split()) for x in [q, gold, *wrong]]
            keys = {s.casefold() for s in [gold, *wrong]}
            if len(keys) != 4 or "" in keys or REJECT.search(q):
                continue
            if re.search(r"\b(?:both [a-d]|[a-d] and [a-d]|of the above)\b", " ".join(keys), re.I):
                continue
            for slot in range(4):
                choices = rng.sample(wrong, len(wrong))
                choices.insert(slot, gold)
                text = q + "".join(f"\n{c}) {x}" for c, x in zip("ABCD", choices))
                yield row("science_mc", text + "\nAnswer with the letter.", "ABCD"[slot])
            if len(gold) <= 120:
                if q.endswith("?"):
                    yield row("science_short", q, gold)
                if passage and key(gold) and (" " + key(gold) + " ") in (" " + key(passage) + " "):
                    yield row("science_evidence", q, gold, passage)


def syllable_name(rng):
    def syllable():
        return rng.choice("bcdfgklmnprstvz") + rng.choice("aeiou")

    return "".join(syllable() for _ in range(rng.randint(2, 4))).capitalize()


# Each value is independent of the subject. Include common nouns, multi-word
# phrases and new strings that must be copied one subword at a time.
SCHEMAS = [
    (
        "{} adopted a {}.",
        "What animal did {} adopt?",
        "Who adopted a {}?",
        "hound|long haired cat|rabbit|parrot|turtle|guinea pig|puppy|kitten",
    ),
    (
        "{} wrote the {}.",
        "What did {} write?",
        "Who wrote the {}?",
        "review|opening scene|poem|memo|diary|article|annual report|recipe",
    ),
    (
        "{} prefers {}.",
        "What does {} like best?",
        "Who prefers {}?",
        "chess|board games|drama|science fiction|drumming|rock climbing|tea|pizza",
    ),
    (
        "{} studies {}.",
        "What subject does {} study?",
        "Who studies {}?",
        "art history|biology|physics|poetry|computer science|law|engineering|music",
    ),
    ("{} has a pet named {}.", "What is the name of {}'s pet?", "Whose pet is named {}?", None),
    (
        "{} won the {}.",
        "Which prize went to {}?",
        "Who won the {}?",
        "silver medal|gold medal|scholarship|trophy|book prize|cup|bronze medal",
    ),
    (
        "{} uses {}.",
        "What tool does {} use?",
        "Who uses {}?",
        "a hammer|a saw|a ruler|a spade|a garden rake|a sewing machine|a drill",
    ),
    ("{} is a member of {}.", "Which group does {} belong to?", "Who belongs to {}?", None),
    ("{} sailed on the {}.", "What ship was {} on?", "Who sailed on the {}?", None),
    (
        "{} took the {}.",
        "Which option did {} take?",
        "Who took the {}?",
        "coastal route|northern road|ferry|morning train|bus|evening flight|shortcut",
    ),
]


def synthetic(rng, count=85000):
    for _ in range(count):
        pattern, q, reverse, options = rng.choice(SCHEMAS)
        n = rng.randint(2, 6)

        def invented():
            name = syllable_name(rng)
            return name if rng.random() < 0.77 else name + " " + syllable_name(rng)

        names = list(dict.fromkeys(invented() for _ in range(3 * n)))
        if len(names) < n + 1:
            continue
        subjects = rng.sample(names, n + 1)
        values = rng.sample(options.split("|"), n + 1) if options else [invented() for _ in range(n + 1)]
        if len(set(values)) != n + 1 or set(subjects).intersection(values):
            continue
        facts = [pattern.format(k, v) for k, v in zip(subjects[:n], values[:n])]
        rng.shuffle(facts)
        passage = rng.choice([" ", "\n", " "]).join(facts)
        inverse = rng.random() < 0.35
        keys, answers = (values, subjects) if inverse else (subjects, values)
        missing = rng.random() < 0.23
        ix = n if missing else rng.randrange(n)
        if missing and keys[ix].casefold() in passage.casefold():
            continue
        yield row(
            "synthetic_missing" if missing else "synthetic",
            (reverse if inverse else q).format(keys[ix]),
            "unknown" if missing else answers[ix],
            passage,
        )


def evidence_pairs(rng):
    """Contrast an answer-containing window with a window missing the span.

    Removal of the span does not rule out an implicit answer. These are weak
    training labels only. Keep the separately annotated SQuAD 2 negatives.
    """
    for ex in stream("squad2"):
        answers = ex["answers"]["text"]
        if not answers or rng.random() > 0.52:
            continue
        passage = ex["context"].strip()
        a = answers[0].strip()
        if len(a) < 3 or len(a) > 80 or not a[0].isalnum() or key(a) in key(ex["question"]):
            continue
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", passage)
        matches = [i for i, s in enumerate(sentences) if a in s]
        if len(matches) != 1 or len(sentences) < 3:
            continue
        pos = matches[0]
        lo = max(0, pos - rng.randint(0, 2))
        hi = pos + rng.randint(1, 3)
        short = " ".join(sentences[lo:hi])
        if a in short and short != passage:
            yield row("reading_window", ex["question"], a, short)
        others = " ".join(sentences[:pos] + sentences[pos + 1 :])
        if rng.random() < 0.45 and len(others) > 90 and not any(key(r) in key(others) for r in answers):
            yield row("evidence_removed", ex["question"], "unknown", others)


def examples(rng):
    for line in (QA / "concise.jsonl").open():
        item = json.loads(line)
        if item["kind"] == "definition" and rng.random() > 0.45:
            continue
        yield item
    yield from science_examples(rng)
    yield from evidence_pairs(rng)
    yield from synthetic(rng)


def build():
    reserved = blocked_questions()
    seen = set()
    digest = hashlib.sha256()
    counts = Counter()
    collisions = 0
    with (QA / "evidence.jsonl").open("wb") as out:
        for item in examples(random.Random(SEED + 216)):
            name = stem(item["question"])
            if not name or not usable(item):
                continue
            if name in reserved:
                collisions += 1
                continue
            uid = hashlib.blake2b(
                (item["question"] + "\x00" + item["context"]).encode(), digest_size=20
            ).digest()
            if uid in seen:
                continue
            seen.add(uid)
            data = (json.dumps(item, ensure_ascii=False) + "\n").encode()
            digest.update(data)
            out.write(data)
            counts[item["kind"]] += 1
    report = {"counts": counts, "excluded": collisions, "sha256": digest.hexdigest()}
    (QA / "evidence.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    build()
