"""A held-out ISO date exercise and the optional custom JSONL interface."""

from collections import defaultdict
from datetime import date, timedelta
import random
import re
import unicodedata

from check_gates import rows


MONTHS = "January February March April May June July August September October November December".split()
START = date(1900, 1, 1)
DAYS = (date(2100, 1, 1) - START).days
FORMATS = (
    "What is {date} in ISO format?",
    "Convert {date} to ISO date.",
    "Write {date} as YYYY-MM-DD.",
    "ISO date for {date}?",
    "Format this date as YYYY-MM-DD: {date}.",
    "Convert this date to ISO 8601: {date}.",
    "Please give the ISO date for {date}.",
    "Change {date} to YYYY-MM-DD.",
)
DEV = ("Express the date {date} in ISO format.", "I need {date} in YYYY-MM-DD format.")
NEW = ("Can you put {date} into ISO date format?", "Use YYYY-MM-DD to write {date}.")
RESERVED = {"auto", "base", "facts", "choose", "verify"}
SPLITS = ("train", "dev", "test")


def validate_id(name, bank):
    if not re.fullmatch("[a-z][a-z0-9_-]{0,62}", name) or name in RESERVED or name in bank:
        raise ValueError("choose a new lowercase needle id")


def custom(path, name, bank, requires_context):
    validate_id(name, bank)
    data = defaultdict(list)
    seen = {}
    for i, ex in enumerate(rows(path), 1):
        if not isinstance(ex, dict) or set(ex) - {"split", "question", "context", "answer", "partner"}:
            raise ValueError(f"unexpected fields on row {i}")
        part, partner = ex.get("split"), ex.get("partner")
        if part not in SPLITS or (
            partner is not None and (not isinstance(partner, str) or partner not in bank)
        ):
            raise ValueError(f"invalid split or frozen partner on row {i}")
        q, c, a = ex.get("question"), ex.get("context", ""), ex.get("answer")
        if any(not isinstance(t, str) or "<|" in t or "\x00" in t for t in (q, c, a)):
            raise ValueError(f"invalid text or control marker on row {i}")
        q, c, a = q.strip(), c.strip(), a.strip()
        if not q or not a or (requires_context and not c):
            raise ValueError(f"missing text on row {i}")
        tags = [name]
        if partner is not None:
            spec = bank[partner]
            gate = spec["token_gate"]
            if (
                spec.get("completion")
                or gate.get("requires_records")
                or (gate.get("requires_context") and not c)
            ):
                raise ValueError(f"incompatible partner on row {i}")
            if a.count("|") != 1 or " | " not in a or not all(p.strip() for p in a.split("|")):
                raise ValueError(f"expected two answers in order on row {i}")
            tags.append(partner)
        key = unicodedata.normalize("NFKC", " ".join((c or q).split())).casefold()
        if seen.setdefault(key, part) != part:
            raise ValueError(f"overlap between splits on row {i}")
        data[part].append(
            dict(
                kind="mix" if partner else "custom",
                question=q,
                context=c,
                answer=a,
                tags=sorted(tags),
                aliases=[],
            )
        )
    if any(not data[split] for split in SPLITS) or not any(len(r["tags"]) == 1 for r in data["train"]):
        raise ValueError("need train/dev/test and at least one single-task training example")
    return dict(data)


def date_example(day, rng, templates):
    month = MONTHS[day.month - 1]
    if rng.random() < 0.24:
        month = month[:3]
    text = rng.choice((f"{month} {day.day}, {day.year}", f"{day.day} {month} {day.year}"))
    q = rng.choice(templates).format(date=text)
    return dict(question=q, answer=day.isoformat(), context="", kind="date", aliases=[], tags=["dates"])


def pair(first, other, rng):
    if rng.randrange(2):
        first, other = other, first
    return dict(
        question=first["question"] + " " + other["question"],
        answer=first["answer"] + " | " + other["answer"],
        context="",
        kind="mix",
        aliases=[],
        tags=sorted(first["tags"] + other["tags"]),
    )


def dates(groups, sizes=(24000, 512, 800)):
    """Draw dates without replacement. No ordering pairs in training or development."""
    rng = random.Random(93012)
    days = iter(rng.sample(range(DAYS), sum(sizes)))
    data = {}
    for part, n in zip(SPLITS, sizes, strict=True):
        items = []
        for i in range(n):
            day = START + timedelta(days=next(days))
            if part == "test":
                # Five equal groups. Seen and new phrasings, two trained pairings, one novel pairing.
                partner = (None, None, "geography", "elements", "ordering")[i % 5]
                templates = NEW if i % 5 == 1 else FORMATS
            else:
                partner = (None, None, None, "geography", "elements")[i % 5]
                templates = FORMATS if part == "train" else DEV
            item = date_example(day, rng, templates)
            if partner:
                item = pair(item, rng.choice(groups[part][partner]), rng)
            items.append(item)
        data[part] = items
    return data


def train_pairs(data, groups, count):
    """Add a small amount of direct training on a formerly unseen combination."""
    rng = random.Random(5931)
    examples = [x for x in data["train"] if x["tags"] == ["dates"]]
    items = rng.sample(examples, count)
    partners = rng.sample(groups["train"]["ordering"], count)
    extra = [pair(a, b, rng) for a, b in zip(items, partners, strict=True)]
    return [*data["train"], *extra]


def additional_test(data, groups, n=1000):
    """A separate comparison set with new calendar dates. Never used for fitting."""
    import re

    rng = random.Random(710304)
    used = {re.search(r"\d{4}-\d\d-\d\d", row["answer"])[0] for items in data.values() for row in items}
    choices = [START + timedelta(days=i) for i in range(DAYS)]
    dates = rng.sample([v for v in choices if v.isoformat() not in used], n)
    new = ("Show {date} in ISO date notation.", "Reformat {date} as YYYY-MM-DD.")
    result = []
    for i, day in enumerate(dates):
        partner = (None, None, "geography", "elements", "ordering")[i % 5]
        x = date_example(day, rng, new if i % 5 == 1 else FORMATS)
        if partner:
            x = pair(x, rng.choice(groups["test"][partner]), rng)
        result.append(x)
    return result


def expose_frozen(train, bank, tokenizer):
    """Also fit the single-task answer with the highest eligible frozen competitor.

    Tags denote the participating adapters for these *extra training rows*.
    The original task, answer and all development and test rows stay intact.
    """
    from gates import encode, predict

    gates = {k: spec["token_gate"] for k, spec in bank.items()}
    singles = [x for x in train if len(x["tags"]) == 1]
    extra = []
    for row, features in zip(singles, encode(tokenizer, singles), strict=True):
        _, mix = predict(gates, features, row["context"])
        if mix:
            partner = next(iter(mix))
            if not bank[partner].get("completion"):
                extra.append({**row, "tags": sorted([*row["tags"], partner])})
    return [*train, *extra]


def rehearsal():
    """Rebuild public question examples for fitting the new gate. No original training session needed."""
    from tasks import make_specialists, mixed, novel, row, SEED
    from weekday_cases import calendar_cases, TRAIN, DEV as WEEK_DEV, TEST

    existing, seen_numbers = {}, set()
    rng = random.Random(SEED + 197)
    data = {}
    for i, split in enumerate(SPLITS):
        groups = make_specialists(split, random.Random(SEED + i), seen_numbers)
        existing[split] = groups
        group = [x for values in groups.values() for x in values[: None if i == 0 else 96]]
        for _ in range(8000 if i == 0 else 96):
            a, b = rng.sample(sorted(groups), 2)
            group.append(mixed(rng.choice(groups[a]), rng.choice(groups[b]), rng, split))
        group += list(calendar_cases(split, (TRAIN, WEEK_DEV, TEST)[i], "calendar"))
        group += list(novel(rng, 1800 if i == 0 else 64))
        data[split] = group
    # Only questions and the presence of context affect these negative examples.
    # Include unrelated requests, including other uses of dates and times.
    instructions = []
    for query in (
        "Who was born in {}?",
        "What happened in {}?",
        "Where is {} located?",
        "When was {} founded?",
        "What is the date of {}?",
        "What does {} mean?",
        "Who wrote {}?",
        "Which year did {} open?",
        "Find the meeting code for {}.",
        "Classify this {}.",
        "Give me a summary of {}.",
        "How does {} work?",
        "Which city is mentioned in {}?",
        "Give the sentiment of this {}.",
    ):
        for term in (
            "event",
            "article",
            "story",
            "review",
            "message",
            "passage",
            "movie",
            "text",
            "news item",
            "company",
            *MONTHS,
        ):
            instructions.append(row("background", query.format(term), "unknown"))
    rng.shuffle(instructions)
    data["dev"].extend(instructions[:52])
    data["instructions"] = instructions[52:] * 60
    return existing, data
