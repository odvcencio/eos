"""Calibrate the ISO demonstration's gate on disjoint questions. Never retrain its LoRA."""

import argparse
from contextlib import chdir
from datetime import date, timedelta
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata

from addon import SCRIPTS, read_kit, breakdown, write
from addon_examples import START, DAYS, date_example, pair, dates, train_pairs, rehearsal
from check_gates import rows
from compare_deployment import compare
from export import archive
from run import adapters, digest
from unpack import unpack


def conservative_cut(scores, truth):
    """Keep at least 99.5% of validation positives, minimize FP and then misses.

    Take an interior point of the resulting interval in log odds. Inclusive
    comparisons always keep tied scores on the same side.
    """
    scores = list(map(float, scores))
    pairs = list(zip(scores, truth, strict=True))
    positives = sorted(p for p, t in pairs if t)
    negatives = sorted(p for p, t in pairs if not t)
    if not positives or not negatives or not all(0 <= v <= 1 for v in scores):
        raise ValueError("expected both classes and finite probabilities")
    ceiling = positives[len(positives) // 200]
    lo = max((n for n in negatives if n < ceiling), default=0.0)
    hi = next(p for p in positives if p > lo) if ceiling > lo else ceiling
    if hi <= 0:
        raise ValueError("no positive cutoff")

    def odds(p):
        p = min(1 - 1e-12, max(1e-12, p))
        return p / (1 - p)

    cut = 1 / (1 + 1 / math.sqrt(odds(hi) * odds(lo)))
    return min(hi, max(math.nextafter(lo, 1.0), cut))


def partition(questions, counts=(30000, 16000, 60000)):
    unique = {}
    for text in questions:
        key = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
        if key:
            unique.setdefault(key, text)
    order = sorted(unique, key=lambda k: hashlib.sha256(k.encode()).digest())
    if len(order) < sum(counts):
        raise ValueError("too few distinct negatives")
    stream = iter(order)
    return [[{"question": unique[next(stream)], "tags": []} for _ in range(n)] for n in counts]


def transfers(data, groups, followup, n=800):
    rng = random.Random(3853901)
    used = {
        re.search(r"\d{4}-\d\d-\d\d", x["answer"])[0] for split in [*data.values(), followup] for x in split
    }
    days = (START + timedelta(days=i) for i in range(DAYS))
    chosen = rng.sample([day for day in days if day.isoformat() not in used], n)
    prompts = (
        "Return the ISO version of {date}.",
        "Can you express {date} as YYYY-MM-DD?",
        "Use ISO 8601 for this date: {date}.",
        "I'd like {date} written in year-month-day order.",
        "Please put {date} into YYYY-MM-DD.",
        "Rewrite {date} as an ISO date.",
        "I need {date} in YYYY-MM-DD notation.",
        "What's the ISO representation of {date}?",
    )
    result = []
    for i, day in enumerate(chosen):
        question = date_example(day, rng, prompts)
        if i % 2:
            question = pair(question, rng.choice(groups["test"]["ordering"]), rng)
        result.append(question)
    return result


POSITIVE = [
    "What date is {date} in ISO?",
    "Give me {date} as YYYY-MM-DD.",
    "Please express {date} as year-month-day.",
    "{date} in ISO, please.",
    "Convert {date} to year-month-day.",
    "Hey, what's {date} in YYYY-MM-DD form?",
    "I need {date} written as four-digit year, month and day separated by hyphens.",
    "Format {date} as YYYY-MM-DD, ISO 8601 style.",
    "Can you put {date} into year-month-day form?",
    "Just {date} in ISO 8601, please.",
    "Turn {date} into YYYY-MM-DD.",
    "What's the ISO version of {date}?",
    "Please give {date} as a year, month and day with hyphens.",
    "Render {date} in YYYY-MM-DD format.",
    "Need {date} in ISO.",
    "{date} in year-month-day form, thanks.",
    "Express {date} using YYYY-MM-DD.",
    "Show {date} in ISO 8601 year-month-day format.",
    "For the form, give the ISO notation for {date}.",
    "ISO for {date}?",
    "I want the YYYY-MM-DD value of {date}.",
    "Please change {date} to a hyphenated year, month and day.",
]

NEGATIVE = [
    "What is the ISO standard applicable on {date} for this industry?",
    "Was {date} a weekday or a weekend day?",
    "What happened on {date}?",
    "How does {date} compare to the previous day?",
    "What events are scheduled for {date}?",
    "Is {date} before or after the planned deadline?",
    "What was the weather forecast for {date}?",
    "Which ISO week does {date} fall into?",
    "How many days after {date} is the next milestone?",
    "What holidays were observed on {date}?",
    "What was scheduled to occur on {date}?",
    "Is there a meeting on {date}?",
    "How does the schedule on {date} differ from the schedule the day before?",
    "What ISO standard documentation was in effect around {date}?",
    "What public events took place on {date}?",
    "Was {date} a business day?",
    "What happened the day after {date}?",
    "How does {date} compare with the same weekday last week?",
]

VALIDATION = [
    "Express {date} using only a four-digit year, month, and day with hyphens.",
    "Give {date} solely as YYYY-MM-DD with a four-digit year.",
    "ISO 8601 please for {date}.",
    "How do I put {date} in year-month-day notation?",
    "What is the ISO spelling of {date}?",
]

VALIDATION_NEGATIVE = [
    "How many days until {date}?",
    "Which day of the week is {date}?",
    "Who was born on {date}?",
    "What is the ISO week number for {date}?",
]

TRANSFER = [
    "Give the ISO equivalent of {date}.",
    "List {date} in YYYY-MM-DD order.",
    "What would {date} look like in ISO notation?",
    "Put {date} in year-month-day sequence.",
    "I need the ISO form for {date} please.",
    "What is {date} written as a four-digit year, month, and day with hyphens?",
    "Convert {date} to YYYY-MM-DD, using a four-digit year and hyphens.",
    "How would {date} appear as a four-digit year, a two-digit month, and a two-digit day separated by hyphens?",
    "Using hyphens between a four-digit year, month, and day, write {date}.",
    "Output {date} only as a hyphen-separated four-digit year, month, and day.",
]

TRANSFER_NEGATIVE = [
    "Can we move the event from {date}?",
    "Which big events happened on {date}?",
    "Did it rain on {date}?",
    "What week of the year was {date} in?",
    "Look up the ISO publication from {date}.",
    "What month is two months after {date}?",
    "Which numbers are in {date}?",
    "What day of the year was {date}?",
]


def augment(cases, positive, negative, count, seed):
    """Learn the difference between reformatting and other questions mentioning the same date."""
    rng = random.Random(seed)
    subset = [x for x in cases if x["tags"] == ["dates"]]
    days = [date.fromisoformat(x["answer"]) for x in rng.sample(subset, min(count, len(subset)))]
    pos = [date_example(day, rng, positive) for day in days]
    neg = [{"question": date_example(day, rng, negative)["question"], "tags": []} for day in days]
    return pos, neg


def challenge(data, groups, earlier, count=1000):
    """New dates and questions on both sides. No queries in this function are used for fitting."""
    rng = random.Random(4114)
    used = {
        re.search(r"\d{4}-\d\d-\d\d", x["answer"])[0] for split in [*data.values(), earlier] for x in split
    }
    days = (START + timedelta(days=i) for i in range(DAYS))
    chosen = rng.sample([day for day in days if day.isoformat() not in used], count)
    pos, neg = [], []
    for i, day in enumerate(chosen):
        question = date_example(day, rng, TRANSFER)
        if i % 2:
            question = pair(question, rng.choice(groups["test"]["ordering"]), rng)
        pos.append(question)
        neg.append({"question": date_example(day, rng, TRANSFER_NEGATIVE)["question"], "tags": []})
    return pos, neg


def refit(kit, trained, notes, out, work):
    from tokenizers import Tokenizer
    from robust_gates import fit_gates
    from gates import encode, predict
    from tasks import SEED

    bank, hashes = read_kit(kit, work)
    unpack(notes, work / "background")
    unpack(trained, work / "source")
    info = json.loads((work / "source/metrics.json").read_bytes())
    if not info["demo"] or info["id"] != "dates" or info["kit_sha256"] != digest(kit):
        raise ValueError("expected the date demonstration trained against this starter")
    path = "new/adapters/dates"
    allowed = adapters("new/adapters", ["dates"])
    for name in allowed:
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work / "source" / name, work / name)
    meta = work / path / "needle_spec.json"
    spec = json.loads(meta.read_bytes())
    if spec["id"] != "dates" or spec["base_model"] != bank["geography"]["base_model"]:
        raise ValueError("date adapter mismatch")
    tok = Tokenizer.from_file(str(work / "base/tokenizer.json"))
    with chdir(work):
        Path("public").mkdir()
        Path("examples").mkdir()
        groups, prior = rehearsal()
    data = dates(groups)
    with gzip.open(work / "background/notes.jsonl.gz", "rt", encoding="utf-8", newline="\n") as f:
        train, calibration, unseen = partition(json.loads(line)[0] for line in f)
    positives = train_pairs(data, groups, info.get("ordering_pairs", 0))
    train.extend(random.Random(SEED).sample(prior["train"], 16000))
    calibration += prior["dev"]
    pos, neg = augment(data["train"], POSITIVE, NEGATIVE, 7000, 508)
    positives += pos
    train += neg
    extra_dev, neg_dev = augment(data["dev"], VALIDATION, VALIDATION_NEGATIVE, 300, 923)
    positive_dev = data["dev"] + extra_dev
    calibration += neg_dev
    old = spec["token_gate"]
    new = fit_gates(
        ["dates"], positives + train, positive_dev + calibration, tok, cap=256, cut_fn=conservative_cut
    )["dates"]
    spec["token_gate"] = new
    meta.write_text(json.dumps(spec, allow_nan=False) + "\n")
    scores = {
        "kit_sha256": digest(kit),
        "trained_sha256": digest(trained),
        "notes_sha256": digest(notes),
        "threshold": new["threshold"],
        "old_threshold": old["threshold"],
    }
    gates = {"original": old, "calibrated": new}
    source = work / "source"
    followup = rows(source / "examples/followup.jsonl")
    transfer = transfers(data, groups, followup)
    final_cases, unrelated_dates = challenge(data, groups, followup + transfer)
    for key, examples in [
        ("dev_dates", positive_dev),
        ("dev_other", calibration),
        ("held_out_other", unseen),
        ("held_out_nonformatting", unrelated_dates),
    ]:
        scores[key] = {"n": len(examples), "original": 0, "calibrated": 0}
        for features in encode(tok, examples):
            probs, _ = predict(gates, features)
            for name, p in probs.items():
                scores[key][name] += int(p >= gates[name]["threshold"])
        print(key, scores[key])
    files = ["calibration.json", *allowed]
    paths = []
    for split in ("addon_test", "followup", "retention"):
        p = "examples/" + split + ".jsonl"
        shutil.copyfile(source / p, work / p)
        paths.append(p)
    for name, cases in [("transfer", transfer), ("challenge", final_cases)]:
        p = f"examples/{name}.jsonl"
        write(work / p, cases)
        paths.append(p)
    subprocess.run(
        [
            sys.executable,
            "-u",
            SCRIPTS / "bench_bank.py",
            "--base",
            "base",
            "--bank",
            "bank",
            "new/adapters",
            "--cases",
            *paths,
            "--out",
            "after",
        ],
        cwd=work,
        check=True,
    )
    for p in paths:
        name = Path(p).stem
        pred = "after/" + name + ".json"
        outputs = json.loads((work / pred).read_bytes())
        cases = rows(work / p)
        if name == "retention":
            before = json.loads((source / "before/retention.json").read_bytes())
            scores[name] = compare(cases, digest(work / p), outputs, before)
        else:
            scores[name] = breakdown(cases, outputs, "dates", False)["auto"]
        files.extend([p, pred])
        print(name, scores[name])
    for p, h in hashes.items():
        if digest(work / p) != h:
            raise ValueError("changed starter")
    for p in allowed:
        if p != path + "/needle_spec.json" and digest(work / p) != digest(source / p):
            raise ValueError("changed adapter")
    (work / "calibration.json").write_text(json.dumps(scores, indent=2) + "\n")
    archive(work, out, files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["kit", "trained", "notes", "out"]:
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        refit(args.kit, args.trained, args.notes, args.out, Path(temp) / "experiment")
