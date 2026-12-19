"""Continue an Eos Mini adapter in a fresh run and compare it with its parent."""

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import random

import aether_mini_posttrain as mini


def daily(held=False):
    """Build answers from the records, arithmetic or Python values used in the prompt."""
    rng = random.Random(47113 + int(held))
    names = (
        "June Noel Otto Meena Priya Cam Jules Dana"
        if held
        else "Jay Todd Luis Vic Devon Oli Kim Iman Suki Ruth Ivan Mo Rana Nell"
    ).split()
    for i in range(6 if held else 300):
        name, other, absent = rng.sample(names, 3)
        a, b = rng.sample(range(26, 36) if held else range(4, 26), 2)
        c = rng.randrange(1, min(a * b, 29))
        n, m, changed = rng.sample(range(701, 990) if held else range(101, 690), 3)

        def row(task, prompt, answer, history=()):
            return mini.example(task, prompt, answer, history)

        # Two operations with no ambiguity about which quantity to subtract.
        question = (
            f"A pallet has {a} trays of {b} cups. Remove {c} cups. How many remain? Just the count."
            if held
            else rng.choice(
                [
                    f"{name} made {a} batches of {b} rolls. {c} rolls were sold. How many remain? Number only.",
                    f"A shop received {a} lots of {b} pins and lost {c} pins. Return the remaining count only.",
                    f"There are {a} teams of {b} people. {c} people left. How many are present? Integer only.",
                ]
            )
        )
        yield row("remaining", question, a * b - c)
        yield row(
            "arithmetic",
            f"Only the result: ({a} + {c}) * {b}."
            if held
            else f"Compute ({a} + {c}) times {b}. Respond with just a number.",
            (a + c) * b,
        )

        # Use disjoint years, leap days and offsets crossing month boundaries.
        date = dt.date(
            rng.choice([2032, 2033] if held else [2024, 2025, 2027, 2028]),
            i % 12 + 1,
            23 + i % 6,
        )
        delta = a if i % 3 else -a
        query = (
            f"Offset {date} by {delta:+d} days. Answer YYYY-MM-DD only."
            if held
            else f"Give just the ISO date {a} days {'after' if delta > 0 else 'before'} {date}."
        )
        yield row("date", query, date + dt.timedelta(days=delta))
        at = dt.datetime(2028, 1, 1, i % 24, c + 29)
        yield row(
            "clock",
            (
                f"Time {at:%H:%M} plus {m} minutes. HH:MM only."
                if held
                else f"Shift {at:%H:%M} forward by {m} minutes. Give only the 24-hour time HH:MM."
            ),
            (at + dt.timedelta(minutes=m)).strftime("%H:%M"),
        )

        # Make missing items and corrections as common as ordinary lookups.
        selected = absent if i % 2 else name
        entries = [f"{name}={n}", f"{other}={m}"]
        rng.shuffle(entries)
        table = ", ".join(entries)
        yield row(
            "missing",
            f"Index: {table}. ID of {selected}? Just the ID or UNKNOWN if missing."
            if held
            else f"Directory: {table}. Look up {selected}. Respond with its ID or UNKNOWN if absent.",
            "UNKNOWN" if i % 2 else n,
        )
        who = name if i % 2 else other
        yield row(
            "correction",
            (
                f"Revise {name} to {changed}. Which ID is assigned to {who}? Digits only."
                if held
                else f"{name} now has ID {changed}. Return only the current ID for {who}."
            ),
            changed if i % 2 else m,
            [("user", f"Remember these IDs: {table}."), ("assistant", "OK.")],
        )
        tracking = f"{name.lower()}/{n}-{b}"
        yield row(
            "copy",
            (
                f"Return exactly what is inside brackets: [{tracking}]."
                if held
                else f"Extract the path only. Prefix: {other}. Path: {tracking}. Suffix: {m}."
            ),
            tracking,
        )
        open_item = (name, n) if i % 2 else (other, m)
        records = [
            f"{who} {number} {'active' if who == open_item[0] else 'closed'}"
            for who, number in [(name, n), (other, m)]
        ]
        rng.shuffle(records)
        fields = ("user", "case") if held else ("assignee", "id")
        yield row(
            "json",
            f"{' | '.join(records)}. Give the active record as JSON only. Keys {fields[0]} (string) and {fields[1]} (integer).",
            json.dumps(dict(zip(fields, open_item)), separators=(",", ":")),
        )

        values = [n, a, b, c, changed, m]
        rng.shuffle(values)
        start = i % 3
        yield row(
            "slice",
            (
                f"Given nums={values}, what does nums[{start}::2] return? Only the list."
                if held
                else f"Python x={values}. Output x[{start}::2] as a list only."
            ),
            json.dumps(values[start::2]),
        )
        yield row(
            "sort",
            f"Sort {values} {'largest first' if i % 2 else 'smallest first'}. Output just a JSON array.",
            json.dumps(sorted(values, reverse=bool(i % 2))),
        )
        # Short executable-language answers with known results. Never run model output.
        yield row(
            "code",
            (
                f"Python: replace LIMIT with the decimal bound to visit 0 through {n}. Return just the completed line: for k in range(LIMIT):"
                if held
                else f"Write just the Python for-loop header using k and range with one decimal integer. Include 0 through {n}."
            ),
            f"for k in range({n + 1}):",
        )
        yield row(
            "trace",
            (
                f"Go: What does fmt.Println(({n} + {a}) % {b}) print? Output only."
                if held
                else f"Go code: fmt.Print(({n} + {a}) % {b}). Respond with only the output."
            ),
            (n + a) % b,
        )


def splits():
    train = {}
    for item in daily():
        if train.setdefault(item["prompt"], item)["answer"] != item["answer"]:
            raise ValueError("conflicting daily labels")
    # Replay the original chat examples to preserve formatting and instruction following.
    rows = list(train.values()) + mini.dataset("train")
    original = mini.dataset("test")
    extra = list(mini.challenge_examples())
    random.Random(mini.SEED).shuffle(extra)
    fresh = list(daily(held=True))
    random.Random(47123).shuffle(fresh)
    groups = dict(fresh=fresh, pilot=original, challenge=extra)
    all_rows = rows + original + extra + fresh
    if len({r["prompt"] for r in all_rows}) != len(all_rows):
        raise ValueError("duplicate prompt or evaluation leakage")
    random.Random(47114).shuffle(rows)
    data = "".join(
        json.dumps(dict(prompt=r["prompt"], completion=r["answer"] + mini.STOP)) + "\n"
        for r in rows
    )
    return data, groups


def summarize(groups, before, after):
    report = {}
    offset = 0
    for key, cases in groups.items():
        end = offset + len(cases)
        left, right = before[offset:end], after[offset:end]
        for i, (case, a, b) in enumerate(zip(cases, left, right, strict=True), offset):
            for r in (a, b):
                if r["task"] != case["task"] or r["index"] != i:
                    raise ValueError("case order changed")
                if r["correct"] != (
                    r["finish_reason"] == "stop" and mini.score(case, r["output"])
                ):
                    raise ValueError("inconsistent score")
        report[key] = dict(
            total=len(cases),
            parent=sum(r["correct"] for r in left),
            trained=sum(r["correct"] for r in right),
            gained=sum(y["correct"] and not x["correct"] for x, y in zip(left, right)),
            lost=sum(x["correct"] and not y["correct"] for x, y in zip(left, right)),
        )
        offset = end
    if len(before) != offset or len(after) != offset:
        raise ValueError("extra results")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument("--root", type=Path, default=Path("/content/aether-mini"))
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument(
        "--steps",
        type=int,
        default=352,
        help="Total optimizer steps, including the parent",
    )
    parser.add_argument("--stage", choices=("train", "evaluate", "all"), default="all")
    curriculum = parser.add_mutually_exclusive_group()
    curriculum.add_argument("--reasoning", action="store_true", help="include computation practice and 24 new transfer tests")
    curriculum.add_argument("--worked-math", action="store_true", help="practice two equations and a separate answer turn with replay")
    parser.add_argument("--follow-up", action="store_true", help="also score a second number-only turn on two-step math")
    parser.add_argument("--shuffle-epochs", action="store_true", help="visit each eligible training row once per shuffled epoch")
    args = parser.parse_args()
    if args.follow_up and (not args.worked_math or args.stage == "train"):
        parser.error("--follow-up requires --worked-math and an evaluation stage")
    root, parent, eos = args.root.resolve(), args.parent.resolve(), args.eos.resolve()
    mini.check_base(root)
    if args.reasoning or args.worked_math:
        import aether_mini_reasoning
        data, groups = (aether_mini_reasoning.worked_splits() if args.worked_math else aether_mini_reasoning.splits())
    else:
        data, groups = splits()
    print(
        "Corpus",
        len(data.splitlines()),
        "Held out",
        {k: len(v) for k, v in groups.items()},
        flush=True,
    )
    if args.stage in ("train", "all"):
        mini.train(eos, root, args.steps, continuation=(parent, data), shuffle_epochs=args.shuffle_epochs)
    if args.stage in ("evaluate", "all"):
        recipe = json.loads((root / "recipe.json").read_text())
        if (
            recipe["parent_sha256"]
            != hashlib.sha256((parent / "mini.eosckpt").read_bytes()).hexdigest()
            or recipe["corpus_sha256"] != hashlib.sha256(data.encode()).hexdigest()
        ):
            raise ValueError("parent or corpus changed")
        cases = [r for items in groups.values() for r in items]
        (root / "daily-test.json").write_text(json.dumps(groups, indent=2))
        arms = []
        followups = {}
        for label, folder in (("parent", parent), ("trained", root)):
            adapter = folder / "mini-q4.eosn"
            report = json.loads((folder / "mini-q4.json").read_text())
            if (
                report["file_sha256"]
                != hashlib.sha256(adapter.read_bytes()).hexdigest()
                or report["completed_steps"]
                != mini.checkpoint_step(folder / "mini.eosckpt")
                or report["geometry_hash"] != mini.GEOMETRY
            ):
                raise ValueError("wrong adapter, checkpoint or geometry")
            arms.append(
                mini.evaluate(eos, root, label, cases, "daily-", adapter=adapter)
            )
            if args.follow_up:
                questions, _ = aether_mini_reasoning.followup_cases(groups, arms[-1])
                replies = mini.evaluate(eos, root, label, questions, "follow-", adapter=adapter)
                followups[label] = aether_mini_reasoning.score_followup(groups, arms[-1], replies)
        result = summarize(groups, *arms)
        (root / "daily-comparison.json").write_text(json.dumps(result, indent=2))
        if followups:
            (root / "follow-comparison.json").write_text(json.dumps(followups, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
