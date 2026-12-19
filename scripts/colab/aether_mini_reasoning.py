"""Verified short computations for Mini. Keep the original daily tests unchanged."""

import datetime as dt
import json
import random

import aether_mini_posttrain as mini


def curriculum(transfer=False):
    """Generate six tasks, with independent templates and operands for transfer."""
    rng = random.Random(761902 + int(transfer))
    for i in range(4 if transfer else 600):
        a, b, c = rng.sample(range(61, 96) if transfer else range(3, 41), 3)
        yield mini.example(
            "arithmetic",
            f"Multiply the sum of {a} and {b} by {c}. Integer only."
            if transfer else f"Evaluate ({a} + {b}) * {c}. Give only the integer.",
            (a + b) * c,
        )
        sold = min(c, a * b - 1)
        yield mini.example(
            "remaining",
            f"From {a} identical rows with {b} seats each, reserve {sold} seats. How many unreserved? Digits only."
            if transfer else f"Pack {a} boxes of {b} pens. Ship {sold} pens. Output only the number left.",
            a * b - sold,
        )
        start = dt.datetime(2027, 1, 1, a % 24, b % 60)
        minutes = c * 17
        yield mini.example(
            "clock",
            f"At {start:%H:%M} a timer starts for {minutes} minutes. When does it ring? Give HH:MM."
            if transfer else f"Add {minutes} minutes to {start:%H:%M}. Return HH:MM only.",
            (start + dt.timedelta(minutes=minutes)).strftime("%H:%M"),
        )
        date = dt.date(2037 if transfer else 2024, (i % 12) + 1, 1) + dt.timedelta(days=a % 25)
        delta = b if i % 2 else -b
        yield mini.example(
            "calendar",
            f"Shift {date} by {delta:+d} calendar days. Reply YYYY-MM-DD."
            if transfer else f"What date falls {b} days {'after' if delta > 0 else 'before'} {date}? ISO date only.",
            date + dt.timedelta(days=delta),
        )
        values = [a, b, c, a % b]
        index = i % 2
        yield mini.example(
            "trace",
            f"Given xs={values}, compute xs[-1] + xs[{index}] in Python. Only the integer."
            if transfer else f"Python v={values}. What does print(v[{index}] + v[-1]) output? Number only.",
            values[index] + values[-1],
        )
        yield mini.example(
            "modulo",
            f"In Python, print(({a} + {b}) % {c}) displays which integer? Output only."
            if transfer else f"Go: return only the output of fmt.Println(({a} + {b}) % {c}).",
            (a + b) % c,
        )


def splits():
    import aether_mini_continue as daily

    replay, groups = daily.splits()
    groups["transfer"] = list(curriculum(transfer=True))
    held = [item["prompt"] for tests in groups.values() for item in tests]
    rows = {r["prompt"]: r["completion"] for r in map(json.loads, replay.splitlines())}
    for item in curriculum():
        label = item["answer"] + mini.STOP
        if rows.setdefault(item["prompt"], label) != label:
            raise ValueError("conflicting generated answers")
    if len(set(held)) != len(held) or set(held).intersection(rows):
        raise ValueError("duplicate evaluation prompt or evaluation leakage")
    ordered = list(rows.items())
    random.Random(761905).shuffle(ordered)
    data = "".join(json.dumps(dict(prompt=p, completion=c)) + "\n" for p, c in ordered)
    return data, groups


def worked_examples(held=False):
    """Practice composition separately from extracting a short final answer."""
    rng = random.Random(512908 + int(held))
    for i in range(24 if held else 48):
        a, b, c = rng.sample(range(42, 60) if held else range(5, 26), 3)
        if i % 2:
            subtotal, answer = a + b, (a + b) * c
            equations = f"{a} + {b} = {subtotal}, {subtotal} * {c} = {answer}"
            question = (
                f"Each shelf has {a} hardbacks and {b} paperbacks. Count the books on {c} shelves."
                if held else rng.choice((
                    f"Calculate ({a} + {b}) * {c}.",
                    f"A batch takes {a} red and {b} blue caps. How many caps for {c} batches?",
                    f"Add {a} to {b} and multiply the sum by {c}.",
                ))
            )
            task = "sum_product"
        else:
            subtotal, answer = a * b, a * b - c
            equations = f"{a} * {b} = {subtotal}, {subtotal} - {c} = {answer}"
            question = (
                f"A ferry has {a} decks of {b} cabins. If {c} cabins close, how many stay open?"
                if held else rng.choice((
                    f"Calculate {a} * {b} - {c}.",
                    f"Store {a} crates of {b} tiles and use {c} tiles. How many tiles are left?",
                    f"Subtract {c} from the product of {a} and {b}.",
                ))
            )
            task = "product_difference"
        request = question + " Write two equations separated by a comma. Use spaces around operators and * for multiplication."
        yield mini.example(task, request, equations)
        if not held and i % 4 < 2:
            # A distinct user turn asks for the result after the calculation.
            yield mini.example(
                "extract_result", "Now give the final number only.", answer,
                history=(("user", request), ("assistant", equations)),
            )


def worked_splits():
    """One 48-update shuffled epoch with arithmetic and instruction replay."""
    import aether_mini_continue as daily

    _, groups = splits()
    groups["worked"] = list(worked_examples(held=True))
    rng = random.Random(512910)
    replay = [r for r in daily.daily() if r["task"] not in ("remaining", "arithmetic")]
    rows = list(worked_examples()) + rng.sample(replay, 12) + rng.sample(mini.dataset("train"), 12)
    prompts = [r["prompt"] for r in rows] + [r["prompt"] for g in groups.values() for r in g]
    if len(set(prompts)) != len(prompts):
        raise ValueError("duplicate worked prompt or evaluation leakage")
    rng.shuffle(rows)
    return "".join(
        json.dumps(dict(prompt=r["prompt"], completion=r["answer"] + mini.STOP)) + "\n"
        for r in rows
    ), groups


def followup_cases(groups, outputs):
    """Ask for a number after the model's own answer to each two-step problem."""
    cases, indices = [], []
    source = ((name, row) for name, rows in groups.items() for row in rows)
    for i, ((name, row), reply) in enumerate(zip(source, outputs, strict=True)):
        if reply["index"] != i or reply["task"] != row["task"]:
            raise ValueError("first-turn case order changed")
        if name != "worked" and not (
            name in ("fresh", "challenge", "transfer")
            and row["task"] in ("arithmetic", "remaining", "word_math")
        ):
            continue
        history = [(m["role"], m["content"]) for m in row["messages"]]
        history.append(("assistant", reply["output"]))
        # The reference is only used for scoring. Neither it nor the other
        # adapter's response is sent in the follow-up prompt.
        answer = row["answer"].rsplit(" = ", 1)[-1]
        if not answer.isdecimal():
            raise ValueError("expected an integer reference")
        cases.append(mini.example(name, "Now give the final number only.", answer, history))
        indices.append(i)
    return cases, indices


def score_followup(groups, first, second):
    """Require two complete turns and charge both requests to the result."""
    cases, indices = followup_cases(groups, first)
    scores = {}
    for i, (case, j, reply) in enumerate(zip(cases, indices, second, strict=True)):
        if reply["task"] != case["task"] or reply["index"] != i:
            raise ValueError("follow-up case order changed")
        complete = first[j]["finish_reason"] == reply["finish_reason"] == "stop"
        group = scores.setdefault(case["task"], dict(total=0, correct=0, incomplete=0, seconds=0, tokens=0))
        group["total"] += 1
        group["correct"] += complete and mini.score(case, reply["output"])
        group["incomplete"] += not complete
        for key in ("seconds", "tokens"):
            group[key] += first[j][key] + reply[key]
    return scores
