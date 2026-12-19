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
