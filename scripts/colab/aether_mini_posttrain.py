"""Post-train Mini on a Colab GPU using Eos's native looped MoE adapter trainer."""

import argparse
import datetime
import hashlib
import json
import math
import random
import re
import statistics
import struct
import subprocess
import time
import urllib.request
from pathlib import Path


BASE = "thinkingmachines/Inkling-2-Mini-Base@b733a3f3232b24bf3f8015d80ca16705d972d40a"
GEOMETRY = "c1411bc8ff82d3e89b9348c2de97b31934d15767fcab84d61e711f06bd5ee9d5"
SEED = 121477
STOP = "<|im_end|>"


def chat(turns):
    return (
        "".join(f"<|im_start|>{role}\n{text}{STOP}\n" for role, text in turns)
        + "<|im_start|>assistant\n"
    )


def example(task, question, answer, history=()):
    turns = [*history, ("user", question)]
    return dict(
        task=task,
        messages=[dict(role=r, content=t) for r, t in turns],
        prompt=chat(turns),
        answer=str(answer),
    )


def examples(split):
    """Separate entities and operand ranges. Some tasks share a template."""
    if split not in ("train", "test"):
        raise ValueError("unknown split")
    held = split == "test"
    rng = random.Random(SEED + int(held))
    names = (
        "Sage Kai Drew Rory Quinn Alba".split()
        if held
        else "Ida Ezra Hana Sam Bo Amir Ana Pat Uma Ray Eden Leon Zia".split()
    )
    teams = (
        "cedar oak ash pine".split()
        if held
        else "violet red silver amber green coral blue teal".split()
    )
    count = 6 if held else 144
    for i in range(count):
        people = rng.sample(names, 4)
        groups = rng.sample(teams, 3)
        lines = [f"{name} is on team {team}." for name, team in zip(people, groups)]
        rng.shuffle(lines)
        person = people[i % 3]
        query = (
            f"Which team is {person} on? Just the team."
            if held
            else f"Give only {person}'s team."
        )
        yield example("lookup", " ".join(lines) + "\n" + query, groups[i % 3])
        who = people[3] if i % 2 else person
        ask = (
            f"Find {who}'s team. Answer unknown if absent. One word."
            if held
            else f"What team does {who} belong to? One word, unknown if missing."
        )
        yield example(
            "context",
            ask,
            "unknown" if i % 2 else groups[i % 3],
            [
                ("user", "Remember the roster. " + " ".join(lines)),
                ("assistant", "Understood."),
            ],
        )
        a, b = rng.randint(60, 95) if held else rng.randint(8, 59), rng.randint(1, 7)
        op = i % 3
        answer = [a + b, a - b, a * b][op]
        expr = f"{a} {['+', '-', '*'][op]} {b}"
        yield example(
            "arithmetic",
            (
                f"Calculate {expr}. Only the number."
                if held
                else f"What is {expr}? Reply with the integer only."
            ),
            answer,
        )
        test = answer if i % 2 else answer + 1
        yield example(
            "comparison",
            (
                f"Does {expr} equal {test}? yes or no only."
                if held
                else f"Is {expr} = {test}? Only yes or no."
            ),
            "yes" if answer == test else "no",
        )
        pair = dict(name=person, team=groups[i % 3])
        instruction = (
            "Return compact JSON with keys name and team for "
            if held
            else "Only JSON, fields name and team. Look up "
        )
        yield example(
            "json",
            instruction + person + ". " + " ".join(lines),
            json.dumps(pair, separators=(",", ":")),
        )
        # Ground truth comes from a fixed transformation.
        values = rng.sample(range(31, 51) if held else range(30), 4)
        direction = i % 2
        expected = sorted(values, reverse=bool(direction))
        yield example(
            "sort",
            f"Sort {values} {'descending' if direction else 'ascending'}. "
            + ("Only a JSON array." if held else "JSON list only."),
            json.dumps(expected),
        )
        if i % 2:
            yield example(
                "extract",
                f"Copy the code only. Item {person}, code {a}-{groups[0]}, bin {b}.",
                f"{a}-{groups[0]}",
            )
        else:
            yield example(
                "format",
                f"Return only the uppercase spelling of {person}.",
                person.upper(),
            )
    for i in range(6 if held else 90):
        name = names[i % len(names)]
        day = (["Fri", "Sat"] if held else ["Mon", "Tue", "Wed", "Thu"])[
            i % (2 if held else 4)
        ]
        hour = (i // len(names)) % 8 + 9
        yield example(
            "reminder",
            f"Meeting: {name}, {day} at {hour}:00. Write a reminder in this exact format: Meet WHO on DAY at TIME.",
            f"Meet {name} on {day} at {hour}:00.",
        )
    # Generated code is scored as text and is never executed.
    verbs = [
        ("add", "{x} + {y}"),
        ("multiply", "{x} * {y}"),
        ("subtract", "{x} - {y}"),
        ("maximum", "max({x}, {y})"),
        ("minimum", "min({x}, {y})"),
        ("absolute difference", "abs({x} - {y})"),
    ]
    for i in range(6 if held else 144):
        name, expr = verbs[i % len(verbs)]
        x, y = (
            ("left", "right")
            if held
            else (f"arg{i // 6}", f"arg{i // 6 + 1}")
            if i >= 24
            else [("p", "q"), ("a", "b"), ("first", "second"), ("u", "v")][i // 6]
        )
        yield example(
            "code",
            f"Python {name} function of {x} and {y}. Output just the return statement.",
            "return " + expr.format(x=x, y=y),
        )


def challenge_examples():
    """Unseen prompts requiring corrections, composed operations and exact text."""
    rng = random.Random(344979)
    for j, (person, other) in enumerate(
        [
            ("Dara", "Fox"),
            ("Axel", "Zoey"),
            ("Ivy", "Luis"),
            ("Adil", "Bella"),
            ("Omar", "Gia"),
            ("Nia", "Ben"),
        ]
    ):
        room, before, wrong = rng.sample(range(101 + 80 * j, 181 + 80 * j), 3)
        a, b, c = rng.sample(range(11, 26), 3)
        hist = [
            (
                "user",
                f"{other} is in room {wrong}. {person} is in room {before}. Keep this for later.",
            ),
            ("assistant", "Understood."),
        ]
        yield example(
            "correction",
            f"Update: {person} moved to room {room}. Which room is {person} now in? Just the number.",
            room,
            hist,
        )
        roster = f"{other} handles {wrong}. {person} handles {before}."
        present = j % 2 == 1
        yield example(
            "missing",
            f"Job list: {roster} Who handles {before if present else room}? Give only the name or UNKNOWN if unlisted.",
            person if present else "UNKNOWN",
        )
        yield example(
            "word_math",
            f"{person} sold {a} boxes with {b} pens each. {c} pens were returned. How many pens stayed sold? Only the whole number.",
            a * b - c,
        )
        start = datetime.date(2028, 2, 24) + datetime.timedelta(days=j)
        yield example(
            "calendar",
            f"Which date is {a} days after {start.isoformat()}? Give the date in YYYY-MM-DD only.",
            (start + datetime.timedelta(days=a)).isoformat(),
        )
        yield example(
            "json",
            f'Log: {other} / {wrong} / open; {person} / {before} / done. Return only a JSON object with "ticket" (number) and "agent" for the open item.',
            json.dumps(dict(ticket=wrong, agent=other)),
        )
        seq = [a, b, c, wrong, room, before]
        k = j % 3 + 1
        yield example(
            "slice",
            f"Python: items = {seq}\nWhat is printed by print(items[{k}::2])? Only output the list.",
            str(seq[k::2]),
        )
        yield example(
            "edit",
            f"Fix the Python off-by-one: the loop must include {room}. Use a single decimal integer in range(). Replace just this one line and return only the fixed line:\nfor i in range({room}):",
            f"for i in range({room + 1}):",
        )
        yield example(
            "copy",
            f"Print exactly the text between the two delimiters: <tag>issue/{person.lower()}-{room}.{a}</tag>. No quotes.",
            f"issue/{person.lower()}-{room}.{a}",
        )


def dataset(split):
    seen = {}
    for row in examples(split):
        prev = seen.setdefault(row["prompt"], row)
        if prev["answer"] != row["answer"]:
            raise ValueError("conflicting training labels")
    data = list(seen.values())
    random.Random(SEED).shuffle(data)
    return data


def training_data():
    train, test = dataset("train"), dataset("test")
    if {x["prompt"] for x in train} & {x["prompt"] for x in test}:
        raise ValueError("held-out prompt in training set")
    return "".join(
        json.dumps(dict(prompt=r["prompt"], completion=r["answer"] + STOP)) + "\n"
        for r in train
    )


def check_base(root):
    source = json.loads((root / "base/source.json").read_text())
    if f"{source['model']}@{source['revision']}" != BASE:
        raise ValueError("wrong Mini base or revision")


def checkpoint_header(path):
    with path.open("rb") as f:
        header = f.read(80)
    if len(header) < 20 or header[:8] != b"EOSCKPT1":
        raise ValueError("unexpected Eos checkpoint header")
    version, step = struct.unpack_from("<IQ", header, 8)
    if version == 2:
        if len(header) < 80 or struct.unpack_from("<Q", header, 28)[0] > step:
            raise ValueError("invalid shuffled Eos checkpoint header")
    elif version != 1:
        raise ValueError("unexpected Eos checkpoint version")
    return version, step


def checkpoint_step(path):
    return checkpoint_header(path)[1]


def train(eos, root, steps, *, continuation=None, seq_len=128, shuffle_epochs=False):
    check_base(root)
    data = training_data() if continuation is None else continuation[1]
    digest = hashlib.sha256(data.encode()).hexdigest()
    ckpt = root / "mini.eosckpt"
    config = root / "recipe.json"
    options = [
        "--local",
        "--dir",
        str(root / "base"),
        "--corpus",
        str(root / "train.jsonl"),
        "--targets",
        "m1",
        "--freeze-vocab",
        "--layers",
        "20,21,22,23",
        "--rank",
        "16",
        "--alpha",
        "32",
        "--seq-len",
        str(seq_len),
        "--batch-size",
        "1",
        "--grad-accum",
        "2",
        "--lr",
        "0.00015" if continuation is None else "0.00008",
        "--min-lr",
        "0.00002" if continuation is None else "0.000008",
        "--warmup",
        "4",
        "--lambda-kl",
        "0",
        "--backend",
        "cuda",
        "--expert-format",
        "tq3",
        "--dense-format",
        "q4",
        "--save-every",
        "4",
        "--log-every",
        "1",
        "--skip-eval",
        "--seed",
        str(SEED),
        "--ckpt",
        str(ckpt),
        "--id",
        "aether-mini-daily",
        "--json",
    ]
    if shuffle_epochs:
        options.append("--shuffle-epochs")
    recipe = dict(base=BASE, corpus_sha256=digest, options=options)
    source = ckpt
    if continuation is not None:
        parent = continuation[0].resolve()
        parent_ckpt = parent / "mini.eosckpt"
        if parent == root.resolve() or (ckpt.exists() and ckpt.samefile(parent_ckpt)):
            raise ValueError("continue into a separate output directory")
        previous = json.loads((parent / "recipe.json").read_text())
        if previous["base"] != BASE:
            raise ValueError("wrong parent model")
        version, previous_steps = checkpoint_header(parent_ckpt)
        if previous_steps >= steps:
            raise ValueError("continuation requires a larger total step count")
        recipe.update(
            parent_steps=previous_steps,
            parent_sha256=hashlib.sha256(parent_ckpt.read_bytes()).hexdigest(),
        )
        if version == 2:
            if not shuffle_epochs or previous["corpus_sha256"] != digest:
                raise ValueError("a shuffled parent requires --shuffle-epochs and its original corpus")
            # The sampler fingerprint binds the original migration, even
            # when the immediate parent has since advanced a few epochs.
            old = previous["options"]
            if "--shuffle-parent-sha256" in old:
                i = old.index("--shuffle-parent-sha256")
                options.extend(old[i:i + 2])
        elif shuffle_epochs:
            options.extend(["--shuffle-parent-sha256", recipe["parent_sha256"]])
        if not ckpt.exists():
            source = parent_ckpt
    if ckpt.exists() and (
        not config.exists() or json.loads(config.read_text()) != recipe
    ):
        raise ValueError("use a new directory for a different training recipe")
    done = checkpoint_step(source) if source.exists() else 0
    if steps < 1 or done > steps:
        raise ValueError(f"requested {steps} total steps, checkpoint already at {done}")
    config.write_text(json.dumps(recipe, indent=2))
    (root / "train.jsonl").write_text(data)
    (root / "test.json").write_text(json.dumps(dataset("test"), indent=2))
    for fmt in ("bf16", "q4"):
        initial = fmt == "bf16" and done < steps
        cmd = [
            str(eos),
            "moe",
            "train-lora",
            *options,
            "--steps",
            str(steps if initial else 0),
            "--quant-out",
            fmt,
            "--out",
            str(root / f"mini-{fmt}.eosn"),
        ]
        if source.exists():
            cmd.extend(["--resume", str(source)])
        log = root / f"step-{steps}-{fmt}.log"
        with log.open("w") as out:
            with subprocess.Popen(cmd, text=True, stdout=subprocess.PIPE) as proc:
                for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    if line.startswith("moe-lora"):
                        print(line.rstrip(), flush=True)
                if proc.wait():
                    raise RuntimeError(f"{fmt} trainer exited {proc.returncode}")
        body = log.read_text()
        report = json.loads(body[body.index("{") :])
        if (
            checkpoint_step(ckpt) != steps
            or report["geometry_hash"] != GEOMETRY
            or report["revision"] != BASE.split("@")[1]
            or not math.isfinite(report["grad_norm"])
            or "cuda" not in report["backend"].lower()
        ):
            raise ValueError("check the Mini geometry, trainer state and GPU backend")
        source = ckpt
        report["completed_steps"] = steps
        report["file_sha256"] = hashlib.sha256(
            (root / f"mini-{fmt}.eosn").read_bytes()
        ).hexdigest()
        (root / f"mini-{fmt}.json").write_text(json.dumps(report, indent=2))
        print(fmt, steps, report["tokens_per_sec"], report["sha256"], flush=True)


def unique_object(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate key")
    return dict(pairs)


def score(row, text):
    value = text.strip()
    if row["task"] in ("json", "sort", "slice"):
        try:
            return json.dumps(
                json.loads(value, object_pairs_hook=unique_object), sort_keys=True
            ) == json.dumps(json.loads(row["answer"]), sort_keys=True)
        except ValueError:
            return False
    return value == row["answer"]


def evaluate(eos, root, variant, cases, prefix, *, adapter=None):
    out = root / f"{prefix}eval-{variant}.json"
    command = [
        str(eos),
        "serve",
        "--moe-dir",
        str(root / "base"),
        "--moe-alias",
        "mini",
        "--warmup=false",
        "--moe-backend",
        "cuda",
        "--moe-expert-format",
        "tq3",
        "--moe-kv-format",
        "q4",
        "--listen",
        "127.0.0.1:0",
        "--max-length",
        "1024",
    ]
    if adapter is not None:
        command.extend(["--moe-needle", str(adapter)])
    elif variant != "base":
        command.extend(["--moe-needle", str(root / f"mini-{variant}.eosn")])
    server = root / f"{prefix}serve-{variant}.log"
    with server.open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=log)
    try:
        deadline = time.monotonic() + 420
        while not (
            url := re.search(
                r"HTTP listening on (http://127\.0\.0\.1:\d+)", server.read_text()
            )
        ):
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(server.read_text()[-640:])
            time.sleep(0.5)
        results = []
        for i, row in enumerate(cases):
            req = urllib.request.Request(
                url[1] + "/v1/chat/completions",
                headers={"Content-Type": "application/json"},
                data=json.dumps(
                    dict(
                        model="mini",
                        messages=row["messages"],
                        max_tokens=32,
                        temperature=0,
                    )
                ).encode(),
            )
            t = time.monotonic()
            with urllib.request.urlopen(req, timeout=120) as res:
                result = json.load(res)
            choice = result["choices"][0]
            text = choice["message"]["content"]
            results.append(
                dict(
                    index=i,
                    task=row["task"],
                    output=text,
                    finish_reason=choice["finish_reason"],
                    correct=choice["finish_reason"] == "stop" and score(row, text),
                    seconds=time.monotonic() - t,
                    tokens=result["usage"]["completion_tokens"],
                )
            )
            if len(results) % 8 == 0:
                print(
                    variant,
                    len(results),
                    "correct",
                    sum(x["correct"] for x in results),
                    flush=True,
                )
        out.write_text(json.dumps(results, indent=2))
        print(
            variant, sum(x["correct"] for x in results), "/", len(results), flush=True
        )
        return results
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def compare(eos, root, challenge=False):
    check_base(root)
    steps = checkpoint_step(root / "mini.eosckpt")
    cases = json.loads((root / "test.json").read_text())
    if cases != dataset("test"):
        raise ValueError("changed Mini holdout")
    prefix = ""
    if challenge:
        original = {r["prompt"] for r in cases + dataset("train")}
        cases = list(challenge_examples())
        if any(r["prompt"] in original for r in cases):
            raise ValueError("overlapping challenge prompts")
        random.Random(SEED).shuffle(cases)
        prefix = "challenge-"
        (root / "challenge-test.json").write_text(json.dumps(cases, indent=2))
    results = {}
    for variant in ("base", "bf16", "q4"):
        if variant != "base":
            report = json.loads((root / f"mini-{variant}.json").read_text())
            digest = hashlib.sha256(
                (root / f"mini-{variant}.eosn").read_bytes()
            ).hexdigest()
            if report["completed_steps"] != steps or report["file_sha256"] != digest:
                raise ValueError("stale or changed Mini adapter")
        rows = evaluate(eos, root, variant, cases, prefix)
        hits = [r["correct"] for r in rows]
        if variant == "base":
            before = hits
        times = [r["seconds"] for r in rows]
        results[variant] = dict(
            passed=sum(hits),
            total=len(hits),
            gained=sum(b and not a for a, b in zip(before, hits, strict=True)),
            lost=sum(a and not b for a, b in zip(before, hits, strict=True)),
            incomplete=sum(r["finish_reason"] != "stop" for r in rows),
            median_s=statistics.median(times),
            correct_per_second=sum(hits) / sum(times),
        )
    (root / f"{prefix}comparison.json").write_text(
        json.dumps(dict(base_model=BASE, steps=steps, **results), indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument("--root", type=Path, default=Path("/content/aether-mini"))
    parser.add_argument(
        "--steps",
        type=int,
        default=32,
        help="Total optimizer steps, including any already saved",
    )
    parser.add_argument(
        "--stage",
        choices=("prepare", "train", "evaluate", "challenge", "all"),
        default="all",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(exist_ok=True, parents=True)
    eos = args.eos.resolve()
    if args.stage in ("prepare", "all"):
        subprocess.run(
            [
                str(eos),
                "moe",
                "prepare",
                "--model",
                BASE,
                "--dir",
                str(root / "base"),
                "--expert-formats",
                "tq3",
                "--stream-ranges",
                "--json",
            ],
            check=True,
        )
    if args.stage in ("train", "all"):
        train(eos, root, args.steps)
    if args.stage in ("evaluate", "challenge", "all"):
        compare(eos, root, challenge=args.stage == "challenge")


if __name__ == "__main__":
    main()
