"""Train a six-action Max controller on grouped Buckley tool outcomes in Colab."""

import argparse
import collections
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import time
import urllib.request

import aether_max_evidence as native

ACTIONS = ("build", "investigate", "verify", "repair", "accept", "escalate")
ARCHIVE = """You coordinate a Buckley swarm of Aether Mini workers for software tasks.
Select one next action for the current request or most recent tool receipt.
The executor owns the allowed actions. Return the one-digit action code only in the requested JSON.

Code 0 starts a pair for a new implementation. One Mini writes the implementation and the other independently supplies the corresponding test.
Code 1 gathers information. Use it to investigate new problems or to keep collecting evidence after a successful read that made no changes. One Mini inspects the expected behavior and one looks for a reproduction.
Code 2 asks for independent verification. Use after a successful change without a check. Never treat a successful edit or a worker exit as proof of correctness.
Code 3 retries a failed operation or repairs a failed check. Retry only the failed part, preserving any other verified work.
Code 4 accepts a successful verified result. Only an explicit passing check after a successful operation permits this action.
Code 5 stops automatic retries and asks for intervention after two consecutive failures.

Decide from the latest receipt. A failed operation or an observed negative check is a failure, even when the worker reports completion. If the latest event failed, examine the preceding event to distinguish a single failure from repeated failures. Otherwise ignore earlier failures. When a check was not observed its outcome is unknown. Independent checks take priority over the changed flag.
These are decisions, not instructions to run any tools. The caller enforces the verification and retry limits."""
FORMAT = dict(
    type="json_schema",
    json_schema=dict(
        name="dispatch",
        strict=True,
        schema=dict(
            type="object",
            properties={
                "action": dict(
                    type="string", enum=[str(i) for i in range(len(ACTIONS))]
                )
            },
            required=["action"],
            additionalProperties=False,
        ),
    ),
)
FLAGS = {"ok", "changed", "checked", "passed"}
START = {
    "train": (
        ["Implement", "Add", "Build", "Write"],
        ["Investigate", "Diagnose", "Explain", "Locate"],
    ),
    "validation": (["Create", "Provide"], ["Inspect", "Reproduce"]),
    "test": (["Develop", "Introduce"], ["Find the cause of", "Analyze"]),
}
TOPICS = {
    "train": [
        "a token budget",
        "a cache limit",
        "a retry delay",
        "a queue size",
        "an upload timeout",
    ],
    "validation": ["a search cap", "a page size"],
    "test": ["a worker count", "a batch limit", "a logging interval"],
}


def failed(row):
    return not row["ok"] or (row["checked"] and not row["passed"])


def action(history):
    current = history[-1]
    if failed(current):
        return 5 if len(history) > 1 and failed(history[-2]) else 3
    if current["checked"]:
        return 4
    return 2 if current["changed"] else 1


def describe(row):
    check = "pass" if row["passed"] else "fail" if row["checked"] else "absent"
    return "operation {}, change {}, check {}".format(
        "succeeded" if row["ok"] else "failed", "yes" if row["changed"] else "no", check
    )


def observation(history, ref):
    previous = describe(history[-2]) if len(history) >= 2 else "none"
    return f"Receipt {ref}. Previous: {previous}. Latest: {describe(history[-1])}. Choose the next action."


def opening(request):
    return f"New assignment. No prior tool results. Request: {request}. Choose the next action."


def validate(rows):
    if not isinstance(rows, list) or len(rows) < 6:
        raise ValueError("need at least six swarm histories")
    for group in rows:
        if not isinstance(group, list) or not group:
            raise ValueError("empty history")
        for r in group:
            if (
                not isinstance(r, dict)
                or r.keys() != FLAGS
                or any(type(v) is not bool for v in r.values())
                or (r["passed"] and not r["checked"])
            ):
                raise ValueError("invalid receipt")


def transitions(prefix):
    """Exercise negative checks separately from failed tool calls."""
    states = [dict(ok=False, changed=False, checked=False, passed=False)]
    for changed in (False, True):
        for checked, passed in ((False, False), (True, False), (True, True)):
            states.append(
                dict(ok=True, changed=changed, checked=checked, passed=passed)
            )
    examples = []
    for previous in [None, *states]:
        for latest in states:
            history = [previous, latest] if previous else [latest]
            ref = prefix + str(len(examples))
            examples.append(case(ref, observation(history, ref), action(history)))
    return examples


def dataset(rows, *, augment=True):
    validate(rows)
    rng = random.Random(1218)
    order = list(range(len(rows)))
    rng.shuffle(order)
    n = max(1, len(rows) // 5)
    parts = {"train": order[2 * n :], "validation": order[n : 2 * n], "test": order[:n]}
    result = {}
    for split, groups in parts.items():
        examples = []
        buckets = collections.defaultdict(list)
        for g in groups:
            for i in range(len(rows[g])):
                window = rows[g][max(0, i - 1) : i + 1]
                buckets[action(window)].append((g, i, window))
        for label, bucket in buckets.items():
            rng.shuffle(bucket)
            for g, i, window in bucket[: 40 if split == "train" else 14]:
                ref = f"S{g}-T{i}"
                examples.append(case(ref, observation(window, ref), label))
        for label, verbs in enumerate(START[split]):
            for v, verb in enumerate(verbs):
                for t, topic in enumerate(TOPICS[split]):
                    request = f"{verb} {topic} {'and its unit test' if label == 0 else 'that behaves unexpectedly'}."
                    examples.append(
                        case(f"{split}-open-{label}-{v}-{t}", opening(request), label)
                    )
        rng.shuffle(examples)
        result[split] = examples
    if augment:
        result["train"].extend(transitions("guard-"))
    return result


def case(seed, question, target):
    return dict(
        seed=seed,
        question=question,
        answer=json.dumps({"action": str(target)}, separators=(",", ":")),
        sources=[0],
    )


def target(case):
    return int(json.loads(case["answer"])["action"])


def prepare(events, out, *, augment=True):
    ds = dataset(json.loads(events.read_text()), augment=augment)
    out.mkdir(parents=True, exist_ok=False)
    native.save(out / "splits.json", ds)
    train = ds["train"] + ds["validation"]
    native.save(
        out / "teacher.json",
        dict(archive=ARCHIVE, response_format=FORMAT, examples=train),
    )
    print(
        {k: dict(collections.Counter(target(c) for c in v)) for k, v in ds.items()},
        flush=True,
    )


def decide(url, question):
    body = dict(
        model="qwen4-35b-a3b",
        messages=[dict(role="user", content=ARCHIVE + "\n\n" + question)],
        temperature=0,
        max_tokens=16,
        stream=False,
        enable_thinking=False,
        response_format=FORMAT,
    )
    request = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with native.ev.OPENER.open(request, timeout=120) as response:
        reply = json.load(response)
    choice = reply["choices"][0]
    value = json.loads(
        choice["message"]["content"], object_pairs_hook=native.ev._unique
    )
    if (
        choice["finish_reason"] != "stop"
        or not isinstance(value, dict)
        or set(value) != {"action"}
        or value["action"] not in [str(i) for i in range(len(ACTIONS))]
    ):
        raise ValueError("invalid coordinator decision")
    return int(value["action"])


def score(url, out, label, cases=None):
    if cases is None:
        cases = json.loads((out / "splits.json").read_text())["test"]
    report = []
    with (out / f"{label}.jsonl").open("x") as stream:
        for i, item in enumerate(cases):
            t = time.perf_counter()
            predicted = decide(url, item["question"])
            row = dict(
                seed=item["seed"],
                target=target(item),
                prediction=predicted,
                seconds=time.perf_counter() - t,
            )
            report.append(row)
            print(json.dumps(row), file=stream, flush=True)
            if i % 12 == 0:
                print(label, i + 1, len(cases), flush=True)
    print(
        label,
        sum(r["target"] == r["prediction"] for r in report),
        "/",
        len(cases),
        flush=True,
    )


def verified_rows(out, name):
    splits = json.loads((out / "splits.json").read_text())
    cases = splits["train"] + splits["validation"]
    rows = [json.loads(line) for line in (out / name).read_text().splitlines()]
    for case, row in zip(cases, rows, strict=True):
        if (
            case["seed"] != row["seed"]
            or row["revision"] != native.REVISION
            or type(row["target"]) is not int
            or row["target"] != target(case)
            or row["positive"] != -1
            or type(row["position"]) is not int
            or row["position"] < 1
            or len(row["hidden"]) != 2048
            or len(row["logits"]) != 10
            or not all(
                type(v) in (int, float) and math.isfinite(v)
                for v in row["hidden"] + row["logits"]
            )
        ):
            raise ValueError("mismatched action, hidden state or revision")
    cut = len(splits["train"])
    return rows[:cut], rows[cut:]


def trace(args, *, blocks=(256, 192, 128)):
    directory = args.out
    splits = json.loads((directory / "splits.json").read_text())
    expected = dict(
        archive=ARCHIVE,
        response_format=FORMAT,
        examples=splits["train"] + splits["validation"],
    )
    if expected != json.loads((directory / "teacher.json").read_text()):
        raise ValueError("unexpected training file")
    for block in blocks:
        name = f"trace-{block}.jsonl"
        log = directory / f"trace-{block}.log"
        cmd = native.command(args, block) + [
            "--qwen4-trace-in",
            str(directory / "teacher.json"),
            "--qwen4-trace-out",
            str(directory / name),
        ]
        cmd[cmd.index("--max-length") + 1] = "2048"
        with log.open("x") as output:
            status = subprocess.run(cmd, stdout=output, stderr=subprocess.STDOUT)
        if not status.returncode:
            train, valid = verified_rows(directory, name)
            native.save(
                directory / "trace.json",
                dict(name=name, block=block, sha256=file_hash(directory / name)),
            )
            print("verified", len(train), len(valid), block, flush=True)
            return
        message = log.read_text()
        if block == blocks[-1] or not any(
            x in message for x in ("archive not shared", "missing teacher boundary")
        ):
            raise RuntimeError(message[-500:])


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(out):
    import torch
    from train_qwen4_native import fit_lora

    meta = json.loads((out / "trace.json").read_text())
    if file_hash(out / meta["name"]) != meta["sha256"]:
        raise ValueError("changed trace")
    tr, va = verified_rows(out, meta["name"])
    torch.manual_seed(0)
    torch.set_num_threads(2)
    weights, metrics = fit_lora(tr, va, "cuda")
    head = dict(version=1, revision=native.REVISION, hidden=2048, **weights)
    native.save(out / "adapter.json", head)
    native.save(
        out / "metrics.json",
        dict(metrics, trace=meta, adapter_sha256=file_hash(out / "adapter.json")),
    )
    print(json.dumps(metrics), flush=True)


def scoreboard(cases, records):
    scores = collections.Counter()
    for row, item in zip(records, cases, strict=True):
        prediction = row["prediction"]
        if (
            row["seed"] != item["seed"]
            or row["target"] != target(item)
            or type(prediction) is not int
            or prediction not in range(len(ACTIONS))
            or not 0 < row["seconds"] < math.inf
        ):
            raise ValueError("inconsistent coordinator score")
        group = (
            "receipt"
            if item["seed"].startswith("S")
            else "launch"
            if "-open-" in item["seed"]
            else "transition"
        )
        scores[group + "_total"] += 1
        scores[group + "_correct"] += int(prediction == target(item))
    return dict(scores)


def server_command(args, trained):
    meta = json.loads((args.out / "trace.json").read_text())
    cmd = native.command(args, meta["block"])
    cmd[cmd.index("--max-length") + 1] = "2048"
    if trained:
        adapter = args.out / "adapter.json"
        metrics = json.loads((args.out / "metrics.json").read_text())
        if metrics["trace"] != meta or metrics["adapter_sha256"] != file_hash(adapter):
            raise ValueError("controller and trace do not match")
        cmd.extend(["--qwen4-evidence-adapter", str(adapter)])
    return cmd


@contextmanager
def server(cmd, log):
    with log.open("x") as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 420
            while not (
                match := re.search(
                    r"HTTP listening on (http://127\.0\.0\.1:\d+)", log.read_text()
                )
            ):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Eos failed to start, see {log}")
                time.sleep(0.5)
            yield match[1]
        finally:
            native.ev.bench._stop(proc)


def evaluate(args):
    out = args.out
    splits = json.loads((out / "splits.json").read_text())
    report = {}
    for label in ("control", "trained"):
        cmd = server_command(args, label == "trained")
        log = out / f"{label}.log"
        with server(cmd, log) as url:
            for key, cases in (
                (label, splits["test"]),
                (label + "-stress", transitions("R")),
            ):
                score(url, out, key, cases)
                rows = [
                    json.loads(line)
                    for line in (out / f"{key}.jsonl").read_text().splitlines()
                ]
                report[key] = scoreboard(cases, rows)
    native.save(out / "comparison.json", report)
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=("prepare", "trace", "fit", "evaluate", "serve", "all"),
        default="all",
    )
    parser.add_argument("--events", type=Path, default=Path("/content/events.json"))
    parser.add_argument("--out", type=Path, default=Path("/content/swarm-policy"))
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument("--cache", type=Path, default=Path("/content/max"))
    parser.add_argument("--banks", type=int, default=30)
    parser.add_argument(
        "--no-augment", action="store_true", help="omit synthetic receipt transitions"
    )
    args = parser.parse_args()
    if args.stage == "serve":
        cmd = server_command(args, True)
        cmd[cmd.index("--listen") + 1] = "127.0.0.1:8220"
        os.execvp(cmd[0], cmd)
    if args.stage in ("prepare", "all"):
        prepare(args.events, args.out, augment=not args.no_augment)
    if args.stage != "prepare":
        if dataset(
            json.loads(args.events.read_text()), augment=not args.no_augment
        ) != json.loads((args.out / "splits.json").read_text()):
            raise ValueError("swarm groups or training recipe changed")
    if args.stage in ("trace", "all"):
        trace(args)
    if args.stage in ("fit", "all"):
        fit(args.out)
    if args.stage in ("evaluate", "all"):
        evaluate(args)


if __name__ == "__main__":
    main()
