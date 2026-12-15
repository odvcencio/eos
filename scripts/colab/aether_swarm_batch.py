"""Run bounded batches of independent, verified settings through a Max-led Mini pair."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import time

import aether_swarm as policy
import aether_swarm_run as team
from aether_worker_check import valid, valid_job

WIDTH = 4


def validate_jobs(jobs, count):
    if not 1 <= len(jobs) <= WIDTH:
        raise ValueError("expected one to four jobs per group")
    for name, value in jobs:
        if not valid_job(name, value) or (count and not value):
            raise ValueError("invalid worker assignment")
    if len(set(name for name, _ in jobs)) != len(jobs):
        raise ValueError("one assignment per name in a group")


def prompt(role, jobs, count, retry=False):
    validate_jobs(jobs, count)
    if role not in team.ROLES:
        raise ValueError("unexpected role")
    pairs = ", ".join(f"{name} {value - int(count)}" for name, value in jobs)
    kind = (
        "assignment (=)" if role == "pine" else "assert statement (assert ... == ...)"
    )
    instruction = (
        "Each number is the last zero-based index. Use its value plus one."
        if count
        else "Use each given number."
    )
    prefix = "Correct the format and values. " if retry else ""
    return f"{prefix}Python only. Write one {kind} per name, in order. {instruction} Integer literals only. No markdown.\n{pairs}"


def opening(jobs, count):
    names = ", ".join(name for name, _ in jobs)
    return policy.opening(
        f"Implement {'array sizes' if count else 'settings'} for {names} and their unit tests."
    )


def receipt(history):
    # Only the current and preceding check influence the next action. Worker
    # text, job identifiers, customer names and target values never enter it.
    prev = "none" if len(history) == 1 else ("passed" if history[-2] else "failed")
    latest = "passed" if history[-1] else "failed"
    return f"Previous check: {prev}. Latest: edit succeeded, check {latest}. Choose the next action."


def lines(text, n):
    if not isinstance(text, str) or not text.isascii() or len(text) > 257 * n:
        return [""] * n
    parts = text.strip().splitlines()
    return parts if len(parts) == n else [""] * n


def batch(jobs, count, decide, dispatch):
    validate_jobs(jobs, count)
    first = decide(opening(jobs, count))
    result = [
        dict(
            name=name,
            value=value,
            count=count,
            actions=[policy.ACTIONS[first]],
            rounds=[],
            accepted=False,
        )
        for name, value in jobs
    ]
    if first != 0:
        return result
    pending = {role: list(range(len(jobs))) for role in team.ROLES}
    for turn in range(2):
        requests = {
            role: prompt(role, [jobs[i] for i in indices], count, turn > 0)
            for role, indices in pending.items()
        }
        responses = dispatch(requests)
        if responses.keys() != requests.keys():
            raise ValueError("missing or extra Mini response")
        answers = {}
        for role, indices in pending.items():
            for i, text in zip(
                indices, lines(responses[role], len(indices)), strict=True
            ):
                answers.setdefault(i, {})[role] = text
        pending = {}
        # Deterministic Max requests with the same verification history can
        # share a decision within this round. Never reuse an answer or a check.
        decisions = {}
        for i, answer in answers.items():
            job = result[i]
            passed = {r: valid(r, s, *jobs[i]) for r, s in answer.items()}
            job["rounds"].append(dict(answers=answer, passed=passed))
            history = [all(entry["passed"].values()) for entry in job["rounds"]]
            question = receipt(history)
            if question not in decisions:
                decisions[question] = decide(question)
            action = decisions[question]
            job["actions"].append(policy.ACTIONS[action])
            if history[-1]:
                job["accepted"] = action == 4
            elif action == 3 and not turn:
                for role, ok in passed.items():
                    if not ok:
                        pending.setdefault(role, []).append(i)
        if not pending:
            break
    return result


# One warm-up request and a fixed workload shared by every serving mode.
# The worker training vocabulary is disjoint from these identifiers.
BENCHMARK = (
    (
        False,
        (
            ("fanout", 3),
            ("batch_limit", 64),
            ("file_cap", 19),
            ("chunk_bytes", 512),
            ("max_clients", 24),
            ("thread_pool", 12),
            ("lines", 127),
            ("rows_per_page", 50),
            ("max_depth", 9),
            ("event_limit", 310),
            ("wait_ms", 45),
            ("poll_interval", 200),
        ),
    ),
    (
        True,
        (
            ("slots", 17),
            ("decoder_rows", 8),
            ("pixels", 101),
            ("packet_size", 32),
            ("num_shards", 257),
            ("frame_count", 43),
            ("n_channels", 16),
            ("block_size", 200),
            ("cells", 13),
            ("vector_length", 64),
            ("sample_slots", 71),
            ("window", 512),
        ),
    ),
)


def measured(jobs, count, serial, buckley):
    decisions = []
    calls = []

    def decide(question):
        start = time.monotonic()
        selected = policy.decide(team.MAX, question)
        decisions.append(
            dict(action=policy.ACTIONS[selected], seconds=time.monotonic() - start)
        )
        return selected

    def dispatch(requests):
        usage = []
        start = time.monotonic()
        answers = team.launch(buckley, requests, usage=usage)
        calls.append(dict(usage=usage, seconds=time.monotonic() - start))
        return answers

    start = time.monotonic()
    if serial:
        if len(jobs) != 1:
            raise ValueError("serial mode accepts one job at a time")
        rows = [team.coordinate(*jobs[0], decide, dispatch, count=count)]
    else:
        rows = batch(jobs, count, decide, dispatch)
    return dict(
        jobs=rows, decisions=decisions, calls=calls, seconds=time.monotonic() - start
    )


def summarize(groups, elapsed):
    jobs = [job for group in groups for job in group["jobs"]]
    if not jobs or not 0 < elapsed < math.inf:
        raise ValueError("empty or invalid benchmark")
    for job in jobs:
        if (
            not job["actions"]
            or len(job["rounds"]) > 2
            or len(job["actions"]) != 1 + len(job["rounds"])
        ):
            raise ValueError("invalid coordinator history")
        pending = set(team.ROLES)
        for i, turn in enumerate(job["rounds"]):
            if (
                set(turn["answers"]) != pending
                or not pending
                or job["actions"][i] != ("repair" if i else "build")
            ):
                raise ValueError("unexpected worker or retry")
            checks = {
                r: valid(r, text, job["name"], job["value"])
                for r, text in turn["answers"].items()
            }
            if checks != turn["passed"]:
                raise ValueError("inconsistent job verification")
            pending = {r for r, ok in checks.items() if not ok}
        if job["accepted"] is not (not pending and job["actions"][-1] == "accept"):
            raise ValueError("inconsistent acceptance")
    decisions = [d for group in groups for d in group["decisions"]]
    calls = [c for group in groups for c in group["calls"]]
    workers = [w for c in calls for w in c["usage"]]
    accepted = sum(j["accepted"] for j in jobs)
    return dict(
        total=len(jobs),
        accepted=accepted,
        first=sum(j["accepted"] and len(j["rounds"]) == 1 for j in jobs),
        escalated=sum(j["actions"][-1] == "escalate" for j in jobs),
        seconds=elapsed,
        verified_per_minute=60 * accepted / elapsed,
        decisions=len(decisions),
        decision_seconds=sum(d["seconds"] for d in decisions),
        workers=len(workers),
        swarm_seconds=sum(c["seconds"] for c in calls),
        prompt_tokens=sum(w["prompt"] for w in workers),
        output_tokens=sum(w["generated"] for w in workers),
        estimated=any(w["estimated"] for w in workers),
    )


def run_suite(size, work, buckley, stream):
    groups = []
    start = time.monotonic()
    for count, jobs in work:
        for i in range(0, len(jobs), size):
            part = measured(jobs[i : i + size], count, size == 1, buckley)
            groups.append(part)
            print(json.dumps(dict(size=size, **part)), file=stream, flush=True)
            print(
                size,
                len(groups),
                [j["accepted"] for j in part["jobs"]],
                round(part["seconds"], 2),
                flush=True,
            )
    report = summarize(groups, time.monotonic() - start)
    print(json.dumps(dict(size=size, summary=report)), file=stream, flush=True)
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--buckley", type=Path, default=Path("/content/buckley"))
    parser.add_argument(
        "--start",
        action="store_true",
        help="load the Max and Mini servers for this run",
    )
    parser.add_argument("--pair", type=Path, default=Path("/content/continued"))
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("/content/max"))
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument("--banks", type=int, default=30)
    parser.add_argument(
        "--size",
        action="append",
        type=int,
        choices=range(1, WIDTH + 1),
        help="1 uses the original serial runner",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--benchmark", action="store_true")
    mode.add_argument("--job", nargs=2, action="append", metavar=("NAME", "INTEGER"))
    parser.add_argument(
        "--count",
        action="store_true",
        help="give each worker the last index instead of the size",
    )
    args = parser.parse_args()
    args.worker = args.worker or args.pair / "worker-mini"
    args.policy = args.policy or args.pair / "guarded"
    sizes = args.size or [WIDTH]
    if (
        len(sizes) != len(set(sizes))
        or (args.job and len(sizes) > 1)
        or (args.benchmark and args.count)
    ):
        parser.error("select one size for jobs or distinct sizes for the benchmark")
    work = (
        BENCHMARK
        if args.benchmark
        else [(args.count, [(name, int(value)) for name, value in args.job])]
    )
    for size in sizes:
        for count, jobs in work:
            for i in range(0, len(jobs), size):
                validate_jobs(jobs[i : i + size], count)
    with args.out.open("x") as log, ExitStack() as stack:
        if args.start:
            team.start_servers(stack, args)
        if args.benchmark:
            warm = measured([("boot_count", 7)], False, True, args.buckley)
            print(json.dumps(dict(warmup=warm)), file=log, flush=True)
        for size in sizes:
            scores = run_suite(size, work, args.buckley, log)
            if args.job and scores["accepted"] != scores["total"]:
                raise SystemExit("one or more jobs did not pass")


if __name__ == "__main__":
    main()
