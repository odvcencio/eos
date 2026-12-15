"""Replay interleaved public requests against a Linux CPU bundle at two Go memory settings."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import time

from check_gates import rows
from evaluate_lm import requests_for
from run import digest
from time_cpu import proc_kib


def ids_for(outputs, seed):
    indices = list(range(len(outputs)))
    if len(indices) < 48 or set(outputs) != {str(i) for i in indices}:
        raise ValueError("expected at least 48 consecutive row IDs")
    longest = sorted(indices, key=lambda i: (-outputs[str(i)]["prompt_tokens"], i))[:8]
    rest = [i for i in indices if i not in longest]
    return longest + random.Random(seed).sample(rest, 40)


def workload(root, bundle, variant):
    """Select the eight longest prompts and 40 others per suite, then alternate suites."""
    chosen = {}
    base_hash = digest(bundle / "base.mll")
    adapters = {p.name: digest(p) for p in bundle.glob("*.needle")}
    for n, path in enumerate(sorted(root.glob(f"release-{variant}-*.json"))):
        name = path.stem.removeprefix(f"release-{variant}-")
        report = json.loads(path.read_bytes())
        prefix = "colab/publictasks" if name in ("classify", "imdb") else "verified"
        cases = root / prefix / "examples" / (name + ".jsonl")
        if (
            report["cases_sha256"] != digest(cases)
            or report["base_sha256"] != base_hash
            or report["needle_sha256"] != adapters
        ):
            raise ValueError(f"mismatched model or cases for {name}")
        responses = report["outputs"]["auto"]
        requests = requests_for(rows(cases), [], False)
        if len(responses) != len(requests):
            raise ValueError(f"incomplete responses for {name}")
        chosen[name] = [(requests[i][2], responses[str(i)]) for i in ids_for(responses, 8027 + n)]
    if len(chosen) != 12:
        raise ValueError("expected the twelve CPU suites from EOS-Evidence.zip")
    return [suite[i] for i in range(48) for suite in chosen.values()]


FIELDS = ("answer", "active", "generated_tokens", "stop_reason", "prompt_tokens")


def prove(replies, expected):
    if len(replies) != len(expected) or not replies:
        raise ValueError("missing replies")
    out = hashlib.sha256()
    for i, (answer, ref) in enumerate(zip(replies, expected, strict=True)):
        fields = {k: answer[k] for k in FIELDS}
        if fields != {k: ref[k] for k in FIELDS}:
            raise ValueError(f"mismatch at index {i}")
        out.update(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode() + b"\n")
    return {
        "sha256": out.hexdigest(),
        "n": len(replies),
        "generated_tokens": sum(row["generated_tokens"] for row in replies),
        "max_prompt_tokens": max(row["prompt_tokens"] for row in replies),
    }


def run_one(cli, bundle, requests, limit):
    env = {**os.environ, "GOMAXPROCS": "1", "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    env.pop("GOMEMLIMIT", None)
    if limit:
        env["GOMEMLIMIT"] = f"{limit}MiB"
    args = [cli.resolve(), "ask", "--bundle", bundle, "--jsonl"]
    replies, times, rss = [], [], []
    started = time.monotonic()
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        try:
            for i, request in enumerate(requests):
                message = json.dumps(request).encode() + b"\n"
                before = time.monotonic() if i else started
                proc.stdin.write(message)
                proc.stdin.flush()
                line = proc.stdout.readline()
                times.append(1000 * (time.monotonic() - before))
                if not line:
                    raise ValueError(f"missing reply at index {i}")
                replies.append(json.loads(line))
                rss.append(proc_kib(proc.pid, "VmRSS"))
            peak = proc_kib(proc.pid, "VmHWM")
            tail, _ = proc.communicate(timeout=10)
            if tail or proc.returncode:
                raise ValueError("unexpected trailing output or process failure")
        finally:
            if proc.poll() is None:
                proc.kill()
    warm = sorted(times[1:])
    return replies, {
        "limit": env.get("GOMEMLIMIT", "default"),
        "cold_first_ms": round(times[0], 3),
        "warm_p50_ms": round(statistics.median(warm), 3),
        "warm_p95_ms": round(warm[math.ceil(0.95 * len(warm)) - 1], 3),
        "peak_kib": peak,
        "median_rss_kib": statistics.median(rss),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True, type=Path)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--evidence", required=True, type=Path)
    ap.add_argument("--variant", choices=["seven", "ten"], default="seven")
    ap.add_argument("--mib", type=int, default=48)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.mib <= 0 or args.out.exists():
        ap.error("use a positive limit and a fresh output path")
    pairs = workload(args.evidence, args.bundle, args.variant)
    requests, reference = zip(*pairs)
    report = {
        "cli_sha256": digest(args.cli),
        "base_sha256": digest(args.bundle / "base.mll"),
        "measurements": [],
    }
    for limit in (None, args.mib):
        replies, timing = run_one(args.cli, args.bundle, requests, limit)
        result = {**timing, **prove(replies, reference)}
        report["measurements"].append(result)
        print(result, flush=True)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
