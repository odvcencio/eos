"""Measure a packaged CPU decoder on Linux or macOS with one resident process and one worker."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import subprocess
import time

QUERIES = [
    ("geography", {"question": "What's the capital of France?"}),
    ("elements", {"question": "What is the chemical symbol for magnesium?"}),
    ("ordering", {"question": "Which is greatest: 2, 12, 34, 27?"}),
    ("mixed", {"question": "What is the capital of Japan? What is the chemical symbol for gold?"}),
    ("calendar", {"question": "What weekday is six days before Friday?"}),
    (
        "reading",
        {
            "question": "Where did Elara leave the key?",
            "context": "Elara left the key in the red drawer. Tovan left a key in the blue basket.",
        },
    ),
]


def proc_kib(pid, name):
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith(name + ":"):
            return int(line.split()[1])
    raise RuntimeError("requires Linux procfs")


def benchmark(cli, bundle, repeats):
    environment = {**os.environ, "GOMAXPROCS": "1", "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": ""}
    args = [str(cli.resolve()), "ask", "--bundle", str(bundle)]
    started = time.perf_counter()
    cold = subprocess.check_output(
        args + ["--question", QUERIES[0][1]["question"], "--json"], env=environment
    )
    launch_ms = 1000 * (time.perf_counter() - started)
    cold = json.loads(cold)
    by_group = {}
    rss = []
    requests = [
        (key, q) for key, q in QUERIES if key != "calendar" or (bundle / "calendar.needle").exists()
    ]
    if all((bundle / f"{name}.needle").is_file() for name in ["news", "review"]):
        news = "The team scored three goals and won the soccer tournament on Sunday."
        review = "I loved this movie. The songs were wonderful."
        requests += [
            (
                "news",
                {
                    "question": "Classify this news item. News topic: world, sports, business or technology. Give one label.",
                    "context": news,
                },
            ),
            (
                "review",
                {
                    "question": "Classify this review. Review sentiment: negative or positive. Give one label.",
                    "context": review,
                },
            ),
            (
                "pair",
                {
                    "question": "Classify both texts in order. News topic: world, sports, business or technology. Review sentiment: negative or positive. Separate the labels with |.",
                    "context": "Article: " + news + "\nReview: " + review,
                },
            ),
        ]
    with subprocess.Popen(
        args + ["--jsonl"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=environment,
        text=True,
        encoding="utf8",
    ) as proc:
        for iteration in range(1 + repeats):
            for name, req in requests:
                t = time.perf_counter()
                print(json.dumps(req), file=proc.stdin, flush=True)
                result = json.loads(proc.stdout.readline())
                wall_ms = 1000 * (time.perf_counter() - t)
                if result["stop_reason"] != "eos_token":
                    raise ValueError(f"{name} stopped with {result['stop_reason']}")
                if iteration == 0:
                    by_group[name] = {
                        "output": {k: v for k, v in result.items() if k != "elapsed_ms"},
                        "latency_ms": [],
                    }
                    if name == requests[0][0] and cold["answer"] != result["answer"]:
                        raise ValueError("cold/warm mismatch")
                else:
                    fixed = by_group[name]["output"]
                    if any(result[k] != v for k, v in fixed.items()):
                        raise ValueError("inconsistent results in streaming mode")
                    by_group[name]["latency_ms"].append(wall_ms)
                if platform.system() == "Linux":
                    rss.append(proc_kib(proc.pid, "VmRSS"))
        peak_kib = proc_kib(proc.pid, "VmHWM") if rss else None
        proc.stdin.close()
        if proc.wait(timeout=15):
            raise RuntimeError("decoder failed")
    if platform.system() == "Darwin":
        peak_kib = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // 1024
    for stats in by_group.values():
        values = sorted(stats.pop("latency_ms"))
        stats.update(
            median_ms=round(statistics.median(values), 3),
            p95_ms=round(values[math.ceil(repeats * 0.95) - 1], 3),
        )
    sizes = {p.name: p.stat().st_size for p in bundle.iterdir() if p.suffix in (".mll", ".needle")}
    return {
        "system": platform.system(),
        "cpu": platform.machine(),
        "gomaxprocs": 1,
        "repeats": repeats,
        "files": sizes,
        "cli_bytes": cli.stat().st_size,
        "cli_sha256": hashlib.sha256(cli.read_bytes()).hexdigest(),
        "pack_bytes": sum(sizes.values()),
        "peak_kib": peak_kib,
        "median_rss_kib": statistics.median(rss) if rss else None,
        "cold_first_question_ms": round(launch_ms, 3),
        "groups": by_group,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", type=Path, required=True)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=12)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.repeats < 1:
        ap.error("need at least one repeat")
    report = benchmark(args.cli, args.bundle, args.repeats)
    args.out.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(
        report["pack_bytes"],
        report["peak_kib"],
        report["cold_first_question_ms"],
        {k: (v["output"]["answer"], v["median_ms"]) for k, v in report["groups"].items()},
    )
