"""Compare Aether Max serving settings with synthetic streaming completions.

python aether_max_speed.py --eos /content/eos --cache /content/max \
    --out /content/max-speed --arms base,fork,fp16,dflash,batch4 --dflash /content/dflash

End-to-end throughput includes the prompt and HTTP overhead. Decode throughput
uses the server's completion count minus one over the interval between the first
and last visible SSE chunks. Buffered tokens can make this an approximation.
The batch rate uses wall time across simultaneous requests. No generated
text is executed. Run in a fresh output directory to preserve previous logs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import threading
import time
from urllib.request import Request, urlopen

WIDTHS = {"batch2": 2, "batch4": 4, "batch8": 8, "batch16": 16}
ARMS = ("base", "fork", "fp16", "dflash", *WIDTHS)
FORK = "EOS_RECURRENT_MOE_GRAPH_FORK"
PROMPTS = {
    "python": ('from collections import deque\n\ndef shortest_path(graph, source, target):\n'
               '    """Return the shortest path as a list, or [] if no path exists."""\n'
               '    queue = deque([(source, [source])])\n'),
    "go": ('package main\n\nimport "sort"\n\n// MergeIntervals merges overlapping closed integer intervals.\n'
           'func MergeIntervals(ranges [][2]int) [][2]int {\n'),
    "explain": ("A practical guide to growing tomatoes on a small balcony\n\n"
                "1. Choosing a container\n\nThe first thing to consider is"),
    "story": ("Chapter One\n\nAt noon the lighthouse keeper found a small wooden box on the stairs. "
              "Inside was a handwritten map of an island she had never seen before. She"),
    "rust": "/// Partition the input into runs of identical bytes.\nfn runs(bytes: &[u8]) -> Vec<(u8, usize)> {\n",
    "sql": "-- For each team, find the last three completed jobs, ordered by finish time.\n"
           "-- jobs(id, team_id, status, finished_at)\nWITH ranked_jobs AS (\n",
    "test": "import unittest\n\nfrom dates import next_business_day\n\nclass WeekendTests(unittest.TestCase):\n",
    "debug": "The log shows periodic HTTP 503 responses every five minutes. To isolate the cause, I would first",
    "guide": "A field guide to the constellations visible in winter from the northern hemisphere\n\n1.",
    "recipe": "A simple lentil soup for four people, with instructions for freezing leftovers\n\nIngredients\n",
    "math": "Why does the sum of the first n odd numbers equal n squared? A geometric explanation starts with",
    "travel": "A two-day walking itinerary in Kyoto for people who enjoy quiet gardens and small museums\n\nDay one",
    "letter": "Dear volunteers,\n\nThank you for helping to organize the neighborhood book exchange. This Saturday",
    "outline": "Lesson plan for a one-hour introduction to making pottery by hand\n\nLearning objectives\n",
    "music": "A short history of syncopation in jazz piano\n\nThe left hand",
    "design": "Design notes for a distributed task queue with retries and idempotent workers\n\nRequirements\n",
}


def command(args, arm):
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    cmd = [str(args.eos), "serve", "--listen", "127.0.0.1:0", "--warmup=false",
           "--qwen4-cache", str(args.cache), "--lm-backend", "cuda",
           "--qwen4-expert-format", "tq3", "--qwen4-expert-storage", "gpu",
           "--qwen4-profile", "resident", "--qwen4-tq3-norm-bytes", "1",
           "--qwen4-expert-uva-layers", "0", "--qwen4-expert-uva-banks", "0",
           "--qwen4-shared-format", "bf16", "--qwen4-fp16-state", "all",
           "--qwen4-kv-format", "fp16" if arm == "fp16" else "q4",
           "--qwen4-max-batch", str(WIDTHS.get(arm, 1)),
           "--qwen4-prefill-block", "256", "--max-length", "1024"]
    if arm == "dflash":
        if not args.dflash:
            raise ValueError("dflash requires --dflash")
        cmd += ["--qwen4-dflash-dir", str(args.dflash), "--qwen4-dflash-format", "bf16",
                "--qwen4-dflash-block", "8", "--qwen4-dflash-adaptive", "false",
                "--qwen4-dflash-tree", "off", "--qwen4-dflash-prompt-lookup=false"]
    return cmd


def gpu_mib():
    """Optional whole-device samples, ordered by GPU index. These are not peak values."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=3)
        return [int(n) for n in out.splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def read_stream(lines, start, clock=time.perf_counter):
    parts = []
    first = last = usage = finish = None
    for line in lines:
        if not line.startswith(b"data:"):
            continue
        item = line[5:].strip()
        if item == b"[DONE]":
            end = clock()
            break
        event = json.loads(item)
        if "error" in event:
            raise RuntimeError(str(event["error"]))
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            if choice.get("text"):
                last = clock()
                if first is None:
                    first = last
                parts.append(choice["text"])
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    else:
        raise ValueError("incomplete SSE response")
    if first is None or not usage or not finish or usage.get("completion_tokens", 0) < 1:
        raise ValueError("missing text, usage or finish reason")
    n = usage["completion_tokens"]
    return dict(text="".join(parts), finish=finish, prompt_tokens=usage["prompt_tokens"],
                completion_tokens=n, visible_chunks=len(parts), start=start, first=first,
                last=last, end=end, ttft_ms=(first-start)*1000, elapsed_ms=(end-start)*1000,
                e2e_tps=n/(end-start), decode_tps=(n-1)/(last-first) if n > 1 and last > first else None)


def complete(url, model, task, tokens, batch, gate):
    payload = dict(model=model, prompt=PROMPTS[task], stream=True, temperature=0, seed=42,
                   max_tokens=tokens)
    req = Request(url + "/v1/completions", json.dumps(payload).encode(),
                  {"Content-Type": "application/json"})
    gate.wait(timeout=10)
    start = time.perf_counter()
    with urlopen(req, timeout=90) as response:
        if int(response.headers.get("X-Eos-Max-Batch", "1")) != batch:
            raise ValueError("unexpected batch limit")
        row = read_stream(response, start)
    return dict(task=task, **row)


def summarize(rows):
    """Group synchronized requests into waves, excluding gaps between waves."""
    waves = {}
    for row in rows:
        waves.setdefault(row["wave"], []).append(row)
    def elapsed(start, end):
        return sum(max(r[end] for r in wave) - min(r[start] for r in wave)
                   for wave in waves.values())
    wall = elapsed("start", "end")
    decode = elapsed("first", "last")
    total = sum(r["completion_tokens"] for r in rows)
    durations = sorted(r["elapsed_ms"] for r in rows)
    valid = all(r["decode_tps"] is not None for r in rows)
    return dict(requests=len(rows), tokens=total, wall_s=wall, e2e_tps=total/wall,
                decode_tps=(total-len(rows))/decode if valid and decode > 0 else None,
                median_client_decode_tps=statistics.median(r["decode_tps"] for r in rows) if valid else None,
                median_ttft_ms=statistics.median(r["ttft_ms"] for r in rows),
                median_ms=statistics.median(durations),
                p95_ms=durations[math.ceil(len(rows)*0.95)-1],
                chunk_count_differs=sum(r["completion_tokens"] != r["visible_chunks"] for r in rows))


def compare(reference, rows):
    before = {(r["round"], r["task"]): r for r in reference}
    pairs = []
    for row in rows:
        base = before[(row["round"], row["task"])]
        pairs.append(dict(round=row["round"], task=row["task"], text_equal=row["text"] == base["text"],
                          usage_equal=all(row[k] == base[k] for k in ("prompt_tokens", "completion_tokens")),
                          finish_equal=row["finish"] == base["finish"]))
    return pairs


def run_arm(args, name, report):
    cmd = command(args, name)
    fork = "0" if name == "base" else "1"
    width = WIDTHS.get(name, 1)
    log = args.out / f"{name}.log"
    report.update(command=cmd, env={FORK: fork}, clients=width, gpu_before_mib=gpu_mib(),
                  log=log.name, warmup=[], rows=[])
    started = time.monotonic()
    with log.open("x") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env={**os.environ, FORK: fork})
    try:
        while True:
            if proc.poll() is not None:
                raise RuntimeError(f"server exited with {proc.returncode}, see {log}")
            match = re.search(r"HTTP listening on (http://127\.0\.0\.1:\d+)", log.read_text(errors="replace"))
            if match:
                break
            if time.monotonic()-started >= args.startup_timeout:
                raise TimeoutError(f"server startup exceeded {args.startup_timeout}s")
            time.sleep(.25)
        report["load_s"] = time.monotonic()-started
        url = match[1]
        def info():
            with urlopen(url + "/v1/info", timeout=15) as resp:
                return json.load(resp)
        initial = report["initial"] = info()
        model = initial["default_model"]
        lm = next(x for x in initial["lms"] if x["alias"] == model)
        stats = lm.get("expert_stats", {})
        if lm.get("active_backend") != "cuda_resident" or lm.get("weight_format") != "tq3":
            raise RuntimeError("expected resident CUDA TQ3")
        if stats.get("resident_expert_uva_banks") or stats.get("resident_expert_uva_bytes"):
            raise RuntimeError("expected all GPU expert banks")
        print(name, "loaded", round(report["load_s"], 2), "s", flush=True)
        tasks = args.tasks
        with ThreadPoolExecutor(max_workers=width) as pool:
            for turn in range(args.rounds+1):
                rows = report["rows"] if turn else report["warmup"]
                for pos in range(0, len(tasks), width):
                    gate = threading.Barrier(width)
                    jobs = [pool.submit(complete, url, model, task, args.tokens, width, gate)
                            for task in tasks[pos:pos+width]]
                    for job in jobs:
                        rows.append(dict(round=turn, wave=turn*len(tasks)+pos, **job.result()))
                print(name, "round", turn, "e2e_tps", round(summarize(rows)["e2e_tps"], 2), flush=True)
                if not turn:
                    report["gpu_warm_mib"] = gpu_mib()
        report.update(summary=summarize(report["rows"]), gpu_end_mib=gpu_mib(), final=info())
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eos", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arms", default="base,fork,fp16,batch4")
    parser.add_argument("--dflash", type=Path)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--startup-timeout", type=int, default=180)
    args = parser.parse_args(argv)
    names = [x.strip() for x in args.arms.split(",")]
    if not set(names) <= set(ARMS) or len(names) != len(set(names)):
        parser.error("choose distinct arms from " + ",".join(ARMS))
    if not 2 <= args.tokens <= 896 or min(args.rounds, args.startup_timeout) < 1:
        parser.error("invalid token budget, round count or startup timeout")
    args.out.mkdir(parents=True, exist_ok=True)
    if any((args.out / f"{name}.{ext}").exists() for name in ["report", *names] for ext in ("log", "json", "tmp")):
        parser.error("choose a fresh output directory")
    reports = {}
    # Compare the same distinct prompts in every arm, always filling each wave.
    count = max(4, *(WIDTHS.get(name, 1) for name in names))
    args.tasks = list(PROMPTS)[:count]
    combined = dict(prompts={key: PROMPTS[key] for key in args.tasks},
                    rounds=args.rounds, tokens=args.tokens, arms=reports)
    if "base" in names:
        names = ["base"] + [x for x in names if x != "base"]
    for name in names:
        print("starting", name, flush=True)
        report = reports[name] = dict(arm=name, ok=False)
        try:
            run_arm(args, name, report)
            if name != "base" and reports.get("base", {}).get("ok"):
                report["vs_base"] = compare(reports["base"]["rows"], report["rows"])
            report["ok"] = True
            print(name, json.dumps(report["summary"]), flush=True)
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            print(name, report["error"], flush=True)
        save(args.out / f"{name}.json", report)
        save(args.out / "report.json", combined)
    return 0 if all(r["ok"] for r in reports.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
