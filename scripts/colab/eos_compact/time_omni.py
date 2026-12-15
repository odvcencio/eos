"""Time JSON round trips to the resident CPU embedder on Linux, one worker."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import time

from time_cpu import proc_kib


def percentile(xs, fraction):
    return sorted(xs)[math.ceil(fraction * len(xs)) - 1]


def run_batch(proc, texts, dimension):
    lat = []
    t_all = time.perf_counter()
    for text in texts:
        raw = (text + "\n").encode()
        t0 = time.perf_counter()
        proc.stdin.write(raw)
        proc.stdin.flush()
        reply = proc.stdout.readline()
        lat.append((time.perf_counter() - t0) * 1000)
        vec = json.loads(reply)
        if (
            not isinstance(vec, list)
            or len(vec) != dimension
            or not all(type(x) in (float, int) and math.isfinite(x) for x in vec)
            or abs(math.sqrt(sum(x * x for x in vec)) - 1) > 1e-5
        ):
            raise ValueError("invalid embedding")
    return {
        "n": len(lat),
        "p50_ms": percentile(lat, 0.5),
        "p95_ms": percentile(lat, 0.95),
        "requests_per_second": len(lat) / (time.perf_counter() - t_all),
    }


def measure(binary, model, n, dimension):
    # Fixed repeatable inputs. Rotate the vocabulary to avoid identical requests.
    words = (
        "How do plants grow in low light indoors during the winter "
        "What makes a house warm and how does a solar panel work "
        "In this experiment researchers tested water samples in the lab"
    ).split()

    def texts(count):
        return [" ".join(words[(i + j) % len(words)] for j in range(count)) for i in range(n)]

    env = {
        **os.environ,
        "GOMAXPROCS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "HIP_VISIBLE_DEVICES": "",
        "ROCR_VISIBLE_DEVICES": "",
    }
    results = {
        "platform": platform.machine(),
        "gomaxprocs": 1,
        "dimension": dimension,
        "cli_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "bytes": model.stat().st_size,
        "model_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
    }
    start = time.perf_counter()
    with subprocess.Popen(
        [binary.resolve(), "--model", model], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env
    ) as proc:
        run_batch(proc, ["How do plants grow in low light?"], dimension)
        results["startup_first_ms"] = 1000 * (time.perf_counter() - start)
        for count in (8, 128):
            results[str(count) + "_words"] = run_batch(proc, texts(count), dimension)
        results["peak_kib"] = proc_kib(proc.pid, "VmHWM")
        results["rss_kib"] = proc_kib(proc.pid, "VmRSS")
        proc.stdin.close()
        if proc.wait(timeout=10):
            raise RuntimeError("embedder failed")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--dim", type=int, required=True)
    ap.add_argument("--repeats", type=int, default=300)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if platform.system() != "Linux" or min(args.dim, args.repeats) < 1:
        ap.error("use Linux, a positive dimension and a positive repeat count")
    report = measure(args.cli, args.model, args.repeats, args.dim)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(args.model, report["8_words"], report["peak_kib"])
