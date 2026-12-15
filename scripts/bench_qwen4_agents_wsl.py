"""Test two concurrent clients sharing a cold 500k archive on one EOS server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading

import bench_qwen4_500k_wsl as b


def run_agents(url, folder, block=1024):
    clock = b.HostClock()
    payload = b.benchmark_fixture()
    b.chat(url, b.request_payload("Reply OK.", 16), clock)
    before = b.stats(url)["resident_prefill_tokens"]
    cold = b.chat(url, payload, clock)
    cold["prefill"] = b.stats(url)["resident_prefill_tokens"] - before
    cold["passed"] = (cold["prompt_tokens"] == cold["prefill"] == b.PROMPT_TOKENS
                      and b.NEEDLE in cold["content"] and cold["cached"] == 0
                      and cold["finish_reason"] == "stop")
    (folder / "cold.json").write_text(json.dumps(cold, indent=2))
    print("cold", cold["passed"], cold["ttft_s"], flush=True)
    if not cold["passed"]:
        return False
    prefix = b.PROMPT_TOKENS // block * block
    codes = ["7429", "3581"]
    barrier = threading.Barrier(2, timeout=20)

    def branch(i, concurrent):
        text = (
            f"The audit ticket number for this request is {codes[i]}. "
            "Report the ticket number and the exact value of RECORD_KEY_PRIMARY "
            "from the original archive. Keep your answer brief."
        )
        messages = payload["messages"] + [
            {"role": "assistant", "content": cold["content"]},
            {"role": "user", "content": text},
        ]
        if concurrent:
            barrier.wait()
        row = b.chat(url, dict(payload, messages=messages, max_tokens=768), clock)
        row["passed"] = (row["finish_reason"] == "stop" and row["cached"] == prefix
                         and b.NEEDLE in row["content"]
                         and codes[i] in row["content"] and codes[1-i] not in row["content"])
        label = "agent" if concurrent else "serial"
        (folder / f"{label}{i}.json").write_text(json.dumps(row, indent=2))
        print(label, i, row["passed"], row["cached"], row["ttft_s"], flush=True)
        return row

    before = b.stats(url)["resident_prefill_tokens"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda i: branch(i, True), range(2)))
    prefill = b.stats(url)["resident_prefill_tokens"] - before
    latest_first = max((r["clock_samples"][1] for r in rows), key=lambda t: t["qpc"])
    earliest_end = min((r["clock_samples"][2] for r in rows), key=lambda t: t["qpc"])
    window = clock.interval(latest_first, earliest_end)
    overlap = window["qpc_s"] - window["bound_s"]
    serial = [branch(i, False) for i in range(2)]
    identical = all(all(r[k] == ref[k] for k in ("content", "reasoning", "completion_tokens"))
                    for r, ref in zip(rows, serial))
    passed = (all(r["passed"] for r in rows + serial) and prefix >= 490000
              and window["valid"] and overlap > 0
              and prefill == sum(r["prompt_tokens"] - prefix for r in rows) and identical)
    summary = dict(passed=passed, prefix=prefix, prefill=prefill, overlap_lower_s=overlap,
                   identical_to_serial=identical, timing_valid=all(
                       r["timing_valid"] for r in [cold, *rows, *serial]))
    print(summary, flush=True)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block", type=int, default=1024)
    args = parser.parse_args()
    if args.block <= 0:
        parser.error("positive block size required")
    args.output.mkdir()
    raise SystemExit(0 if run_agents(args.url, args.output, args.block) else 1)
