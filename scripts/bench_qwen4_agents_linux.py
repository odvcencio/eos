"""Test two concurrent clients sharing a cold 500k archive on one EOS server (native Linux)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import threading
from urllib.parse import urlparse

import bench_qwen4_500k_linux as n
import bench_qwen4_500k_wsl as b

PREFIX_TOKENS = b.PROMPT_TOKENS // 1024 * 1024
PROMPT_TOKENS = b.PROMPT_TOKENS
TICKETS = ("7429", "3581")


def agent_fixture():
    """Keep the archive unchanged and allow the initial answer to stop naturally."""
    return dict(b.benchmark_fixture(), max_tokens=768)


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _raw_times_ok(row):
    if any(k in row for k in ("clock_windows", "raw_ttft_s", "raw_total_s")):
        return n.valid_calibration(row)
    first = row.get("first_raw_s")
    end = row.get("end_raw_s")
    clocks = [row.get(key) for key in ("ttft_s", "perf_s", "utc_s")]
    total = row.get("total_request_s")
    return (
        all(_is_number(x) and x > 0 for x in [first, end, total, *clocks])
        and end >= first
        and max(clocks) - min(clocks) <= n.CLOCK_TOLERANCE_S
        and math.isclose(total - clocks[0], end - first, abs_tol=1e-6)
    )


def _cold_fields_ok(cold):
    return (
        isinstance(cold, dict)
        and cold.get("timing_valid") is True
        and cold.get("finish_reason") == "stop"
        and _is_int(cold.get("prompt_tokens"))
        and cold.get("prompt_tokens") == PROMPT_TOKENS
        and cold.get("prefill") == PROMPT_TOKENS
        and _is_int(cold.get("cached"))
        and cold.get("cached") == 0
        and isinstance(cold.get("content"), str)
        and b.NEEDLE in cold["content"]
        and _raw_times_ok(cold)
    )


def _branch_ok(row, index, prefix):
    if not isinstance(row, dict):
        return False
    content = row.get("content")
    return (
        row.get("timing_valid") is True
        and row.get("finish_reason") == "stop"
        and _is_int(row.get("cached"))
        and row.get("cached") == prefix
        and _is_int(row.get("prompt_tokens"))
        and row.get("prompt_tokens") > prefix
        and _is_int(row.get("completion_tokens"))
        and row.get("completion_tokens") > 0
        and isinstance(content, str)
        and isinstance(row.get("reasoning"), str)
        and b.NEEDLE in content
        and TICKETS[index] in content
        and TICKETS[1 - index] not in content
        and _raw_times_ok(row)
    )


def evaluate(cold, parallel, serial, prefix, prefill):
    summary = dict(
        passed=False,
        prefix=prefix,
        prefill=prefill,
        overlap_s=None,
        identical_to_serial=False,
    )
    if not _is_int(prefix) or prefix != PREFIX_TOKENS or not _is_int(prefill):
        return summary
    if not _cold_fields_ok(cold) or cold.get("passed") is not True:
        return summary
    for group in (parallel, serial):
        if not isinstance(group, (list, tuple)) or len(group) != 2:
            return summary
        if not all(_branch_ok(row, index, prefix) for index, row in enumerate(group)):
            return summary
    keys = ("prompt_tokens", "content", "reasoning", "completion_tokens")
    identical = all(
        row[k] == ref[k] for row, ref in zip(parallel, serial) for k in keys
    )
    overlap_s = min(r["end_raw_s"] for r in parallel) - max(
        r["first_raw_s"] for r in parallel
    )
    matched = prefill == sum(row["prompt_tokens"] - prefix for row in parallel)
    summary.update(
        passed=matched and identical and overlap_s > 0,
        overlap_s=overlap_s,
        identical_to_serial=identical,
    )
    return summary


def _loopback_url(url):
    if (
        not isinstance(url, str)
        or url != url.strip()
        or any(char.isspace() for char in url)
    ):
        return None
    try:
        parsed = urlparse(url)
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
        or port is None
        or not 1 <= port <= 65535
        or parsed.netloc != f"127.0.0.1:{port}"
    ):
        return None
    return f"http://127.0.0.1:{port}"


def _stats(url):
    value = b.stats(url)
    if not isinstance(value, dict):
        raise RuntimeError("invalid expert stats")
    return dict(value)


def _resident_delta(before, after):
    first = before.get("resident_prefill_tokens")
    second = after.get("resident_prefill_tokens")
    if not _is_int(first) or not _is_int(second):
        return None
    return second - first


def _write_json(folder, name, value):
    (folder / name).write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_agents(url, folder):
    url = _loopback_url(url)
    if url is None:
        return False
    folder = Path(folder)
    folder.mkdir(parents=True)
    sections = {}
    payload = agent_fixture()
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
        raise RuntimeError("invalid benchmark fixture")
    n.chat(url, b.request_payload("Reply OK.", 16))
    sections["cold"] = {"before": _stats(url)}
    cold = n.cold_chat(url, payload)
    sections["cold"]["after"] = _stats(url)
    if not isinstance(cold, dict):
        raise RuntimeError("invalid cold result")
    delta = _resident_delta(sections["cold"]["before"], sections["cold"]["after"])
    cold["prefill"] = delta
    cold["passed"] = bool(_cold_fields_ok(cold) and delta == PROMPT_TOKENS)
    _write_json(folder, "cold.json", cold)
    print("cold", cold["passed"], cold.get("ttft_s"), flush=True)
    if not cold["passed"]:
        summary = evaluate(cold, [], [], PREFIX_TOKENS, None)
        _write_json(folder, "summary.json", summary)
        _write_json(folder, "expert-stats.json", sections)
        print(summary, flush=True)
        return False
    barrier = threading.Barrier(2, timeout=20)

    def branch(index, concurrent):
        text = (
            f"The audit ticket number for this request is {TICKETS[index]}. "
            "Report the ticket number and the exact value of RECORD_KEY_PRIMARY "
            "from the original archive. Keep your answer brief."
        )
        messages = payload["messages"] + [
            {"role": "assistant", "content": cold["content"]},
            {"role": "user", "content": text},
        ]
        if concurrent:
            barrier.wait()
        row = n.chat(url, dict(payload, messages=messages, max_tokens=768))
        if not isinstance(row, dict):
            raise RuntimeError("invalid agent result")
        row["passed"] = _branch_ok(row, index, PREFIX_TOKENS)
        label = "agent" if concurrent else "serial"
        _write_json(folder, f"{label}{index}.json", row)
        print(
            label,
            index,
            row["passed"],
            row.get("cached"),
            row.get("ttft_s"),
            flush=True,
        )
        return row

    sections["parallel"] = {"before": _stats(url)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda index: branch(index, True), range(2)))
    sections["parallel"]["after"] = _stats(url)
    prefill = _resident_delta(
        sections["parallel"]["before"], sections["parallel"]["after"]
    )
    sections["serial"] = {"before": _stats(url)}
    serial = [branch(index, False) for index in range(2)]
    sections["serial"]["after"] = _stats(url)
    summary = evaluate(cold, rows, serial, PREFIX_TOKENS, prefill)
    _write_json(folder, "summary.json", summary)
    _write_json(folder, "expert-stats.json", sections)
    print(summary, flush=True)
    return bool(summary["passed"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    url = _loopback_url(args.url)
    if url is None:
        parser.error("--url must be http://127.0.0.1:<port>")
    return 0 if run_agents(url, args.output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
