"""Stream the fixed 500k NIAH fixture on native Linux with Qwen4 BF16 shared weights."""

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path

import bench_qwen4_500k_wsl as base

NEEDLE = base.NEEDLE
PROMPT_TOKENS = base.PROMPT_TOKENS
# 485 full blocks and one 192-token tail. The latter stages only in the small-turn path.
STAGED_DOWN_BANKS_DELTA = (PROMPT_TOKENS // 1024) * 30
EXPECTED_PAYLOAD_SHA256 = (
    "b3a99134f435f543c4e6fd8be38aa913e6856eefdf8df5a5a3c0cf5875c9ee78"
)
CLOCK_TOLERANCE_S = 0.025


def _finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def clock_sample():
    best = None
    for _ in range(12):
        raw_before = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        perf_s = time.perf_counter()
        utc_ns = time.time_ns()
        raw_after = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        jitter_s = raw_after - raw_before
        if best is None or jitter_s < best["jitter_s"]:
            best = {
                "raw_s": (raw_before + raw_after) * 0.5,
                "perf_s": perf_s,
                "utc_ns": utc_ns,
                "jitter_s": jitter_s,
            }
    return best


def clock_window():
    first = clock_sample()
    time.sleep(5.0)
    second = clock_sample()
    return [first, second]


def clock_rate(window):
    """Use an independent 5-second observation to convert raw durations to seconds."""
    if not isinstance(window, (list, tuple)) or len(window) != 2:
        raise ValueError("clock window must contain two samples")
    for sample in window:
        if (
            not isinstance(sample, dict)
            or not all(
                _finite_number(sample.get(k)) and sample[k] > 0
                for k in ("raw_s", "perf_s", "utc_ns")
            )
            or not isinstance(sample["utc_ns"], int)
        ):
            raise ValueError("invalid clock sample")
        if (
            not _finite_number(sample.get("jitter_s"))
            or not 0 <= sample["jitter_s"] <= 1e-4
        ):
            raise ValueError("clock sample jitter out of range")
    a, b = window
    delta_raw_ns = round((b["raw_s"] - a["raw_s"]) * 1e9)
    delta_perf_ns = round((b["perf_s"] - a["perf_s"]) * 1e9)
    delta_utc_ns = b["utc_ns"] - a["utc_ns"]
    if not 4_900_000_000 <= delta_raw_ns <= 10_000_000_000:
        raise ValueError("clock window baseline out of range")
    if abs(delta_perf_ns - delta_utc_ns) > 100_000:
        raise ValueError("perf_counter and UTC window deltas disagree")
    rate = delta_perf_ns / delta_raw_ns
    if not 0.9995 <= rate <= 1.0005:
        raise ValueError("clock rate out of range")
    return rate


def valid_calibration(row):
    """Audit PRE-only rate correction, rejecting unstable frequency and clock steps."""
    try:
        pre, post = row["clock_windows"]
        rate = clock_rate(pre)
        if abs(rate - clock_rate(post)) > 20e-6:
            return False
        fields = (
            "first_raw_s",
            "end_raw_s",
            "raw_ttft_s",
            "raw_total_s",
            "ttft_s",
            "perf_s",
            "utc_s",
            "total_request_s",
        )
        if not all(_finite_number(row[k]) and row[k] > 0 for k in fields):
            return False
        start = row["first_raw_s"] - row["raw_ttft_s"]
        end = row["end_raw_s"]
        if not pre[1]["raw_s"] <= start < row["first_raw_s"] <= end <= post[0]["raw_s"]:
            return False
        # Check the clock deltas across the entire interval as well as TTFT.
        elapsed = [
            (post[0]["raw_s"] - pre[1]["raw_s"]) * rate,
            post[0]["perf_s"] - pre[1]["perf_s"],
            (post[0]["utc_ns"] - pre[1]["utc_ns"]) / 1e9,
        ]
        clocks = [row[k] for k in ("ttft_s", "perf_s", "utc_s")]
        return (
            max(elapsed) - min(elapsed) <= CLOCK_TOLERANCE_S
            and max(clocks) - min(clocks) <= CLOCK_TOLERANCE_S
            and row["ttft_s"] <= row["total_request_s"]
            and abs(end - start - row["raw_total_s"]) <= 1e-6
            and abs(row["ttft_s"] - row["raw_ttft_s"] * rate) <= 1e-6
            and abs(row["total_request_s"] - row["raw_total_s"] * rate) <= 1e-6
        )
    except (TypeError, KeyError, IndexError, ArithmeticError, ValueError):
        return False


def cold_chat(url, payload):
    # CLOCK_MONOTONIC_RAW is not frequency-disciplined on some VMs.
    # Freeze the rate before issuing the request. Postflight can only veto.
    pre = clock_window()
    rate = clock_rate(pre)
    row = chat(url, payload)
    row["clock_windows"] = [pre, clock_window()]
    row["raw_ttft_s"] = row["ttft_s"]
    row["raw_total_s"] = row["total_request_s"]
    row["ttft_s"] *= rate
    row["total_request_s"] *= rate
    row["timing_valid"] = valid_calibration(row)
    return row


def chat(url, payload):
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    raw_before = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    perf_before = time.perf_counter()
    utc_before_ns = time.time_ns()
    first_raw = first_perf = first_utc_ns = None
    content, reasoning, usage, finish_reason, ended = [], [], None, None, False
    with base.OPENER.open(req, timeout=2400) as response:
        headers = getattr(response, "headers", {}) or {}
        try:
            cached = int(headers.get("X-Eos-Cached-Prompt-Tokens", 0) or 0)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"invalid cached prompt tokens header: {exc}") from exc
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                ended = True
                break
            event = json.loads(line[6:])
            if not isinstance(event, dict):
                raise RuntimeError("invalid SSE event")
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                answer = delta.get("content") or ""
                thought = delta.get("reasoning_content") or ""
                if first_raw is None and (answer or thought):
                    first_raw = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
                    first_perf = time.perf_counter()
                    first_utc_ns = time.time_ns()
                content.append(answer)
                reasoning.append(thought)
    raw_after = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    if first_raw is None or not ended or not usage:
        raise RuntimeError("incomplete completion stream")
    try:
        prompt_tokens = int(usage["prompt_tokens"])
        completion_tokens = int(usage["completion_tokens"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("incomplete completion usage") from exc
    ttft_s = first_raw - raw_before
    perf_s = first_perf - perf_before
    utc_s = (first_utc_ns - utc_before_ns) / 1_000_000_000
    total_request_s = raw_after - raw_before
    clocks = (ttft_s, perf_s, utc_s)
    timing_valid = (
        all(_finite_number(value) for value in (*clocks, total_request_s))
        and ttft_s > 0
        and total_request_s >= ttft_s
        and max(clocks) - min(clocks) <= CLOCK_TOLERANCE_S
    )
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "cached": cached,
        "finish_reason": finish_reason,
        "ttft_s": ttft_s,
        "first_raw_s": first_raw,
        "end_raw_s": raw_after,
        "total_request_s": total_request_s,
        "perf_s": perf_s,
        "utc_s": utc_s,
        "timing_valid": bool(timing_valid),
    }


def validate(result, before, after, stage_turns=False):
    try:
        if (
            not isinstance(result, dict)
            or not isinstance(before, dict)
            or not isinstance(after, dict)
        ):
            return False
        if any(
            key in result for key in ("clock_windows", "raw_ttft_s", "raw_total_s")
        ) and not valid_calibration(result):
            return False
        content = result.get("content")
        if not isinstance(content, str) or NEEDLE not in content:
            return False
        if result.get("prompt_tokens") != PROMPT_TOKENS or result.get("cached") != 0:
            return False
        completion_tokens = result.get("completion_tokens")
        if not isinstance(completion_tokens, int) or isinstance(
            completion_tokens, bool
        ):
            return False
        if not 0 < completion_tokens <= 200 or result.get("timing_valid") is not True:
            return False
        ttft_s = result.get("ttft_s")
        perf_s = result.get("perf_s")
        utc_s = result.get("utc_s")
        total_request_s = result.get("total_request_s")
        if not all(
            _finite_number(value) and value > 0
            for value in (ttft_s, perf_s, utc_s, total_request_s)
        ):
            return False
        if max(ttft_s, perf_s, utc_s) - min(ttft_s, perf_s, utc_s) > CLOCK_TOLERANCE_S:
            return False
        if total_request_s < ttft_s:
            return False
        if after.get("resident_expert_uva_banks") != 30:
            return False
        if (
            after["resident_prefill_tokens"] - before["resident_prefill_tokens"]
            != PROMPT_TOKENS
        ):
            return False
        if after["prefill_uva_staged_down_banks"] - before.get(
            "prefill_uva_staged_down_banks", 0
        ) != STAGED_DOWN_BANKS_DELTA + (30 if stage_turns else 0):
            return False
        return True
    except (TypeError, KeyError, ValueError, OverflowError):
        return False


def _server_command(port, args):
    cmd = base._server_command(port, args)
    cmd[cmd.index("--qwen4-shared-format") + 1] = "bf16"
    # The semantic adapter requires serial decode even on a fresh server.
    cmd.extend(["--qwen4-max-batch", "1"])
    if args.adapter:
        cmd.extend(["--qwen4-semantic-adapter", str(args.adapter)])
    return cmd


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def benchmark_flags(env: Mapping) -> dict:
    flags = {
        "EOS_QWEN4_GRAPH_FORK": "1",
        "EOS_QWEN4_STAGE_UVA_DOWN": "1",
    }
    for key in (
        "EOS_QWEN4_STAGE_UVA_TURNS",
        "EOS_QWEN4_SM89_PACKED_B",
        "EOS_QWEN4_SM89_SHARED_FORK",
        "EOS_QWEN4_SM89_BOUNDS",
        "EOS_QWEN4_SM89_GQA8",
        "EOS_QWEN4_SM89_ROWS128",
        "EOS_QWEN4_SM89_WARP4",
    ):
        value = env.get(key, "0")
        if value not in ("0", "1"):
            raise ValueError(f"{key} must be literal 0 or 1, got {value!r}")
        flags[key] = value
    return flags


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--model-cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--adapter")
    args = parser.parse_args(argv)
    flags = benchmark_flags(os.environ)
    output = Path(args.output)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except OSError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    args.binary = Path(args.binary).resolve(strict=True)
    args.model_cache = Path(args.model_cache).resolve(strict=True)
    payload = base.benchmark_fixture()
    digest = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    if digest != EXPECTED_PAYLOAD_SHA256:
        raise RuntimeError("benchmark fixture payload hash mismatch")
    port = base._free_port()
    url = f"http://127.0.0.1:{port}"
    cmd = _server_command(port, args)
    _write_json(
        output / "cmd.json",
        {
            "cmd": cmd,
            "binary_sha256": _sha256(args.binary),
            "adapter_sha256": _sha256(args.adapter) if args.adapter else None,
            "fixture_sha256": digest,
            "env": flags,
        },
    )

    def stop_on_term(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop_on_term)
    with (output / "server.log").open("w") as log:
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, **flags}
        )
        try:
            base._wait_ready(url, proc)
            chat(url, base.request_payload("Reply OK.", 16))
            before = base.stats(url)
            result = cold_chat(url, payload)
            after = base.stats(url)
        finally:
            base._stop(proc)
    result.update(
        passed=validate(
            result, before, after, flags["EOS_QWEN4_STAGE_UVA_TURNS"] == "1"
        ),
        needle_in_final_content=NEEDLE in result["content"],
        prefill_tokens_per_s=result["prompt_tokens"] / result["ttft_s"]
        if result["timing_valid"]
        else None,
        fixture_sha256=digest,
    )
    _write_json(output / "result.json", result)
    _write_json(output / "expert-stats.json", {"before": before, "after": after})
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "passed",
                    "ttft_s",
                    "total_request_s",
                    "prefill_tokens_per_s",
                    "prompt_tokens",
                    "cached",
                )
            }
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
