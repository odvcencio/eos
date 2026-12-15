"""Time one fresh Qwen4 500k NIAH request on WSL2 using Windows QPC.

See docs/qwen4-500k-experiments.md for the fixed workload and comparison rules.
"""

import argparse
import atexit
import hashlib
import json
import os
import select
import signal
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

_PS = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
_CMD = (
    "while(($l=[Console]::In.ReadLine()) -ne $null){"
    "$ts=[System.Diagnostics.Stopwatch]::GetTimestamp();"
    "$utc=[System.DateTime]::UtcNow.Ticks;"
    "$f=[System.Diagnostics.Stopwatch]::Frequency;"
    '[Console]::Out.WriteLine("$ts $utc $f");[Console]::Out.Flush()}'
)
_TIMEOUT = 0.025
_STARTUP_TIMEOUT = 5.0


class HostClock:
    def __init__(self):
        self._lock = threading.Lock()
        self._closed = False
        self._proc = subprocess.Popen(
            [_PS, "-NoLogo", "-NoProfile", "-NonInteractive", "-Command", _CMD],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            shell=False,
        )
        try:
            self._exchange(_STARTUP_TIMEOUT)  # warm-up: exclude process startup
        except BaseException:
            self._shutdown()
            raise
        atexit.register(self.close)

    def _exchange(self, timeout):
        mono = time.perf_counter()
        raw = time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
        epoch = time.time()
        proc = self._proc
        if proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            raise RuntimeError("host clock process unavailable")
        proc.stdin.write(b"ping\n")
        proc.stdin.flush()
        ready, _, _ = select.select([proc.stdout], [], [], timeout)
        if not ready:
            raise RuntimeError("host clock reply timeout")
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("host clock EOF")
        parts = line.decode("ascii").strip().split()
        if len(parts) != 3:
            raise RuntimeError("host clock bad reply")
        qpc, utc, freq = (int(x) for x in parts)
        rtt_s = time.clock_gettime(time.CLOCK_MONOTONIC_RAW) - raw
        return {
            "qpc": qpc,
            "utc": utc,
            "freq": freq,
            "rtt_s": rtt_s,
            "mono": mono,
            "raw": raw,
            "epoch": epoch,
        }

    def stamp(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("host clock closed")
            return self._exchange(_TIMEOUT)

    def _shutdown(self):
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        try:
            if proc.stdin:
                proc.stdin.close()
        finally:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    def close(self):
        with self._lock:
            self._shutdown()

    @staticmethod
    def interval(a, b):
        qpc_s = (b["qpc"] - a["qpc"]) / b["freq"] if b["freq"] else float("inf")
        utc_s = (b["utc"] - a["utc"]) / 10_000_000
        valid = (
            qpc_s > 0
            and a["freq"] == b["freq"]
            and a["freq"] > 0
            and abs(qpc_s - utc_s) <= 0.020
            and 0.0 <= a["rtt_s"] <= _TIMEOUT
            and 0.0 <= b["rtt_s"] <= _TIMEOUT
        )
        return {
            "qpc_s": qpc_s,
            "utc_s": utc_s,
            "monotonic_s": b["mono"] - a["mono"],
            "raw_s": b["raw"] - a["raw"],
            "epoch_s": b["epoch"] - a["epoch"],
            "bound_s": a["rtt_s"] + b["rtt_s"],
            "valid": valid,
        }


MODEL = "qwen4-35b-a3b"
NEEDLE = "EMERALD-512K-QUARTZ"
PROMPT_TOKENS = 496832
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request_payload(prompt, max_tokens):
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def benchmark_fixture():
    lines = []
    for i in range(13800):
        if i == 6900:
            lines.append(f"LOG {i:06d} [ARCHIVE]: RECORD_KEY_PRIMARY={NEEDLE}")
        else:
            lines.append(
                f"LOG {i:06d} [SENSOR]: sector={(i * 17) % 97:02d} "
                f"temp={20 + (i % 15)}.{(i * 3) % 10}C pressure={1000 + (i % 40)}hPa status=NOMINAL"
            )
    archive = "\n".join(lines)
    prompt = (
        f"Below is a telemetry log archive.\n\n{archive}\n\n"
        "What is the exact value of RECORD_KEY_PRIMARY in the archive above? State the key directly."
    )
    return request_payload(prompt, 200)


def chat(url, payload, clock):
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    before = clock.stamp()
    started = time.perf_counter()
    first = None
    content = []
    reasoning = []
    usage = {}
    finish_reason = None
    ended = False
    with OPENER.open(req, timeout=2400) as response:
        cached = int(response.headers.get("X-Eos-Cached-Prompt-Tokens", 0))
        for raw in response:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                ended = True
                break
            event = json.loads(line[6:])
            if event.get("error"):
                raise RuntimeError(str(event["error"]))
            if event.get("usage"):
                usage = event["usage"]
            for choice in event.get("choices") or []:
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                answer = delta.get("content") or ""
                thought = delta.get("reasoning_content") or ""
                if first is None and (answer or thought):
                    first = time.perf_counter()
                    token = clock.stamp()
                content.append(answer)
                reasoning.append(thought)
    finish = time.perf_counter()
    after = clock.stamp()
    if first is None or not ended or not usage:
        raise RuntimeError("incomplete completion stream")
    t = clock.interval(before, token)
    t["valid"] = t["valid"] and abs(t["raw_s"] - t["qpc_s"]) < 0.025
    return {
        "clock_samples": [before, token, after],
        "cached": cached,
        "finish_reason": finish_reason,
        "clock_check": t,
        "total_request_s": clock.interval(before, after)["qpc_s"],
        "timing_valid": t["valid"],
        "ttft_upper_s": max(t["qpc_s"], t["raw_s"], t["utc_s"]) + t["bound_s"],
        "started_monotonic": started,
        "first_token_monotonic": first,
        "finished_monotonic": finish,
        "ttft_s": t["qpc_s"],
        "wsl_legacy_ttft_s": first - started,
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "content": "".join(content),
        "reasoning": "".join(reasoning),
    }


def stats(url):
    with OPENER.open(f"{url}/v1/info", timeout=3) as response:
        info = json.load(response)
    return next(model["expert_stats"] for model in info["lms"] if model["alias"] == MODEL)


def gpu():
    line = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,memory.used,memory.free,memory.total,power.draw,temperature.gpu,clocks.current.graphics,clocks.current.memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=5,
    ).strip()
    util, used, free, total, power, temp, graphics, memory = line.split(",")
    return {
        "utilization_pct": int(util),
        "used_mib": int(used),
        "free_mib": int(free),
        "total_mib": int(total),
        "power_w": float(power),
        "temperature_c": int(temp),
        "graphics_clock_mhz": int(graphics),
        "memory_clock_mhz": int(memory),
    }


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _server_command(port, args):
    return [
        str(args.binary),
        "serve",
        "--listen",
        f"127.0.0.1:{port}",
        "--qwen4-cache",
        str(args.model_cache),
        "--qwen4-expert-format",
        "tq3",
        "--qwen4-expert-storage",
        "gpu",
        "--qwen4-tq3-norm-bytes",
        "1",
        "--qwen4-profile",
        "resident",
        "--qwen4-prefill-block",
        "1024",
        "--qwen4-prefill-expert-tile",
        "40",
        "--qwen4-expert-uva-banks",
        "30",
        "--qwen4-fp16-state",
        "all",
        "--qwen4-kv-format",
        "q4",
        "--qwen4-shared-format",
        "nvfp4",
        "--max-length",
        "524288",
    ]


def _stop(proc):
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    else:
        proc.wait(timeout=10)


def _wait_ready(url, proc, timeout_s=240):
    deadline = time.clock_gettime(time.CLOCK_MONOTONIC_RAW) + timeout_s
    while time.clock_gettime(time.CLOCK_MONOTONIC_RAW) < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early with code {proc.poll()}")
        try:
            stats(url)
            return
        except (OSError, StopIteration, KeyError, ValueError):
            time.sleep(0.5)
    raise TimeoutError("server not ready within 240s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=False, parents=True)
    args.binary = args.binary.resolve(strict=True)

    def _on_sigterm(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _on_sigterm)
    payload = benchmark_fixture()
    digest = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
    if digest != "b3a99134f435f543c4e6fd8be38aa913e6856eefdf8df5a5a3c0cf5875c9ee78":
        raise ValueError(f"fixture SHA256 mismatch: {digest}")
    clock = HostClock()
    proc = None
    log = None
    try:
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        env = {**os.environ, "EOS_QWEN4_STAGE_UVA_DOWN": "1", "EOS_QWEN4_GRAPH_FORK": "1"}
        cmd = _server_command(port, args)
        launch = {
            "argv": cmd,
            "binary_sha256": hashlib.sha256(args.binary.read_bytes()).hexdigest(),
            "fixture_sha256": digest,
            "banks": 30,
            "env": {"EOS_QWEN4_STAGE_UVA_DOWN": "1", "EOS_QWEN4_GRAPH_FORK": "1"},
            "idle_gpu": gpu(),
        }
        (args.output / "launch.json").write_text(json.dumps(launch, indent=2))
        log = open(args.output / "server.log", "wb")
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        _wait_ready(url, proc)
        chat(url, request_payload("Reply OK.", 16), clock)
        before = stats(url)
        result = chat(url, payload, clock)
        after = stats(url)
        resident_delta = int(after.get("resident_prefill_tokens", 0)) - int(
            before.get("resident_prefill_tokens", 0)
        )
        banks_delta = int(after.get("prefill_uva_staged_down_banks", 0)) - int(
            before.get("prefill_uva_staged_down_banks", 0)
        )
        needle = NEEDLE in str(result.get("content", ""))
        passed = needle and result.get("prompt_tokens") == PROMPT_TOKENS
        valid = (
            passed
            and bool(result.get("timing_valid"))
            and resident_delta == 496832
            and banks_delta == 14550
        )
        beats_target = valid and float(result.get("ttft_upper_s", float("inf"))) < 133.04
        result.update(
            {
                "gpu_stats": after,
                "resident_tokens_delta": resident_delta,
                "staged_down_delta": banks_delta,
                "needle_in_final_content": needle,
                "pass": passed,
                "valid": valid,
                "beats_target": beats_target,
                "prefill_tokens_per_s": (
                    result["prompt_tokens"] / result["ttft_s"] if result["timing_valid"] else None
                ),
            }
        )
        (args.output / "result.json").write_text(json.dumps(result, indent=2, default=str))
        print(
            json.dumps(
                {
                    "valid": valid,
                    "beats_target": beats_target,
                    "ttft_upper_s": result.get("ttft_upper_s"),
                    "ttft_s": result.get("ttft_s"),
                    "prefill_tokens_per_s": result.get("prefill_tokens_per_s"),
                    "prompt_tokens": result.get("prompt_tokens"),
                    "resident_tokens_delta": resident_delta,
                    "staged_down_delta": banks_delta,
                }
            )
        )
        return 0 if valid else 1
    finally:
        try:
            _stop(proc)
        finally:
            try:
                if log is not None:
                    log.close()
            finally:
                clock.close()


if __name__ == "__main__":
    raise SystemExit(main())
