#!/usr/bin/env python3
"""Measure native Eos and an offline CPU reference on matched IF 2112 PA cues."""

import argparse
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import resource
import select
import statistics
import struct
import subprocess
import sys
import time
import wave


RATE, HOP, STEP, HISTORY, LOOKAHEAD, OVERLAP = 24000, 480, 25, 50, 5, 1
STATUS_TRAILER = "X-Eos-Speech-Status"
CACHED_TRAILER = "X-Eos-Cached-Prompt-Tokens"
TOP_K, MIN_TOKENS, SEED = 50, 50, 42


def speech_draw(step):
    mask = (1 << 64) - 1
    x = (SEED + (step + 1) * 0x9e3779b97f4a7c15) & mask
    x = ((x ^ (x >> 30)) * 0xbf58476d1ce4e5b9) & mask
    x = ((x ^ (x >> 27)) * 0x94d049bb133111eb) & mask
    return ((x ^ (x >> 31)) >> 11) / (1 << 53)


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(pcm)


def benchmark(args, engine, pack, synthesize, load_s, memory, details):
    requested = set(args.cue or ())
    lines = [line for line in pack["lines"] if not requested or line["id"] in requested]
    if requested - {line["id"] for line in lines} or not lines:
        raise ValueError("missing requested pilot cue")

    args.out.mkdir(exist_ok=True, parents=True)
    synthesize(lines[0])  # One warmup in each resident process.
    runs = []
    for repeat in range(args.repeats):
        for line in lines:
            pcm, first_s, wall_s, status, request = synthesize(line)
            if not pcm or len(pcm) % 2 or status not in {"end", "limit"}:
                raise RuntimeError(f"bad PCM or stream status {status!r} on {line['id']}")
            if engine.startswith("eos_") and len(pcm) % (2 * HOP):
                raise RuntimeError(f"native output contains a partial speech frame on {line['id']}")
            audio_s = len(pcm) / (2 * RATE)
            runs.append({
                "id": line["id"], "text": line["text"], "repeat": repeat,
                "first_audio_ms": first_s * 1000, "wall_s": wall_s, "audio_s": audio_s,
                "rtf": wall_s / audio_s, "status": status,
                "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                **request,
            })
            if repeat == 0:
                write_wav(args.out / (line["id"] + ".wav"), pcm)
            print(
                f"{engine} {line['id']} run {repeat + 1}  "
                f"first audio {first_s:.2f}s  {audio_s:.2f}s of audio in {wall_s:.2f}s  {status}",
                file=sys.stderr, flush=True,
            )
    first = sorted(run["first_audio_ms"] for run in runs)
    report = {
        "engine": engine, "voice": pack["voice"], "pack_sha256": hashlib.sha256(args.voice_pack.read_bytes()).hexdigest(),
        "threads": args.threads, "max_tokens": args.max_tokens, "sample_rate": RATE,
        "sampling": {"temperature": 1.0, "top_k": TOP_K, "min_tokens": MIN_TOKENS, "seed": SEED},
        "load_seconds": load_s, "peak_process_rss_mib": memory(),
        "p50_first_audio_ms": statistics.median(first), "p95_first_audio_ms": first[math.ceil(0.95 * len(first)) - 1],
        "median_rtf": statistics.median(run["rtf"] for run in runs),
        "audio_seconds_per_wall_second": sum(run["audio_s"] for run in runs) / sum(run["wall_s"] for run in runs),
        "requests_hit_token_limit": sum(run["status"] == "limit" for run in runs),
        "measurements": runs, **details,
    }
    voiced = [run["first_audible_ms"] for run in runs if run.get("first_audible_ms") is not None]
    if voiced:
        report.update({
            "p50_first_audible_ms": statistics.median(voiced),
            "requests_first_audio_under_1s": sum(run["first_audio_ms"] < 1000 for run in runs),
            "requests_first_audible_under_1s": sum(ms < 1000 for ms in voiced),
            "requests_with_audible_frame": len(voiced),
        })
    if "cached_prompt_tokens" in runs[0]:
        report["prompt_cache_hits"] = sum(run["cached_prompt_tokens"] > 0 for run in runs)
    json_write(args.out / "report.json", report)
    print(args.out / "report.json")


class SpeechResponse(http.client.HTTPResponse):
    trailers = None

    def _read_and_discard_trailer(self):
        self.trailers = http.client.parse_headers(self.fp)


class SpeechConnection(http.client.HTTPConnection):
    response_class = SpeechResponse


def native(args, pack):
    env = {**os.environ, "GOMAXPROCS": str(args.threads)}
    command = [
        str(args.eos.resolve()), "speech", "--lm", str(args.lm),
        "--codec", str(args.codec), "--voice-pack", str(args.voice_pack),
        "--device", args.device,
        "--listen", "127.0.0.1:0", "--max-tokens", str(args.max_tokens),
    ]
    if args.prefill_cache:
        command += ["--prefill-cache", str(args.prefill_cache)]
    if args.adapter:
        command += ["--adapter", str(args.adapter)]
    if args.first_chunk_frames != STEP:
        command += ["--first-chunk-frames", str(args.first_chunk_frames)]
    start = time.perf_counter()
    proc = subprocess.Popen(command, env=env, text=True, stdout=subprocess.PIPE)
    try:
        if not select.select([proc.stdout], [], [], 900 if args.prefill_cache else 180)[0]:
            raise TimeoutError("timed out loading native Eos")
        address = proc.stdout.readline().strip()
        if not re.fullmatch(r"127\.0\.0\.1:[0-9]+", address):
            raise RuntimeError(f"Eos did not report its HTTP address: {address!r}")
        load = time.perf_counter() - start
        health = SpeechConnection(address, timeout=30)
        try:
            health.request("GET", "/healthz")
            ready = health.getresponse()
            entries = int(ready.getheader("X-Eos-Prefill-Entries", "0"))
            payload_bytes = int(ready.getheader("X-Eos-Prefill-Bytes", "0"))
            cache_source = ready.getheader("X-Eos-Prefill-Source", "off")
            if ready.status != 204 or (args.device == "cpu" and entries != (len(pack["lines"]) if args.prefill_cache else 0)):
                raise RuntimeError(f"Eos readiness reported HTTP {ready.status} with {entries} cached cues")
            ready.read()
        finally:
            health.close()

        def memory(field):
            status = Path(f"/proc/{proc.pid}/status").read_text()
            return int(re.search(rf"^{field}:\s+(\d+)\s+kB$", status, re.M)[1]) / 1024

        def synthesize(line):
            body = json.dumps({"voice": pack["voice"], "input": line["id"], "response_format": "pcm"})
            connection = SpeechConnection(address, timeout=180)
            try:
                start = time.perf_counter()
                connection.request("POST", "/v1/audio/speech", body, {"Content-Type": "application/json"})
                response = connection.getresponse()
                if response.status != 200 or response.getheader("X-Audio-Sample-Rate") != str(RATE):
                    raise RuntimeError(f"Eos speech returned HTTP {response.status} or incorrect sample rate")
                if response.getheader("X-Audio-Format") != "pcm_s16le" or response.getheader("X-Audio-Channels") != "1":
                    raise RuntimeError("Eos returned an unexpected audio format")
                pcm = bytearray()
                first_s, audible_s = None, None
                scanned = 0
                while chunk := response.read1(4096):
                    arrived = time.perf_counter() - start
                    pcm.extend(chunk)
                    if first_s is None and len(pcm) >= 2:
                        first_s = arrived
                    while audible_s is None and len(pcm) - scanned >= 2 * HOP:
                        samples = struct.unpack_from(f"<{HOP}h", pcm, scanned)
                        if sum(s * s for s in samples) >= HOP * (32768 * 0.01) ** 2:
                            audible_s = arrived
                        scanned += 2 * HOP
                completed_s = time.perf_counter() - start
                status = response.trailers.get(STATUS_TRAILER) if response.trailers is not None else None
                cached = int(response.trailers.get(CACHED_TRAILER, "0")) if response.trailers is not None else 0
                want = len(line["prompt_tokens"]) if args.prefill_cache else 0
                if cached != want:
                    raise RuntimeError(f"Eos reported {cached}/{want} cached prompt tokens for {line['id']}")
                return pcm, first_s, completed_s, status, {
                    "cached_prompt_tokens": cached,
                    "first_audible_ms": audible_s * 1000 if audible_s is not None else None,
                }
            finally:
                connection.close()

        with args.eos.open("rb") as file:
            executable_hash = hashlib.file_digest(file, "sha256").hexdigest()
        benchmark(args, "eos_cpu_http" if args.device == "cpu" else f"eos_{args.device}_http", pack, synthesize, load, lambda: memory("VmHWM"), {
            "device": args.device,
            "first_audio_boundary": "first PCM sample read on localhost HTTP",
            "first_audible_boundary": "arrival of first 20 ms PCM frame with RMS at least -40 dBFS",
            "ready_process_rss_mib": memory("VmRSS"),
            "executable_sha256": executable_hash,
            "adapter": str(args.adapter) if args.adapter else None,
            "prefill_cache": {"source": cache_source, "entries": entries, "payload_bytes": payload_bytes},
            "first_chunk_frames": args.first_chunk_frames,
            "lm_package_bytes": args.lm.stat().st_size, "codec_bytes": args.codec.stat().st_size,
        })
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()


def upstream(args, pack):
    if hashlib.sha256((args.air / "tokenizer.json").read_bytes()).hexdigest() != pack["tokenizer_sha256"]:
        raise ValueError("reference tokenizer differs from the compiled voice pack")
    start = time.perf_counter()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = str(args.threads)
    import numpy as np
    import onnxruntime as ort
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    ort.disable_telemetry_events()
    tokenizer = AutoTokenizer.from_pretrained(args.air, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(args.air, local_files_only=True, dtype=torch.float32).eval()
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    codec = ort.InferenceSession(str(args.onnx), options, providers=["CPUExecutionProvider"])
    input_info, = codec.get_inputs()
    if input_info.type not in {"tensor(int32)", "tensor(int64)"}:
        raise ValueError(f"unexpected NeuCodec ONNX input {input_info.type}")
    code_dtype = np.int32 if input_info.type == "tensor(int32)" else np.int64
    vocab = tokenizer.get_vocab()
    speech = {vocab[f"<|speech_{code}|>"]: code for code in range(65536)}
    stop = vocab["<|SPEECH_GENERATION_END|>"]
    load = time.perf_counter() - start

    def sample_token(scores, step):
        if step < MIN_TOKENS:
            scores[stop] = -np.inf
        split = len(scores) - TOP_K
        floor = scores[np.argpartition(scores, split)[split]]
        above = np.flatnonzero(scores > floor)
        ties = np.flatnonzero(scores == floor)[:TOP_K - len(above)]
        ids = np.concatenate((above, ties))
        ids = ids[np.lexsort((ids, -scores[ids]))]
        selected = scores[ids].astype(np.float64)
        masses = np.cumsum(np.exp(selected - selected[0]))
        return int(ids[min(np.searchsorted(masses, speech_draw(step) * masses[-1], side="right"), len(ids) - 1)])

    @torch.inference_mode()
    def synthesize(line):
        start = time.perf_counter()
        first = None
        codes = pack["reference_codes"].copy()
        consumed = len(codes)
        tail, weights = np.empty(0, np.float32), np.empty(0, np.float32)
        chunks = []

        def emit(frames, final=False):
            nonlocal consumed, first, tail, weights
            left = max(consumed - HISTORY - OVERLAP, 0)
            right = min(consumed + frames + LOOKAHEAD + OVERLAP, len(codes))
            ids = np.asarray(codes[left:right], dtype=code_dtype)[None, None, :]
            audio = codec.run(None, {input_info.name: ids})[0].reshape(-1)
            missing = (right - left) * HOP - len(audio)
            if missing not in (0, HOP):
                raise RuntimeError(f"upstream NeuCodec returned {len(audio)} samples for {right-left} codes")
            # The published ONNX graph centers its iSTFT crop one half-hop
            # inside the native decoder at each end. Align the sample origin.
            onset = (consumed - left) * HOP - missing // 2
            count = min(frames * HOP, len(audio) - onset) if final else frames * HOP
            stop = onset + count + (0 if final else 2 * OVERLAP * HOP)
            segment = audio[onset:stop]
            if onset < 0 or count <= 0 or stop > len(audio) or not np.isfinite(segment).all():
                raise RuntimeError("invalid upstream waveform")
            t = np.arange(1, len(segment) + 1, dtype=np.float32) / (len(segment) + 1)
            window = np.minimum(t, 1 - t)
            weighted = window * segment
            n = min(len(tail), len(weighted))
            weighted[:n] += tail[:n]
            window[:n] += weights[:n]
            output = weighted[:count] / window[:count] * 32768
            pcm = np.copysign(np.floor(np.abs(output) + 0.5), output).clip(-32768, 32767).astype("<i2")
            chunks.append(pcm.tobytes())
            if first is None:
                first = time.perf_counter() - start
            tail, weights = weighted[count:], window[count:]
            consumed += frames

        prompt = line["prompt_tokens"]
        limit = min(args.max_tokens, min(lm.config.max_position_embeddings, 2048) - len(prompt))
        if limit <= 0:
            raise ValueError(f"upstream prompt too long for {line['id']}")
        tokens, cache, status = torch.tensor([prompt]), None, "limit"
        for step in range(limit):
            output = lm(input_ids=tokens, past_key_values=cache, use_cache=True, logits_to_keep=1)
            token = sample_token(output.logits[0, -1].numpy(), step)
            if token == stop:
                status = "end"
                break
            if token in speech:
                codes.append(speech[token])
                if len(codes) - consumed >= STEP + LOOKAHEAD:
                    emit(STEP)
            tokens, cache = torch.tensor([[token]]), output.past_key_values
        if consumed < len(codes):
            emit(len(codes) - consumed, final=True)
        return b"".join(chunks), first or 0, time.perf_counter() - start, status, {}

    benchmark(args, "upstream_torch_onnx_cpu", pack, synthesize, load,
              lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, {
                  "first_audio_boundary": "first PCM sample produced by an offline in-process reference",
                  "torch": str(torch.__version__), "transformers": transformers.__version__, "onnxruntime": ort.__version__,
                  "codec_bytes": args.onnx.stat().st_size,
              })


def compare(args):
    import numpy as np

    left_dir, right_dir = args.eos_results, args.upstream_results
    left, right = (json.loads((p / "report.json").read_text()) for p in (left_dir, right_dir))
    for field in ("pack_sha256", "threads", "max_tokens", "sample_rate", "sampling"):
        if left.get(field) != right.get(field):
            raise ValueError(f"cannot compare runs with different {field}")
    keys = [{(run["id"], run["repeat"]) for run in result["measurements"]} for result in (left, right)]
    if keys[0] != keys[1]:
        raise ValueError("cannot compare runs with different cues or trial counts")

    def load(path):
        with wave.open(str(path)) as audio:
            samples = np.frombuffer(audio.readframes(audio.getnframes()), "<i2")
        return samples.astype(np.float64)

    quality = []
    for trial in left["measurements"]:
        if trial["repeat"] != 0:
            continue
        file = trial["id"] + ".wav"
        x, y = (load(p / file) for p in (left_dir, right_dir))
        row = {
            "id": trial["id"], "text": trial["text"], "eos_wav": str(left_dir / file),
            "upstream_wav": str(right_dir / file),
            "eos_samples": len(x), "upstream_samples": len(y),
            "eos_rail_samples": int(np.count_nonzero((x == 32767) | (x == -32768))),
            "upstream_rail_samples": int(np.count_nonzero((y == 32767) | (y == -32768))),
        }
        if len(x) == len(y):
            error_power = float(np.mean((x - y) ** 2))
            signal_power = float(np.mean(y ** 2))
            row["pcm_exact"] = error_power == 0
            row["waveform_snr_db"] = 10 * math.log10(signal_power / error_power) if signal_power and error_power else None
        quality.append(row)

    metrics = ("load_seconds", "peak_process_rss_mib", "p50_first_audio_ms", "p95_first_audio_ms",
               "median_rtf", "audio_seconds_per_wall_second", "requests_hit_token_limit")
    json_write(args.out, {
        "metrics": {key: {"eos": left[key], "upstream": right[key]} for key in metrics},
        "paired_clips": quality,
        "first_audio_boundary": {"eos": left["first_audio_boundary"], "upstream": right["first_audio_boundary"]},
    })
    print(args.out)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="engine", required=True)
    for engine in ("eos", "upstream"):
        bench = sub.add_parser(engine)
        bench.add_argument("--voice-pack", required=True, type=Path)
        bench.add_argument("--out", required=True, type=Path)
        bench.add_argument("--threads", type=int, default=6, choices=range(1, 9))
        bench.add_argument("--cue", action="append")
        bench.add_argument("--max-tokens", type=int, default=384, choices=range(1, 2048), metavar="N")
        bench.add_argument("--repeats", type=int, default=1)
        for flag in (("eos", "lm", "codec") if engine == "eos" else ("air", "onnx")):
            bench.add_argument("--" + flag, required=True, type=Path)
        if engine == "eos":
            bench.add_argument("--device", default="cpu", choices=("cpu", "cuda", "auto"))
            bench.add_argument("--prefill-cache", type=Path)
            bench.add_argument("--adapter", type=Path, help="native .needle or PEFT adapter path")
            bench.add_argument("--first-chunk-frames", type=int, default=STEP, choices=range(1, STEP + 1))
    quality = sub.add_parser("compare", help="Compare timing, memory and paired 24 kHz WAVs")
    quality.add_argument("--eos-results", required=True, type=Path)
    quality.add_argument("--upstream-results", required=True, type=Path)
    quality.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.engine == "compare":
        compare(args)
        return
    if args.repeats < 1:
        cli.error("--repeats must be positive")
    if not Path("/proc/self/status").exists():
        cli.error("use Linux for comparable process peak RSS measurements")
    pack = json.loads(args.voice_pack.read_text())
    (native if args.engine == "eos" else upstream)(args, pack)


if __name__ == "__main__":
    main()
