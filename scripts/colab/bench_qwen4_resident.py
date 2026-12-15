"""Compare Eos Qwen4 resident expert layouts in one A100 Colab runtime."""

import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


MODEL = "qwen4-35b-a3b"
REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
FOUNDRY = "1aI1cwu1UG42dZ3r3zzibyurQZx1zsaBQ"
EXPERT_BYTES = {"q4": 18119393280, "tq3": 12331253760}
TQ3_LAYOUT = "tq3g128-v1"
TQ3_FILE_BYTES = {"gate-up": 218103808, "down": 109051904}
SEED = 42
ARC_URL = "https://huggingface.co/datasets/tinyBenchmarks/tinyAI2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet"
ARC_SHA256 = "2f6a8fe248a548e80c7e984c4d301b825086ccff025ad345e6096667ce4f860f"
WIKI_URL = "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/test-00000-of-00001.parquet"
WIKI_SHA256 = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
SPEED_CASES = (
    ("travel", "A traveler starting in Paris can reach Rome by taking a train. The simplest way to plan the route is", 24),
    ("science", "When light passes from air into water, its direction changes. This effect is called refraction. A useful way to explain why it happens is", 24),
    ("code", "The following Go function performs a binary search on a sorted slice. It returns the index of target, or -1 if target is absent.\n\nfunc binarySearch(values []int, target int) int {\n", 24),
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_file(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def tq3_manifest(directory):
    files = []
    for layer in range(40):
        for matrix, expected in TQ3_FILE_BYTES.items():
            path = directory / f"layer-{layer:02d}-{matrix}.{TQ3_LAYOUT}"
            if path.stat().st_size != expected:
                raise RuntimeError(f"Wrong size for {path.name}, expected {expected} bytes")
            files.append({"name": path.name, "bytes": expected, "sha256": digest(path)})
    return {"format": TQ3_LAYOUT, "base_model": "Qwen/Qwen4-35B-A3B", "base_revision": REVISION,
            "layers": 40, "experts_per_layer": 256, "experts_per_token": 8, "hidden_size": 2048, "expert_width": 512,
            "weight_bits": 3, "group_size": 128, "norm_bytes_on_disk": 4, "compact_norm_bytes_in_vram": 1,
            "rotation_rounds": 3, "rotation_seed": 42, "bytes_on_disk": sum(file["bytes"] for file in files),
            "compact_bytes_in_vram": EXPERT_BYTES["tq3"], "files": files}


def parquet_rows(work, name, url, checksum):
    import pyarrow.parquet as parquet

    path = work / name
    if not path.is_file() or digest(path) != checksum:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != checksum:
            raise RuntimeError(f"Dataset checksum mismatch for {name}")
        path.write_bytes(data)
    return parquet.read_table(path).to_pylist()


def benchmark_tasks(work, arc_limit=100, wiki_limit=12):
    work.mkdir(parents=True, exist_ok=True)
    rows = parquet_rows(work, "tinyarc.parquet", ARC_URL, ARC_SHA256)
    if len(rows) != 100 or not 1 <= arc_limit <= len(rows):
        raise RuntimeError(f"Expected 100 tinyARC questions, got {len(rows)}")
    arc = []
    for row in sorted(rows, key=lambda row: row["id"])[:arc_limit]:
        choices = row["choices"]
        labels = [chr(ord("A") + i) for i in range(len(choices["text"]))]
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(labels, choices["text"], strict=True))
        arc.append({"id": row["id"], "input": f"Question: {row['question']}\n{options}\nAnswer:",
                    "choices": [" " + letter for letter in labels], "answer": choices["label"].index(row["answerKey"])})

    rows = parquet_rows(work, "wikitext.parquet", WIKI_URL, WIKI_SHA256)
    excerpts = []
    for index, row in enumerate(rows):
        words = re.findall(r"\S+\s*", row["text"].strip())
        if len(words) >= 96:
            excerpts.append({"id": index, "input": "".join(words[:96]).rstrip()})
    wiki = random.Random(SEED).sample(excerpts, wiki_limit)
    manifest = {"arc_rows": [row["id"] for row in arc], "wiki_rows": [row["id"] for row in wiki],
                "tinyarc_sha256": ARC_SHA256, "wikitext_sha256": WIKI_SHA256, "wiki_words_per_excerpt": 96,
                "prompt_and_excerpt_sha256": hashlib.sha256(json.dumps([arc, wiki], ensure_ascii=False).encode()).hexdigest(),
                "seed": SEED}
    return arc, wiki, manifest


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def prepare_cache(binary, cache, output, env, progress):
    receipt = output / "prepare.json"
    log = output / "prepare.log"
    started = time.monotonic()
    with receipt.open("w") as result, log.open("w") as logs:
        proc = subprocess.Popen([str(binary), "qwen4", "prepare", "--cache", str(cache), "--expert-formats", "q4,tq3",
                                 "--ngram-on-disk"], env=env, stdout=result, stderr=logs)
    try:
        while proc.poll() is None:
            try:
                proc.wait(timeout=45)
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - started
                lines = log.read_text().splitlines()
                progress("prepare", elapsed_seconds=round(elapsed), detail=lines[-1] if lines else "opening checkpoint")
                if elapsed >= 5400:
                    raise RuntimeError("Checkpoint preparation exceeded 90 minutes")
        if proc.returncode:
            raise RuntimeError(f"Checkpoint preparation exited {proc.returncode}\n{log.read_text()[-2000:]}")
    finally:
        stop_process(proc)
    return json.loads(receipt.read_text())


def gpu_snapshot():
    output = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=name,uuid,memory.used,memory.total,driver_version",
         "--format=csv,noheader,nounits"], text=True, timeout=10)
    name, uuid, used, total, driver = output.strip().split(", ")
    return {"name": name, "uuid": uuid, "used_mib": int(used), "total_mib": int(total), "driver": driver}


def request(base, path, data=None):
    payload = None if data is None else json.dumps({"model": MODEL, **data}).encode()
    req = urllib.request.Request(base + path, data=payload, headers={"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=300)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"{path} returned HTTP {exc.code}: {exc.read().decode()}") from exc


def model_info(base):
    with request(base, "/v1/info") as response:
        return next(model for model in json.load(response)["lms"] if model["alias"] == MODEL)


def score(base, text, choices=None):
    body = {"input": text}
    if choices is not None:
        body["continuations"] = choices
    with request(base, "/v1/score", body) as response:
        if response.headers.get("X-Eos-Backend") != "cuda_resident":
            raise RuntimeError("Scoring left the resident CUDA backend")
        result = json.load(response)
    values = result["logprobs"]
    expected = len(choices) if choices is not None else result["input_tokens"] - 1
    if expected < 1 or len(values) != expected or not all(math.isfinite(x) and x <= 0 for x in values):
        raise RuntimeError("Invalid next-token scores from Eos")
    return values, result["input_tokens"]


def stream_completion(base, prompt, count, packing):
    started = time.perf_counter()
    first = None
    parts, usage, finish = [], None, None
    with request(base, "/v1/completions", {"prompt": prompt, "max_tokens": count, "temperature": 0, "stream": True}) as reply:
        if not reply.headers["Content-Type"].startswith("text/event-stream") or \
                reply.headers.get("X-Eos-Backend") != "cuda_resident" or \
                reply.headers.get("X-Eos-Expert-Packing") != packing:
            raise RuntimeError(f"Expected a resident {packing} SSE response")
        done = False
        for raw in reply:
            line = raw.decode().strip()
            if line == "data: [DONE]":
                done = True
                break
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            choice = event["choices"][0]
            if choice["text"]:
                if first is None:
                    first = time.perf_counter()
                parts.append(choice["text"])
            if choice["finish_reason"] is not None:
                usage, finish = event["usage"], choice["finish_reason"]
    ended = time.perf_counter()
    if not done or not usage or first is None:
        raise RuntimeError("Incomplete HTTP stream")
    decode_seconds = ended - first
    return {"usage": usage, "chunks": len(parts), "finish": finish, "text": "".join(parts),
            "ttft_seconds": first - started, "total_seconds": ended - started,
            "decode_tokens_per_second": (usage["completion_tokens"] - 1) / decode_seconds}


def check_resident(info, packing, batches, layers=40):
    stats = info["expert_stats"]
    if (info["num_hidden_layers"], info["weight_format"], info["expert_storage"], info["active_backend"]) != (
            layers, packing, "gpu", "cuda_resident"):
        raise RuntimeError(f"Unexpected served model {info}")
    expected = EXPERT_BYTES[packing]
    if stats["resident_expert_bytes"] != expected or stats["startup_expert_bytes_uploaded"] != expected or stats["expert_bytes_uploaded"] != 0:
        raise RuntimeError(f"Invalid resident weight transfer counters {stats}")
    if packing == "tq3" and stats.get("tq3_norm_bytes") != 1:
        raise RuntimeError("TQ3 must use 8-bit norms in this comparison")
    if stats["expert_batches"] != batches or stats["expert_evaluations"] != batches * 8:
        raise RuntimeError(f"Expected {batches} routed batches and eight experts per batch: {stats}")
    return stats


def run_variant(binary, cache, output, env, packing, arc, wiki, device, publish, progress, trials=3, keep_running=False):
    command = [str(binary), "serve", "--listen", "127.0.0.1:0", "--warmup=false", "--qwen4-cache", str(cache),
               "--qwen4-expert-format", packing, "--qwen4-expert-storage", "gpu", "--qwen4-dense-format", "q4"]
    if packing == "tq3":
        command += ["--qwen4-tq3-norm-bytes", "1"]
    log = output / f"{packing}-server.log"
    before = gpu_snapshot()
    if before["uuid"] != device["uuid"] or before["used_mib"] > device["used_mib"] + 256:
        raise RuntimeError(f"GPU changed or is still occupied: {before}")
    vram = []
    stopped = threading.Event()

    def sample_memory():
        while not stopped.is_set():
            try:
                vram.append(gpu_snapshot()["used_mib"])
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
            stopped.wait(0.5)

    monitor = threading.Thread(target=sample_memory, daemon=True)
    monitor.start()
    proc = None
    completed = False
    phases = {"arc": [], "wiki": [], "speed": []}
    try:
        progress(f"{packing}-load", gpu_before=before)
        start = time.perf_counter()
        with log.open("w") as stream:
            proc = subprocess.Popen(command, env=env, stdout=stream, stderr=stream)
        while True:
            line = re.search(r"HTTP listening on (http://127\.0\.0\.1:\d+)", log.read_text())
            if line:
                base = line.group(1)
                break
            if proc.poll() is not None or time.perf_counter() - start > 600:
                raise RuntimeError(log.read_text()[-2000:])
            time.sleep(0.5)
        load_time = time.perf_counter() - start
        loaded = gpu_snapshot()
        initial = check_resident(model_info(base), packing, 0)

        progress(f"{packing}-speed", resident_expert_bytes=initial["resident_expert_bytes"], loaded_vram_mib=loaded["used_mib"])
        processed = 0
        for name, prompt, count in SPEED_CASES:
            for trial in range(trials + 1):
                item = stream_completion(base, prompt, count, packing)
                usage = item["usage"]
                processed += usage["prompt_tokens"] + usage["completion_tokens"] - 1
                if trial:
                    phases["speed"].append({"id": name, "trial": trial, "requested_tokens": count, **item})
        speed_stats = check_resident(model_info(base), packing, processed * 40)
        speed_file = output / f"{packing}-speed.json"
        json_file(speed_file, {"load_seconds": load_time, "loaded_gpu": loaded, "cases": phases["speed"], "expert_stats": speed_stats})
        publish(speed_file)

        for name, rows in (("arc", arc), ("wiki", wiki)):
            progress(f"{packing}-{name}", done=0, total=len(rows))
            for done, task in enumerate(rows, 1):
                values, count = score(base, task["input"], task.get("choices"))
                result = {"id": task["id"], "input_tokens": count}
                if name == "arc":
                    correct = task["answer"]
                    best = max(range(len(values)), key=values.__getitem__)
                    maximum = max(values)
                    normalizer = maximum + math.log(math.fsum(math.exp(x - maximum) for x in values))
                    result.update(answer=correct, predicted=best, correct=best == correct, logprobs=values,
                                  answer_choice_nll=normalizer - values[correct])
                    processed += count
                else:
                    result.update(scored_tokens=len(values), nll=-math.fsum(values))
                    processed += len(values)
                phases[name].append(result)
                if done % 10 == 0 or done == len(rows):
                    progress(f"{packing}-{name}", done=done, total=len(rows))

        final_stats = check_resident(model_info(base), packing, processed * 40)
        rss = Path(f"/proc/{proc.pid}/status").read_text().splitlines()
        report = {"packing": packing, "gpu_before": before, "gpu_after_load": loaded, "gpu_after": gpu_snapshot(),
                  "peak_sampled_vram_mib": max([before["used_mib"], loaded["used_mib"], *vram]), "vram_samples": len(vram),
                  "peak_process_rss_kib": int(next(line for line in rss if line.startswith("VmHWM:")).split()[1]),
                  "load_seconds": load_time, "startup_stats": initial, "stats_after_speed": speed_stats, "final_stats": final_stats,
                  **phases}
        file = output / f"{packing}-report.json"
        json_file(file, report)
        publish(file)
        publish(log)
        completed = True
        return report, proc, base
    finally:
        stopped.set()
        monitor.join(timeout=12)
        if not (completed and keep_running):
            stop_process(proc)
        if not completed and any(phases.values()):
            file = output / f"{packing}-partial.json"
            json_file(file, phases)
            publish(file)
        if not completed and log.is_file():
            publish(log)


def compare(q4, tq3):
    measures = {}
    for report in (q4, tq3):
        arc = report["arc"]
        wiki = report["wiki"]
        wiki_tokens = sum(row["scored_tokens"] for row in wiki)
        nll = math.fsum(row["nll"] for row in wiki) / wiki_tokens
        measures[report["packing"]] = {"arc_correct": sum(row["correct"] for row in arc), "arc_total": len(arc),
                                       "arc_accuracy": statistics.mean(row["correct"] for row in arc),
                                       "arc_mean_choice_nll": statistics.mean(row["answer_choice_nll"] for row in arc),
                                       "wiki_scored_tokens": wiki_tokens, "wiki_mean_nll": nll, "wiki_perplexity": math.exp(nll),
                                       "startup_seconds": report["load_seconds"], "peak_sampled_vram_mib": report["peak_sampled_vram_mib"],
                                       "peak_process_rss_kib": report["peak_process_rss_kib"],
                                       "resident_expert_bytes": report["final_stats"]["resident_expert_bytes"],
                                       "runtime_expert_bytes_uploaded": report["final_stats"]["expert_bytes_uploaded"]}
    arc_pairs = list(zip(q4["arc"], tq3["arc"], strict=True))
    wiki_pairs = list(zip(q4["wiki"], tq3["wiki"], strict=True))
    if any((a["id"], a["input_tokens"], a["answer"]) != (b["id"], b["input_tokens"], b["answer"]) for a, b in arc_pairs) or \
            any((a["id"], a["scored_tokens"]) != (b["id"], b["scored_tokens"]) for a, b in wiki_pairs):
        raise RuntimeError("Quality inputs differ between packed models")
    q4_only = sum(a["correct"] and not b["correct"] for a, b in arc_pairs)
    tq3_only = sum(b["correct"] and not a["correct"] for a, b in arc_pairs)
    discordant = q4_only + tq3_only
    p_value = min(1.0, 2 * sum(math.comb(discordant, k) for k in range(min(q4_only, tq3_only) + 1)) / 2**discordant)
    speed_pairs = []
    for a, b in zip(q4["speed"], tq3["speed"], strict=True):
        if (a["id"], a["trial"], a["usage"]["prompt_tokens"], a["requested_tokens"]) != (
                b["id"], b["trial"], b["usage"]["prompt_tokens"], b["requested_tokens"]):
            raise RuntimeError("Speed inputs differ between packed models")
        if a["usage"]["completion_tokens"] == a["requested_tokens"] == b["usage"]["completion_tokens"]:
            speed_pairs.append((a, b))
    for i, packing in enumerate(("q4", "tq3")):
        measures[packing]["median_warm_speed"] = ({metric: statistics.median(pair[i][metric] for pair in speed_pairs)
                                                    for metric in ("ttft_seconds", "total_seconds", "decode_tokens_per_second")}
                                                   if speed_pairs else None)
    return {"measures": measures, "matched_full_length_speed_trials": len(speed_pairs),
            "all_speed_trials_per_variant": len(q4["speed"]), "arc_q4_only_correct": q4_only, "arc_tq3_only_correct": tq3_only,
            "arc_exact_mcnemar_p": p_value, "arc_prediction_agreement": statistics.mean(a["predicted"] == b["predicted"] for a, b in arc_pairs),
            "tq3_minus_q4_arc_accuracy_points": 100 * (tq3_only - q4_only) / len(arc_pairs),
            "tq3_minus_q4_wiki_nll_per_token": measures["tq3"]["wiki_mean_nll"] - measures["q4"]["wiki_mean_nll"],
            "vram_mib_saved": measures["q4"]["peak_sampled_vram_mib"] - measures["tq3"]["peak_sampled_vram_mib"]}


def run_colab_benchmark(binary_id, binary_sha256, previous_server=None):
    import httplib2
    from google.auth import default
    from google.colab import auth
    from google_auth_httplib2 import AuthorizedHttp
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload

    if platform.machine() != "x86_64":
        raise RuntimeError("Use an x86_64 A100 Colab runtime")
    device = gpu_snapshot()
    if "A100" not in device["name"]:
        raise RuntimeError(f"Select A100 before starting this matched run. Found {device['name']}")
    print(f"EOS_QWEN4_AB connected to {device['name']}. Authorize Drive if prompted.", flush=True)
    auth.authenticate_user()
    credentials, _ = default()
    drive = build("drive", "v3", http=AuthorizedHttp(credentials, http=httplib2.Http(timeout=90)), cache_discovery=False)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
    work = Path("/content/eos-qwen4-native-t4")
    cache = work / "weights"
    output = work / "a100-expert-ab" / stamp
    output.mkdir(parents=True)

    def folder(name, parent):
        files = drive.files().list(q=f"'{parent}' in parents and name = '{name}' and trashed = false and mimeType = 'application/vnd.google-apps.folder'",
                                   fields="files(id)", pageSize=1).execute(num_retries=3)["files"]
        if files:
            return files[0]["id"]
        return drive.files().create(body={"name": name, "parents": [parent], "mimeType": "application/vnd.google-apps.folder"},
                                    fields="id").execute(num_retries=3)["id"]

    run_id = folder(stamp, folder("qwen4-a100-expert-ab", FOUNDRY))
    report_url = "https://drive.google.com/drive/folders/" + run_id
    uploaded = {}

    def publish(path):
        data = MediaFileUpload(str(path), resumable=False)
        if path.name in uploaded:
            drive.files().update(fileId=uploaded[path.name], media_body=data).execute(num_retries=3)
        else:
            uploaded[path.name] = drive.files().create(body={"name": path.name, "parents": [run_id]}, media_body=data,
                                                        fields="id").execute(num_retries=3)["id"]

    def progress(stage, **details):
        message = {"stage": stage, "runtime": "eos_go", "reports": report_url, **details}
        print("EOS_QWEN4_AB " + json.dumps(message), flush=True)
        path = output / "status.json"
        json_file(path, message)
        publish(path)

    running = None
    preparation = None
    try:
        progress("setup", gpu=device)
        binary = work / "eos-qwen4-a100-benchmark-linux-amd64"
        if not binary.is_file() or digest(binary) != binary_sha256:
            path = binary.with_suffix(".part")
            with path.open("wb") as stream:
                download = MediaIoBaseDownload(stream, drive.files().get_media(fileId=binary_id), chunksize=8 << 20)
                done = False
                while not done:
                    _, done = download.next_chunk(num_retries=3)
            if digest(path) != binary_sha256:
                raise RuntimeError("Eos executable checksum mismatch")
            path.replace(binary)
        binary.chmod(0o755)
        arc, wiki, manifest = benchmark_tasks(work / "benchmark-data")
        existed = (cache / REVISION / "layer-00-gate-up.q4g64").is_file()
        cpu_count = len(os.sched_getaffinity(0))
        env = dict(os.environ, GOMEMLIMIT="8GiB", GOMAXPROCS=str(cpu_count))
        progress("prepare", reused_q4_cache=existed)
        receipt = output / "prepare.json"
        log = output / "prepare.log"
        try:
            preparation = prepare_cache(binary, cache, output, env, progress)
        finally:
            if log.is_file():
                publish(log)
        if preparation["revision"] != REVISION or not preparation["ngram_on_disk"]:
            raise RuntimeError(f"Unexpected preparation receipt {preparation}")
        publish(receipt)
        progress("hash-tq3-bank")
        bank_manifest = output / "tq3-manifest.json"
        json_file(bank_manifest, tq3_manifest(cache / REVISION))
        publish(bank_manifest)

        stop_process(previous_server)
        idle = gpu_snapshot()
        deadline = time.monotonic() + 15
        while idle["used_mib"] > 512 and time.monotonic() < deadline:
            time.sleep(0.5)
            idle = gpu_snapshot()
        if idle["used_mib"] > 512 or idle["uuid"] != device["uuid"]:
            raise RuntimeError(f"The A100 is occupied or changed: {idle}")

        q4, _, _ = run_variant(binary, cache, output, env, "q4", arc, wiki, idle, publish, progress)
        tq3, running, base = run_variant(binary, cache, output, env, "tq3", arc, wiki, idle, publish, progress, keep_running=True)
        report = {"runtime": "eos_go", "gpu": idle, "dense_format": "q4", "expert_storage": "gpu", "tq3_norm_bytes": 1,
                  "go_max_procs": cpu_count, "revision": REVISION, "executable_sha256": binary_sha256,
                  "preparation": preparation, "test_inputs": manifest, "tq3_manifest_sha256": digest(bank_manifest), "reports": report_url,
                  "format_order": ["q4", "tq3"], **compare(q4, tq3)}
        path = output / "comparison.json"
        json_file(path, report)
        publish(path)
        progress("complete", **report["measures"])
        print(json.dumps(report, indent=2), flush=True)
        print(f"TQ3 Eos is serving at {base} inside this Colab VM.", flush=True)
        return running, base, report
    except BaseException as exc:
        stop_process(running)
        progress("failed", error=str(exc), preparation=preparation)
        raise
