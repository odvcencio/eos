#!/usr/bin/env python3
"""Reproducible OpenAI-compatible serving benchmark suite for Eos."""

import argparse
import json
import math
import random
import sys
import threading
import time
import urllib.error
import urllib.request


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = min(len(s) - 1, lo + 1)
    frac = rank - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def run_open_loop(chat_url: str, model_id: str, args) -> dict:
    rng = random.Random(args.seed)
    prompts = [
        "List three differences between TCP and UDP in concise bullet points.",
        "Write a concise Go function that checks whether a string is a palindrome.",
        "Summarize why KV cache quantization unlocks longer LLM context windows.",
        "Explain how RoPE positional encoding represents relative token distance.",
    ]
    rate = max(1e-6, float(args.arrival_rate))
    duration = max(0.01, float(args.duration))
    lock = threading.Lock()
    records = []
    errors = []
    threads = []

    t_start = time.perf_counter()
    t_end = t_start + duration
    next_send = t_start
    idx = 0

    def send_one(req_idx: int, scheduled_t: float):
        prompt = prompts[req_idx % len(prompts)]
        try:
            res = http_post_sse(chat_url, {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": args.max_tokens,
            })
            es = res["eos_stats"] or {}
            gen_toks = int(es.get("generated_tokens") or res["chunks"] or 0)
            ttft_ms = float(res["ttft_ms"])
            e2e_ms = float(res["total_ms"])
            tpot_ms = (e2e_ms - ttft_ms) / max(1, gen_toks - 1) if gen_toks > 1 else 0.0
            with lock:
                records.append({
                    "idx": req_idx,
                    "scheduled_s": round(scheduled_t - t_start, 4),
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "e2e_ms": e2e_ms,
                    "generated_tokens": gen_toks,
                })
        except Exception as exc:
            with lock:
                errors.append({"idx": req_idx, "error": str(exc)})

    while next_send < t_end:
        now = time.perf_counter()
        if next_send > now:
            time.sleep(next_send - now)
        th = threading.Thread(target=send_one, args=(idx, next_send), daemon=False)
        th.start()
        threads.append(th)
        idx += 1
        next_send += rng.expovariate(rate)

    for th in threads:
        th.join()
    wall_s = max(1e-6, time.perf_counter() - t_start)

    ttfts = [r["ttft_ms"] for r in records]
    tpots = [r["tpot_ms"] for r in records if r["generated_tokens"] > 1]
    e2es = [r["e2e_ms"] for r in records]
    total_toks = sum(r["generated_tokens"] for r in records)
    ok_count = len(records)

    summary = {
        "mode": "open-loop",
        "url": chat_url,
        "model": model_id,
        "target_arrival_rate_rps": rate,
        "duration_s": duration,
        "wall_s": round(wall_s, 3),
        "dispatched": idx,
        "completed": ok_count,
        "errors": len(errors),
        "achieved_rps": round(ok_count / wall_s, 3),
        "agg_tok_s": round(total_toks / wall_s, 2),
        "total_tokens": total_toks,
        "ttft_ms": {
            "p50": round(percentile(ttfts, 50), 2),
            "p95": round(percentile(ttfts, 95), 2),
            "p99": round(percentile(ttfts, 99), 2),
        },
        "tpot_ms": {
            "p50": round(percentile(tpots, 50), 2),
            "p95": round(percentile(tpots, 95), 2),
            "p99": round(percentile(tpots, 99), 2),
        },
        "e2e_ms": {
            "p50": round(percentile(e2es, 50), 2),
            "p95": round(percentile(e2es, 95), 2),
            "p99": round(percentile(e2es, 99), 2),
        },
        "error_details": errors[:20],
    }
    print(f"### Eos Open-Loop Serving Benchmark — `{model_id}` ({chat_url})\n")
    print("| Metric | Value |")
    print("| --- | --- |")
    print(f"| Target / Achieved req/s | `{rate:.2f}` / **{summary['achieved_rps']:.3f} req/s** ({ok_count}/{idx} ok, {len(errors)} errs) |")
    print(f"| Aggregate throughput | **{summary['agg_tok_s']:.2f} tok/s** ({total_toks} tok in {wall_s:.2f}s) |")
    print(f"| TTFT p50 / p95 / p99 | `{summary['ttft_ms']['p50']} / {summary['ttft_ms']['p95']} / {summary['ttft_ms']['p99']} ms` |")
    print(f"| TPOT p50 / p95 / p99 | `{summary['tpot_ms']['p50']} / {summary['tpot_ms']['p95']} / {summary['tpot_ms']['p99']} ms` |")
    print(f"| E2E p50 / p95 / p99 | `{summary['e2e_ms']['p50']} / {summary['e2e_ms']['p95']} / {summary['e2e_ms']['p99']} ms` |")
    return summary


def base_root(url: str) -> str:
    u = url.rstrip("/")
    return u[:-3] if u.endswith("/v1") else u


def http_get_json(url: str, timeout: float = 15.0):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict, timeout: float = 120.0):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, (time.perf_counter() - t0) * 1000.0


def http_post_sse(url: str, payload: dict, timeout: float = 120.0):
    payload = dict(payload, stream=True)
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    ttft_ms = None
    chunks = 0
    text_parts = []
    eos_stats = None
    finish_reason = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            item = line[5:].strip()
            if item == "[DONE]":
                break
            try:
                ev = json.loads(item)
            except json.JSONDecodeError:
                continue
            if ev.get("eos_stats"):
                eos_stats = ev["eos_stats"]
            choices = ev.get("choices") or []
            if choices:
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                txt = delta.get("content")
                if txt:
                    if ttft_ms is None:
                        ttft_ms = (time.perf_counter() - t0) * 1000.0
                    chunks += 1
                    text_parts.append(txt)
    total_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "text": "".join(text_parts),
        "chunks": chunks,
        "ttft_ms": ttft_ms if ttft_ms is not None else total_ms,
        "total_ms": total_ms,
        "eos_stats": eos_stats or {},
        "finish_reason": finish_reason,
    }


def validate_schema(val, schema) -> tuple[bool, str]:
    stype = schema.get("type")
    if "enum" in schema:
        if val not in schema["enum"]:
            return False, f"{val!r} not in enum {schema['enum']!r}"
    if stype == "object":
        if not isinstance(val, dict):
            return False, f"expected object, got {type(val).__name__}"
        props = schema.get("properties") or {}
        for req in schema.get("required") or []:
            if req not in val:
                return False, f"missing required key {req!r}"
        if schema.get("additionalProperties") is False:
            extra = set(val.keys()) - set(props.keys())
            if extra:
                return False, f"unexpected keys {sorted(extra)}"
        for k, v in val.items():
            if k in props:
                ok, msg = validate_schema(v, props[k])
                if not ok:
                    return False, f"{k}: {msg}"
        return True, ""
    if stype == "array":
        if not isinstance(val, list):
            return False, f"expected array, got {type(val).__name__}"
        if "items" in schema:
            for i, elem in enumerate(val):
                ok, msg = validate_schema(elem, schema["items"])
                if not ok:
                    return False, f"[{i}]: {msg}"
        return True, ""
    if stype == "string":
        return (isinstance(val, str), f"expected string, got {type(val).__name__}")
    if stype == "integer":
        return (isinstance(val, int) and not isinstance(val, bool), f"expected integer, got {type(val).__name__}")
    if stype == "number":
        return (isinstance(val, (int, float)) and not isinstance(val, bool), f"expected number, got {type(val).__name__}")
    if stype == "boolean":
        return (isinstance(val, bool), f"expected boolean, got {type(val).__name__}")
    if stype == "null":
        return (val is None, f"expected null, got {type(val).__name__}")
    return True, ""


def make_long_prefix(approx_tokens: int = 2400) -> str:
    lines = []
    for i in range(1, 200):
        lines.append(
            f"record_{i:03d}: module=service_{i % 7} region=us-west-{i % 4} "
            f"latency_ms={10 + (i * 17) % 90} status=healthy checksum={i * 2654435761 & 0xFFFF:04x}"
        )
        if len(" ".join(lines)) >= approx_tokens * 4:
            break
    return "Reference telemetry table:\n" + "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="Eos OpenAI-compatible serving benchmark suite")
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1", help="Base OpenAI API URL")
    ap.add_argument("--model", default="", help="Model ID (auto-detected from /v1/models if empty)")
    ap.add_argument("--concurrency", type=int, default=4, help="Concurrent requests for batching test")
    ap.add_argument("--max-tokens", type=int, default=96, help="Max tokens per generation")
    ap.add_argument("--mode", choices=["closed-loop", "open-loop"], default="closed-loop", help="Benchmark mode")
    ap.add_argument("--arrival-rate", type=float, default=1.0, help="Poisson arrival rate in req/s for open-loop mode")
    ap.add_argument("--duration", type=float, default=30.0, help="Dispatch duration in seconds for open-loop mode")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed for open-loop inter-arrival schedule")
    ap.add_argument("--json-out", default="", help="Optional path to write full JSON results")
    args = ap.parse_args()

    v1 = args.url.rstrip("/")
    if not v1.endswith("/v1"):
        v1 = v1 + "/v1"
    root = base_root(v1)
    chat_url = v1 + "/chat/completions"

    if args.mode == "open-loop":
        models = http_get_json(v1 + "/models")
        model_id = args.model
        if not model_id:
            data = models.get("data") or []
            if not data:
                print("error: /v1/models returned no models", file=sys.stderr)
                return 1
            model_id = data[0]["id"]
        results = run_open_loop(chat_url, model_id, args)
        if args.json_out:
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        return 0

    results = {"url": v1, "concurrency": args.concurrency, "max_tokens": args.max_tokens}

    # 1. Probe /healthz + /v1/models
    health0 = http_get_json(root + "/healthz")
    models = http_get_json(v1 + "/models")
    model_id = args.model
    if not model_id:
        data = models.get("data") or []
        if not data:
            print("error: /v1/models returned no models", file=sys.stderr)
            return 1
        model_id = data[0]["id"]
    results["model"] = model_id
    results["health_before"] = health0

    # 2. Single-stream SSE
    single = http_post_sse(chat_url, {
        "model": model_id,
        "messages": [{"role": "user", "content": "Explain in one clear paragraph how continuous batching improves GPU utilization during LLM decoding."}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
    })
    es = single["eos_stats"]
    single_gen = es.get("generated_tokens") or single["chunks"]
    single_dec_tps = es.get("decode_tok_per_sec") or (single_gen / max(0.001, (single["total_ms"] - single["ttft_ms"]) / 1000.0))
    single_total_tps = single_gen / max(0.001, single["total_ms"] / 1000.0)
    results["single_stream"] = {
        "ttft_ms": round(single["ttft_ms"], 1),
        "total_ms": round(single["total_ms"], 1),
        "generated_tokens": single_gen,
        "decode_tok_s": round(single_dec_tps, 2),
        "e2e_tok_s": round(single_total_tps, 2),
        "spec_rounds": es.get("spec_rounds", 0),
        "mean_commits_per_round": round(es.get("mean_commits_per_round", 0.0), 2),
    }

    # 3. Multi-turn >2K prefix cache
    prefix = make_long_prefix(2400)
    p1 = http_post_sse(chat_url, {
        "model": model_id,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": "What is the status of record_007? Answer in one short sentence."},
        ],
        "temperature": 0,
        "max_tokens": 32,
    })
    p2 = http_post_sse(chat_url, {
        "model": model_id,
        "messages": [
            {"role": "system", "content": prefix},
            {"role": "user", "content": "What is the status of record_007? Answer in one short sentence."},
            {"role": "assistant", "content": p1["text"] or "record_007 is healthy."},
            {"role": "user", "content": "What is the latency_ms of record_008? Answer in one short sentence."},
        ],
        "temperature": 0,
        "max_tokens": 32,
    })
    cached = (p2["eos_stats"] or {}).get("prefix_cached_tokens", 0)
    speedup = p1["ttft_ms"] / max(1.0, p2["ttft_ms"])
    results["prefix_cache"] = {
        "prompt_tokens_t1": (p1["eos_stats"] or {}).get("prompt_tokens", 0),
        "prompt_tokens_t2": (p2["eos_stats"] or {}).get("prompt_tokens", 0),
        "prefix_cached_tokens": cached,
        "cold_ttft_ms": round(p1["ttft_ms"], 1),
        "warm_ttft_ms": round(p2["ttft_ms"], 1),
        "ttft_speedup": round(speedup, 2),
    }

    # 4. Concurrent continuous batching
    health_pre_batch = http_get_json(root + "/healthz")
    steps_before = int(health_pre_batch.get("total_batched_steps", 0))
    n = max(1, args.concurrency)
    barrier = threading.Barrier(n)
    prompts = [
        "List three differences between TCP and UDP in concise bullet points.",
        "Write a concise Go function that checks whether a string is a palindrome.",
        "Summarize why KV cache quantization unlocks longer LLM context windows.",
        "Explain how RoPE positional encoding represents relative token distance.",
    ]
    out_slots = [None] * n
    errs = [None] * n

    def worker(i: int):
        try:
            barrier.wait(timeout=10.0)
            body, ms = http_post_json(chat_url, {
                "model": model_id,
                "messages": [{"role": "user", "content": prompts[i % len(prompts)]}],
                "temperature": 0,
                "max_tokens": args.max_tokens,
            })
            usage = body.get("usage") or {}
            out_slots[i] = {
                "completion_tokens": int(usage.get("completion_tokens", 0)),
                "ms": ms,
                "eos_stats": body.get("eos_stats") or {},
            }
        except Exception as exc:
            errs[i] = str(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n)]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall_ms = (time.perf_counter() - t0) * 1000.0
    health_post_batch = http_get_json(root + "/healthz")
    steps_after = int(health_post_batch.get("total_batched_steps", 0))
    total_comp = sum(s["completion_tokens"] for s in out_slots if s)
    batch_errors = [e for e in errs if e]
    results["concurrent_batch"] = {
        "requests": n,
        "errors": batch_errors,
        "wall_ms": round(wall_ms, 1),
        "total_completion_tokens": total_comp,
        "agg_tok_s": round(total_comp / max(0.001, wall_ms / 1000.0), 2),
        "per_req_tok_s": round((total_comp / max(1, n)) / max(0.001, wall_ms / 1000.0), 2),
        "batched_steps_delta": steps_after - steps_before,
    }

    # 5. Strict json_schema x 5
    schemas = [
        ("enum_status", "Classify HTTP 503 as ok, warn, or error.", {
            "type": "object",
            "properties": {"status": {"type": "string", "enum": ["ok", "warn", "error"]}},
            "required": ["status"],
            "additionalProperties": False,
        }),
        ("integer_math", "What is 14 * 7?", {
            "type": "object",
            "properties": {"product": {"type": "integer"}},
            "required": ["product"],
            "additionalProperties": False,
        }),
        ("boolean_prime", "Is 17 a prime number?", {
            "type": "object",
            "properties": {"is_prime": {"type": "boolean"}},
            "required": ["is_prime"],
            "additionalProperties": False,
        }),
        ("string_array", "Name two primary colors.", {
            "type": "object",
            "properties": {"colors": {"type": "array", "items": {"type": "string"}}},
            "required": ["colors"],
            "additionalProperties": False,
        }),
        ("optional_field", "Return city Paris and optional note.", {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "note": {"type": "string"},
            },
            "required": ["city"],
            "additionalProperties": False,
        }),
    ]
    schema_pass = 0
    schema_details = []
    for name, prompt, schema in schemas:
        try:
            body, _ = http_post_json(chat_url, {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 64,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": name, "strict": True, "schema": schema},
                },
            })
            content = body["choices"][0]["message"]["content"]
            parsed = json.loads(content)
            ok, msg = validate_schema(parsed, schema)
            if ok:
                schema_pass += 1
            schema_details.append({"name": name, "ok": ok, "error": msg, "content": content})
        except Exception as exc:
            schema_details.append({"name": name, "ok": False, "error": str(exc)})
    results["json_schema"] = {"passed": schema_pass, "total": len(schemas), "details": schema_details}

    # 6. 2-turn tool-calling round-trip
    tools = [{
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }]
    t1_body, _ = http_post_json(chat_url, {
        "model": model_id,
        "messages": [{"role": "user", "content": "Use read_file to inspect version.txt and tell me the version."}],
        "tools": tools,
        "temperature": 0,
        "max_tokens": 96,
    })
    t1_msg = t1_body["choices"][0]["message"]
    t1_calls = t1_msg.get("tool_calls") or []
    tool_ok = False
    t2_calls = []
    t2_content = ""
    if t1_calls:
        tc = t1_calls[0]
        t2_body, _ = http_post_json(chat_url, {
            "model": model_id,
            "messages": [
                {"role": "user", "content": "Use read_file to inspect version.txt and tell me the version."},
                t1_msg,
                {"role": "tool", "tool_call_id": tc["id"], "name": tc["function"]["name"], "content": "eos-1.0.0\n"},
            ],
            "tools": tools,
            "temperature": 0,
            "max_tokens": 96,
        })
        t2_msg = t2_body["choices"][0]["message"]
        t2_calls = t2_msg.get("tool_calls") or []
        t2_content = (t2_msg.get("content") or "").strip()
        tool_ok = (len(t2_calls) == 0 and bool(t2_content))
    results["tool_roundtrip"] = {
        "ok": tool_ok,
        "turn1_calls": len(t1_calls),
        "turn2_calls": len(t2_calls),
        "turn2_content": t2_content[:120],
    }

    # Print Markdown table
    ss = results["single_stream"]
    pc = results["prefix_cache"]
    cb = results["concurrent_batch"]
    js = results["json_schema"]
    tr = results["tool_roundtrip"]
    print(f"### Eos Serving Benchmark — `{model_id}` ({v1})\n")
    print("| Suite | Result | Details |")
    print("| --- | --- | --- |")
    print(f"| Single-stream SSE | **{ss['decode_tok_s']} tok/s** decode ({ss['e2e_tok_s']} e2e) | TTFT `{ss['ttft_ms']} ms`, {ss['generated_tokens']} tok, spec_rounds={ss['spec_rounds']}, mean_commit={ss['mean_commits_per_round']} |")
    print(f"| Prefix cache (>2K) | **{pc['ttft_speedup']}x** TTFT speedup | cold `{pc['cold_ttft_ms']} ms` -> warm `{pc['warm_ttft_ms']} ms` ({pc['prefix_cached_tokens']}/{pc['prompt_tokens_t2']} cached) |")
    print(f"| Continuous batching ({cb['requests']}x) | **{cb['agg_tok_s']} tok/s** agg ({cb['per_req_tok_s']} / req) | wall `{cb['wall_ms']} ms`, {cb['total_completion_tokens']} tok, batched_steps+={cb['batched_steps_delta']}, errs={len(cb['errors'])} |")
    print(f"| Strict `json_schema` | **{js['passed']}/{js['total']} PASS** | typed schema validation |")
    print(f"| Tool round-trip (2-turn) | **{'PASS' if tr['ok'] else 'FAIL'}** | turn1_calls={tr['turn1_calls']}, turn2_calls={tr['turn2_calls']} |")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
