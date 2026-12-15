"""Score strict six-string, three-hop answers on unabridged Qwen4 prompts."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import urllib.error
import urllib.request

import bench_qwen4_500k_wsl as bench
from eval_qwen4_evidence import OPENER, _now, _unique
from eval_qwen4_holdout import interval
from qwen4_semantic_data import FIELDS, FORMAT, digest, frozen


def score(content, case):
    try:
        obj = json.loads(content, object_pairs_hook=_unique)
    except (TypeError, ValueError, RecursionError):
        obj = None
    if (not isinstance(obj, dict) or set(obj) != set(FIELDS)
            or not all(isinstance(v, str) for v in obj.values())):
        return [False] * len(FIELDS)
    expected = json.loads(case["answer"])
    return [obj[k] == expected[k] for k in FIELDS]


def payload(prompt):
    return dict(model=bench.MODEL, messages=[dict(role="user", content=prompt)],
                max_tokens=192, temperature=0, stream=False, enable_thinking=False,
                response_format=FORMAT)


def trial(url, archive, case):
    prompt = archive + "\n\n" + case["question"]
    body = json.dumps(payload(prompt)).encode()
    request = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
    row = dict(seed=case["seed"], prompt_sha256=digest(prompt), request_sha256=digest(body.decode()))
    start = _now()
    try:
        with OPENER.open(request, timeout=2400) as response:
            reply = json.load(response)
            row["cached"] = int(response.headers.get("X-Eos-Cached-Prompt-Tokens", 0))
        choice = reply["choices"][0]
        row.update(usage=reply["usage"], content=choice["message"]["content"],
                   finish_reason=choice["finish_reason"])
    except urllib.error.HTTPError as exc:
        with exc:
            if exc.code != 422:
                raise
            message = json.load(exc)["error"]["message"]
            if not message.startswith("incomplete constrained output"):
                raise
            row.update(finish_reason="incomplete", content="",
                       cached=int(exc.headers.get("X-Eos-Cached-Prompt-Tokens", 0)),
                       usage=dict(prompt_tokens=int(exc.headers["X-Eos-Prompt-Tokens"]),
                                  completion_tokens=int(exc.headers["X-Eos-Completion-Tokens"])))
    except (OSError, KeyError, IndexError, ValueError, TypeError) as exc:
        row.update(error=str(exc))
    row["elapsed_s"] = _now() - start
    return row


def rescore(data, rows):
    tally = {}
    outcomes = []
    errors = 0
    fields = [0] * len(FIELDS)
    for case, row in zip(data["examples"], rows, strict=True):
        prompt = data["archive"] + "\n\n" + case["question"]
        if (row["seed"] != case["seed"] or row["prompt_sha256"] != digest(prompt)
                or row["request_sha256"] != digest(json.dumps(payload(prompt)))):
            raise ValueError("changed request or case order")
        if "error" in row:
            errors += 1
        elif not 490000 <= row["usage"]["prompt_tokens"] <= 524288:
            raise ValueError("wrong prompt length")
        matches = score(row.get("content"), case)
        ok = all(matches) and row.get("finish_reason") == "stop" and "error" not in row
        outcomes.append(ok)
        for j, hit in enumerate(matches):
            fields[j] += hit
        entry = tally.setdefault(case["style"], dict(passed=0, total=0))
        entry["total"] += 1
        entry["passed"] += ok
    warm = [r["elapsed_s"] for r in rows[1:]]
    return dict(total=len(rows), passed=sum(outcomes), ci95=interval(sum(outcomes), len(rows)),
                incomplete=sum(r.get("finish_reason") == "incomplete" for r in rows),
                errors=errors, per_field=dict(zip(FIELDS, fields)), formats=tally,
                warm_median=statistics.median(warm), first_request_s=rows[0]["elapsed_s"]), outcomes


def evaluate(url, path, output):
    meta, data = frozen(path)
    if meta["split"] == "train":
        raise ValueError("training prompts are not a holdout")
    output.mkdir()
    initial = bench.stats(url).get("resident_prefill_tokens", 0)
    cases = data["examples"]

    def one(case):
        return trial(url, data["archive"], case)

    with (output / "rows.jsonl").open("x") as out:
        def save(row, i):
            print(json.dumps(row), file=out, flush=True)
            if "error" in row:
                raise RuntimeError(f"request {i}: {row['error']}")
            if i and row["cached"] < 480000:
                raise ValueError("shared prefix missing")
            if i == 0 or (i+1) % 20 == 0:
                print("completed", i+1, row["usage"]["prompt_tokens"], row["cached"], flush=True)

        for i in range(2):
            save(one(cases[i]), i)
        with ThreadPoolExecutor(max_workers=2) as pool:
            for i, row in enumerate(pool.map(one, cases[2:]), 2):
                save(row, i)
    total = bench.stats(url)["resident_prefill_tokens"] - initial
    rows = [json.loads(line) for line in (output/"rows.jsonl").read_text().splitlines()]
    summary, _ = rescore(data, rows)
    if total != sum(r["usage"]["prompt_tokens"] - r["cached"] for r in rows):
        raise RuntimeError("prefill counter mismatch")
    summary.update(prefill=total, archive_sha256=meta["archive_sha256"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    args = parser.parse_args()
    evaluate(args.url, args.manifest, args.output)
