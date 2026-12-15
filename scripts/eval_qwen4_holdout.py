#!/usr/bin/env python3
"""Frozen Qwen4 evidence evaluation. Each example gets one model request per arm."""
import argparse
import hashlib
import json
import math
import urllib.request
from pathlib import Path

import eval_qwen4_evidence as ev
import qwen4_specialists as spec

DOMAIN = b"eos-qwen4-heldout-v1"
SPLIT_COUNTS = {"train": 40, "dev": 40, "test": 200}


def derive_seed(label: str) -> int:
    """Independent frozen seed for one labelled domain."""
    digest = hashlib.sha256(DOMAIN + b"\x00" + label.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def split_seed(split: str) -> int:
    return derive_seed(f"split:{split}")


def case_seed(split: str, index: int, salt: int = 0) -> int:
    label = f"case:{split}:{index}:{salt}"
    # Bind each case to its split seed while keeping splits independent.
    digest = hashlib.sha256(
        DOMAIN + b"\x00" + str(split_seed(split)).encode() + b"\x00" + label.encode()
    ).digest()
    return int.from_bytes(digest[:16], "big")


def cases(split):
    for i in range(SPLIT_COUNTS[split]):
        yield ev.make_case(case_seed(split, i), 180, "linked-staged")


def manifest():
    seen = set()
    for split in SPLIT_COUNTS:
        for case in cases(split):
            digest = hashlib.sha256(case["prompt"].encode()).hexdigest()
            if digest in seen:
                raise ValueError("duplicate evaluation prompt")
            seen.add(digest)
            yield dict(split=split, seed=case["seed"], prompt_sha256=digest)


def read_rows(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def check_row(row, split, case):
    digest = hashlib.sha256(case["prompt"].encode()).hexdigest()
    if (row.get("split"), row.get("seed"), row.get("prompt_sha256")) != (
            split, case["seed"], digest):
        raise ValueError("unrecognized or out-of-order example")


def verified_pairs(rows):
    for row, case in zip(rows, cases("train"), strict=True):
        check_row(row, "train", case)
        content = row.get("content", "")
        if row.get("finish_reason") != "stop" or not ev.score(content, case)["passed"]:
            continue
        value = json.loads(content)
        ids = {value["c_baseline_id"], value["e_adjustment_id"]}
        candidates = case["prompt"].split("\n\n", 1)[0].splitlines()[1:]
        yield candidates, {line for line in candidates if int(line.split()[1][:-1]) in ids}


def select(case, weights):
    if weights is None:
        return case
    return dict(case, prompt=spec.select_evidence(case["prompt"], weights))


def run(url, model, split, output, weights=None):
    with output.open("x") as f:
        for original in cases(split):
            case = select(original, weights)
            row = ev.trial(case, url, model, 256, True)
            row.update(split=split, selector=weights is not None)
            print(json.dumps(row), file=f, flush=True)


def interval(n, total):
    z = 1.959963984540054
    p = n / total
    center = p + z*z / (2*total)
    span = z * math.sqrt((p*(1-p) + z*z/(4*total)) / total)
    return [round((center + sign*span) / (1 + z*z/total), 5) for sign in (-1, 1)]


def summarize(rows, weights=None):
    raw = checked = errors = 0
    for row, original in zip(rows, cases("test"), strict=True):
        check_row(row, "test", select(original, weights))
        if row.get("finish_reason") != "stop":
            errors += 1
            continue
        content = row["content"]
        raw += ev.score(content, original)["passed"]
        try:
            fixed = spec.checked_sum(original["prompt"], content)
        except ValueError:
            continue
        checked += ev.score(fixed, original)["passed"]
    return dict(n=len(rows), raw=raw, checked=checked, errors=errors,
                raw_ci95=interval(raw, len(rows)), checked_ci95=interval(checked, len(rows)))


# Separate tool traces. Test templates and IDs are disjoint from training.
TOOL_PROMPTS = {
    "get_weather": (("Weather at station {}", "Current forecast for station {}"),
                    ("Is it sunny at weather station {}?", "Check station {} for rain.")),
    "lookup_inventory": (("Inventory level for item {}", "Look up stock for item {}"),
                         ("Is item {} still in stock?", "How many units of {} are in inventory?")),
    "track_shipment": (("Track shipment {}", "Locate parcel {}"),
                       ("Where is my shipment {}?", "Check delivery progress for parcel {}.")),
}


def tool_cases(split):
    if split not in ("train", "test"):
        raise ValueError("unsupported tool split")
    test = split == "test"
    for i in range(20 if test else 10):
        for j, (name, templates) in enumerate(TOOL_PROMPTS.items()):
            request_id = (70000 if test else 10000) + i * 3 + j
            yield templates[test][i % 2].format(request_id), name, request_id


def verified_tool(choice, name, request_id):
    try:
        calls = choice["message"]["tool_calls"]
        func = calls[0]["function"]
        args = json.loads(func["arguments"], object_pairs_hook=ev._unique)
        return (choice["finish_reason"] == "tool_calls" and len(calls) == 1
                and calls[0]["type"] == "function" and func["name"] == name
                and isinstance(args, dict) and set(args) == {"id"}
                and type(args["id"]) is int and args["id"] == request_id)
    except (KeyError, IndexError, ValueError, TypeError):
        return False


def run_tools(url, model, split, output, weights=None, *, examples=None, select=spec.select_tool):
    with output.open("x") as f:
        for text, name, request_id in (tool_cases(split) if examples is None else examples):
            tools = [dict(type="function", function=dict(
                name=k, description=v, parameters=dict(
                    type="object", properties={"id": {"type": "integer"}},
                    required=["id"], additionalProperties=False))) for k, v in spec.TOOLS.items()]
            selected = select(text, weights) if weights else None
            choice = dict(type="function", function=dict(name=selected)) if selected else "required"
            payload = dict(model=model, messages=[dict(role="user", content=text)],
                           max_tokens=80, temperature=0, tools=tools, tool_choice=choice)
            req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                         data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
            row = dict(text=text, split=split, model=model, selected=selected, passed=False)
            try:
                with ev.OPENER.open(req, timeout=180) as response:
                    answer = json.load(response)["choices"][0]
                row.update(answer=answer, passed=verified_tool(answer, name, request_id))
            except (KeyError, IndexError, ValueError, TypeError, OSError) as exc:
                row["error"] = str(exc)
            print(json.dumps(row), file=f, flush=True)


def verified_calls(rows):
    for row, (text, name, request_id) in zip(rows, tool_cases("train"), strict=True):
        if row.get("split") != "train" or row.get("text") != text or row.get("selected") is not None:
            raise ValueError("invalid tool training example")
        if verified_tool(row.get("answer"), name, request_id):
            yield text, name


def specialists(url, model, folder):
    pairs = list(verified_pairs(read_rows(folder / "train.jsonl")))
    evidence = spec.fit_evidence(pairs)
    print("verified evidence training rows", len(pairs), flush=True)
    (folder / "evidence.json").write_text(json.dumps(evidence, sort_keys=True))
    run_tools(url, model, "train", folder / "tools-train.jsonl")
    calls = list(verified_calls(read_rows(folder / "tools-train.jsonl")))
    tools = spec.fit_tools(calls)
    print("verified tool training rows", len(calls), flush=True)
    (folder / "tools.json").write_text(json.dumps(tools, sort_keys=True))
    run(url, model, "test", folder / "selected.jsonl", evidence)
    run_tools(url, model, "test", folder / "tools-test.jsonl")
    run_tools(url, model, "test", folder / "tools-selected.jsonl", tools)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--split", choices=[*SPLIT_COUNTS, "manifest", "specialists", "report"],
                        default="test")
    parser.add_argument("--output", type=Path, required=True,
                        help="new JSONL path, or existing run directory for specialists/report")
    args = parser.parse_args()
    if args.split == "manifest":
        with args.output.open("x") as out:
            for item in manifest():
                print(json.dumps(item), file=out)
    elif args.split == "specialists":
        specialists(args.url, args.model, args.output)
    elif args.split == "report":
        folder = args.output
        weights = json.loads((folder / "evidence.json").read_text())
        report = dict(baseline=summarize(read_rows(folder / "test.jsonl")),
                      selected=summarize(read_rows(folder / "selected.jsonl"), weights))
        for arm in ("tools-test", "tools-selected"):
            rows = read_rows(folder / (arm + ".jsonl"))
            passed = 0
            for row, (text, name, request_id) in zip(rows, tool_cases("test"), strict=True):
                if row["split"] != "test" or row["text"] != text:
                    raise ValueError("wrong tool test split")
                passed += verified_tool(row.get("answer"), name, request_id)
            report[arm] = dict(passed=passed, n=len(rows), ci95=interval(passed, len(rows)))
        print(json.dumps(report, indent=2))
    else:
        run(args.url, args.model, args.split, args.output)


if __name__ == "__main__":
    main()
