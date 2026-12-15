#!/usr/bin/env python3
"""Paired Qwen4 evidence and arithmetic trials against a local EOS chat server."""
import argparse
import collections
import hashlib
import json
import random
import re
import sys
import time
import urllib.request


def _now():
    if hasattr(time, "CLOCK_MONOTONIC_RAW"):
        return time.clock_gettime(time.CLOCK_MONOTONIC_RAW)
    return time.perf_counter()


STYLES = ("oracle", "direct", "evidence")
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "eos_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "quantity": {"type": "integer"},
                "records": {"type": "array", "items": {"type": "integer"}},
            },
            "required": ["quantity", "records"],
            "additionalProperties": False,
        },
    },
}


STAGED_FIELDS = (
    "a_assignment_id",
    "b_code",
    "c_baseline_id",
    "d_baseline",
    "e_adjustment_id",
    "f_adjustment",
    "quantity",
)
FORMAT_STAGED = {
    "type": "json_schema",
    "json_schema": {
        "name": "eos_staged_answer",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {field: {"type": "integer"} for field in STAGED_FIELDS},
            "required": list(STAGED_FIELDS),
            "additionalProperties": False,
        },
    },
}

_ASSIGNMENT_RE = re.compile(
    r"^Record (\d+): project \S+ is assigned inventory code (\d+)\.$"
)


def retrieve_linked(archive, project):
    """Use only source text. Preserve all statuses and leave arithmetic to the model."""
    assignment = re.compile(rf"Record (\d+): project {re.escape(project)} is assigned inventory code (\d+)\.")
    matches = [(line, m[2]) for line in archive if (m := assignment.fullmatch(line))]
    if len(matches) != 1:
        raise ValueError("missing or ambiguous project assignment")
    line, code = matches[0]
    prefix = re.compile(rf"Record \d+: inventory code {code} has ")
    linked = [record for record in archive if prefix.match(record)]
    if not linked:
        raise ValueError("no linked records")
    return [line, *linked]


def make_case(seed, lines, style):
    """Hold the answer fixed across lengths. Full-archive styles differ only in instructions."""
    if style not in STYLES + ("staged", "linked", "linked-staged") or not 8 <= lines <= 100000:
        raise ValueError("invalid style or line count outside 8..100000")
    rng = random.Random(seed)
    filler_rng = random.Random(f"filler:{seed}:{lines}")
    project = f"Lark-{rng.randrange(1000, 10000)}"
    code = rng.randrange(10000, 100000)
    near = code + (1 if code % 10 < 9 else -1)
    base, delta = rng.randrange(50, 500), rng.randrange(1, 40)
    ids = rng.sample(range(100000, 1000000), 7)
    facts = [
        f"project {project} is assigned inventory code {code}.",
        f"inventory code {code} has approved baseline quantity {base}.",
        f"inventory code {code} has approved additive adjustment +{delta}.",
        f"inventory code {near} has approved baseline quantity {base+13}.",
        f"inventory code {near} has approved additive adjustment +{delta+7}.",
        f"inventory code {code} has superseded baseline quantity {base+32}.",
        f"inventory code {code} has rejected additive adjustment +{delta+8}.",
    ]
    positions = rng.sample(range(lines), len(facts))
    entries = {pos: f"Record {i}: {fact}" for pos, i, fact in zip(positions, ids, facts)}
    if style == "oracle":
        archive = [entries[pos] for pos in sorted(positions[:3])]
    else:
        archive = [
            entries.get(i) or (
                f"Record {1000000+i}: sensor {i % 89} reported humidity "
                f"{filler_rng.randrange(25, 90)}% and temperature {i % 13 + 20} C; status nominal."
            )
            for i in range(lines)
        ]
    if style in ("linked", "linked-staged"):
        archive = retrieve_linked(archive, project)
    if style in ("staged", "linked-staged"):
        question = (
            f"What is project {project}'s final approved quantity? Add the approved baseline "
            "and approved adjustment for the assigned code. Ignore superseded and rejected records. "
            "First extract the evidence, in order, before adding: a_assignment_id is the project "
            "assignment record, b_code is its exact inventory code, c_baseline_id and d_baseline "
            "are the approved-baseline record and quantity for that code, and e_adjustment_id and "
            "f_adjustment are the approved-adjustment record and quantity for that code. "
            "quantity, emitted last, must equal d_baseline + f_adjustment. "
            "Return only JSON with integer fields a_assignment_id, b_code, c_baseline_id, "
            "d_baseline, e_adjustment_id, f_adjustment, quantity. No prose."
        )
    else:
        question = (
            f"What is project {project}'s final approved quantity? Add the approved baseline "
            "and approved adjustment for the assigned code. Ignore superseded and rejected records. "
            "Return only JSON with integer quantity and records, an array of all three supporting "
            "record IDs as integers. No prose."
        )
    if style == "evidence":
        question += (
            " First locate the project assignment. Compare its exact code digit by digit with "
            "each candidate, check approval statuses and verify the three IDs before adding."
        )
    return dict(prompt="\n".join(archive) + "\n\n" + question, seed=seed, lines=lines,
                style=style, positions=positions[:3], quantity=base+delta, records=ids[:3])


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate key")
    return obj


def score_staged(value, case):
    result = dict(valid_json=False, quantity_correct=False, evidence_correct=False,
                  grounded=False, passed=False)
    if (not isinstance(value, dict) or value.keys() != set(STAGED_FIELDS)
            or any(type(x) is not int for x in value.values())):
        return result
    # Reconstruct claimed facts independently of the expected IDs.
    a, code, b, base, c, delta, quantity = (value[k] for k in STAGED_FIELDS)
    archive = case["prompt"].split("\n\n", 1)[0].splitlines()
    assignment = any(m and m.groups() == (str(a), str(code))
                     for m in map(_ASSIGNMENT_RE.fullmatch, archive))
    grounded = (assignment
                and f"Record {b}: inventory code {code} has approved baseline quantity {base}." in archive
                and f"Record {c}: inventory code {code} has approved additive adjustment +{delta}." in archive
                and quantity == base + delta)
    quantity_ok = quantity == case["quantity"]
    evidence_ok = [a, b, c] == case["records"]
    return dict(valid_json=True, quantity_correct=quantity_ok, evidence_correct=evidence_ok,
                grounded=grounded, passed=quantity_ok and evidence_ok and grounded)


def score(content, case):
    result = dict(valid_json=False, quantity_correct=False, evidence_correct=False, passed=False)
    try:
        value = json.loads(content, object_pairs_hook=_unique)
    except (ValueError, TypeError, RecursionError):
        return result
    # valid_json means the configured response schema matched. Array length,
    # uniqueness and supporting IDs are evaluated as factual evidence.
    if case.get("style") in ("staged", "linked-staged"):
        return score_staged(value, case)
    if not isinstance(value, dict) or set(value) != {"quantity", "records"}:
        return result
    records = value["records"]
    if (type(value["quantity"]) is not int or not isinstance(records, list)
            or any(type(i) is not int for i in records)):
        return result
    qty = value["quantity"] == case["quantity"]
    evidence = len(records) == 3 and sorted(records) == sorted(case["records"])
    return dict(valid_json=True, quantity_correct=qty, evidence_correct=evidence,
                passed=qty and evidence)


def trial(case, url, model, max_tokens, constrained):
    prompt = case["prompt"]
    row = {k: v for k, v in case.items() if k != "prompt"}
    row.update(model=model, constrained=constrained, max_tokens=max_tokens,
               prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    payload = dict(model=model, messages=[{"role": "user", "content": prompt}],
                   max_tokens=max_tokens, temperature=0, stream=False, enable_thinking=False)
    if constrained:
        payload["response_format"] = FORMAT_STAGED if case["style"] in ("staged", "linked-staged") else FORMAT
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = _now()
    try:
        with OPENER.open(req, timeout=2400) as response:
            data = json.load(response)
            row["cached"] = int(response.headers.get("X-Eos-Cached-Prompt-Tokens", 0))
        choice = data["choices"][0]
        text = choice["message"]["content"]
        row.update(usage=data["usage"], finish_reason=choice["finish_reason"], content=text)
        row.update(score(text, case))
        row["passed"] &= row["finish_reason"] == "stop"
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        row.update(score("", case), error=str(exc))
    row["elapsed_s"] = _now() - start
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--lines", default="180,900,3600")
    parser.add_argument("--seeds", default="3107,6043,7919")
    parser.add_argument("--styles", default=",".join(STYLES),
                        help="comma-separated oracle,direct,evidence,staged,linked,linked-staged")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--constrained", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    counts = collections.defaultdict(collections.Counter)
    with open(args.output, "x", encoding="utf-8") as out:
        for lines in map(int, args.lines.split(",")):
            for seed in map(int, args.seeds.split(",")):
                for style in args.styles.split(","):
                    case = make_case(seed, lines, style)
                    if args.dry_run:
                        row = case
                    else:
                        row = trial(case, args.url, args.model, args.max_tokens, args.constrained)
                        counts[f"{lines}/{style}"].update(total=1, **{
                            key: int(row[key]) for key in
                            ("valid_json", "quantity_correct", "evidence_correct", "passed")
                        })
                    print(json.dumps(row), file=out, flush=True)
    print(json.dumps(counts, indent=2))
    return int(any(c["passed"] != c["total"] for c in counts.values()))


if __name__ == "__main__":
    sys.exit(main())
