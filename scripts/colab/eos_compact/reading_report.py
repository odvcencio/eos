"""Count fully correct evidence swaps and missing-name cases on a frozen prompt file."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from check_gates import rows
from evaluate_lm import score
from run import digest


def joint(examples, hits):
    if len(examples) != len(hits) or not hits or len(hits) % 3:
        raise ValueError("incomplete triples")
    pairs = all_three = 0
    for i in range(0, len(examples), 3):
        a, b, c = examples[i : i + 3]
        if (
            len({x["answer"] for x in (a, b, c)}) != 3
            or c["answer"] != "unknown"
            or a["question"] != b["question"]
            or b["question"] != c["question"]
            or [x["kind"].split("_")[-1] for x in (a, b, c)] != ["original", "swapped", "missing"]
        ):
            raise ValueError("invalid triple")
        pairs += int(all(hits[i : i + 2]))
        all_three += int(all(hits[i : i + 3]))
    return {"n": len(hits) // 3, "both_assignments": pairs, "all_three": all_three}


def analyze(cases, answers):
    data = json.loads(answers.read_text())
    if digest(cases) != data["cases_sha256"]:
        raise ValueError("mismatched prompts")
    examples = rows(cases)
    report = {}
    for mode, outputs in data["outputs"].items():
        if set(outputs) != {str(i) for i in range(len(examples))}:
            raise ValueError(f"partial outputs for {mode}")
        by_kind = defaultdict(list)
        hits = []
        for i, x in enumerate(examples):
            hit = score(x, outputs[str(i)]["answer"])["exact"]
            by_kind[x["kind"]].append(hit)
            hits.append(hit)
        item = {"by_kind": {k: {"n": len(v), "exact": sum(v)} for k, v in by_kind.items()}}
        if examples[0]["kind"].startswith(("ledger_", "fields_")):
            item["paired"] = joint(examples, hits)
        report[mode] = item
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("reading-report.json"))
    args = ap.parse_args()
    table = {}
    for phase in ("reader", "recall", "records"):
        table[phase] = {}
        for challenge in ("ledger", "reading", "fields"):
            prompt = Path("examples") / (challenge + ".jsonl")
            report = Path("reports") / phase / (challenge + ".json")
            result = analyze(prompt, report)
            table[phase][challenge] = result
            print(phase, challenge, result["auto"])
    args.out.write_text(json.dumps(table, allow_nan=False, indent=2) + "\n")
