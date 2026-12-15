"""Compare a decoder reading three related training notes with search alone.

The retrieval order and passages must match the frozen Python fixture. Native
mode exercises the complete x86-64 path, including index creation in Go.
"""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import os
from pathlib import Path
import subprocess

from check_gates import rows
from evaluate_lm import budget, normalized, paired_delta, score, usage
from note_choices import extract
from run import digest


def measure(cases, predictions, notes):
    if not cases or len(predictions) != len(cases):
        raise ValueError("missing responses")
    counts = defaultdict(Counter)
    search = {}
    answers = {}
    for i, (item, resp) in enumerate(zip(cases, predictions, strict=True)):
        group = item["kind"]
        ids = item["note_ids"]
        if not (
            len(ids) <= 3
            and len(ids) == len(set(ids))
            and all(type(k) is int and 0 <= k < len(notes) for k in ids)
        ):
            raise ValueError(f"invalid note IDs for row {i}")
        pairs = [notes[k] for k in ids]
        passage = "\n".join(f"Q: {q} A: {a}" for q, a in pairs) or "No notes."
        if item["context"] != passage or resp.get("note_ids", ids) != ids:
            raise ValueError(f"retrieval mismatch on row {i}")
        labels = [a for _, a in pairs]
        guess = resp["answer"]
        first = labels[0] if labels else ""
        hit = score(item, guess)["exact"]
        possible = any(score(item, a)["exact"] for a in labels)
        copied = any(normalized(guess, group) == normalized(a, group) for a in labels)
        for key in ("all", group):
            counts[key].update(
                n=1,
                generated=hit,
                search=score(item, first)["exact"],
                any_note=int(possible),
                exact_without_matching_note=int(hit and not possible),
                wrong_copy=int(copied and not hit),
                abstained=int(guess.strip().lower() in {"", "unknown", "i don't know"}),
            )
        answers[i] = {"answer": guess}
        search[i] = {"answer": first}
    return {"counts": dict(counts), "paired_vs_search": paired_delta(cases, search, answers)}


def native(args, cases, notes):
    requests = "".join(
        json.dumps({"question": x["question"], "max_tokens": budget(x)}) + "\n" for x in cases
    )
    command = [
        str(args.cli.resolve()),
        "ask",
        "--jsonl",
        "--bundle",
        str(args.bundle),
        "--notes",
        str(args.notes.parent),
    ]
    plugin = "choose" if args.extract else "facts"
    if args.extract:
        command.extend(["--use", plugin])
    proc = subprocess.run(
        command,
        input=requests,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        timeout=1800,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "GOMAXPROCS": "1"},
    )
    answers = [json.loads(s) for s in proc.stdout.strip().split("\n")]
    for i, (p, x) in enumerate(zip(answers, cases, strict=True)):
        if [v["id"] for v in p["active"]] != [plugin] or p.get("note_ids", []) != x["note_ids"]:
            raise ValueError(f"native selection mismatch at {i}")
        if args.extract:
            choice = p.get("choice", "") if p["stop_reason"] == "eos_token" else ""
            if extract(choice, x["note_ids"], notes) != p["answer"]:
                raise ValueError(f"native answer mismatch at {i}")
    return answers


def main():
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--cli", type=Path)
    source.add_argument("--responses", type=Path)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--extract", action="store_true", help="interpret a generated A/B/C as a note position")
    ap.add_argument("--cases", type=Path, default=Path("examples/notes_closed.jsonl"))
    ap.add_argument("--notes", type=Path, default=Path("notes.jsonl.gz"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    cases = rows(args.cases)
    with gzip.open(args.notes, "rt", encoding="utf-8", newline="\n") as stream:
        notes = [json.loads(s) for s in stream]
    report = {
        "cases_sha256": digest(args.cases),
        "collection_sha256": digest(args.notes),
        "extract": args.extract,
    }
    if args.cli:
        if args.bundle is None or args.notes.name != "notes.jsonl.gz":
            ap.error("native evaluation needs --bundle and --notes DIR/notes.jsonl.gz")
        outputs = native(args, cases, notes)
        report["timing"] = usage(outputs)
        plugin = "choose.needle" if args.extract else "facts.needle"
        report["files"] = {
            p.name: digest(p) for p in (args.cli, args.bundle / "base.mll", args.notes.parent / plugin)
        }
        report["facts"] = measure(cases, outputs, notes)
        report["outputs"] = outputs
    else:
        data = json.loads(args.responses.read_text())
        if data["cases_sha256"] != report["cases_sha256"]:
            raise ValueError("mismatched test set")
        # In open-book mode the plug-in is explicitly selected.
        for mode in ("oracle", "base", "auto", "wrong"):
            results = data["outputs"][mode]
            if len(results) != len(cases):
                raise ValueError("incomplete response set")
            label = "facts" if mode == "oracle" else mode
            outputs = [results[str(i)] for i in range(len(cases))]
            if args.extract:
                outputs = [
                    {"answer": extract(y["answer"], x["note_ids"], notes)}
                    for y, x in zip(outputs, cases, strict=True)
                ]
            report[label] = measure(cases, outputs, notes)
    print(report["facts"])
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
