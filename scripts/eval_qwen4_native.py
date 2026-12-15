"""Freeze and score full-archive questions. The model sees no evidence excerpts."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import statistics

import bench_qwen4_500k_wsl as bench
import eval_qwen4_evidence as ev
import eval_qwen4_holdout as holdout
from eval_qwen4_shared_archive import build_archive

TRANSFER = ("native-rephrase-v1", "native-ticket-v1")
DOMAINS = ("native-test-v1", "native-dev-v1", "native-robust-v1", *TRANSFER)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def dataset(domain):
    if domain not in DOMAINS:
        raise ValueError("unknown evaluation domain")
    lines, cases = build_archive(domain="native-dev-v1" if domain in TRANSFER else domain)
    if domain == "native-robust-v1":
        for i, case in enumerate(cases):
            n = i % 4
            if n:
                rng = random.Random(f"tickets:{domain}:{case['seed']}")
                # Do not exclude collisions with a project in the archive.
                tickets = ", ".join(str(rng.randrange(1000, 10000)) for _ in range(n))
                case["question"] += f" Ignore unrelated support ticket IDs {tickets}."
    elif domain in TRANSFER:
        # Matched questions, separate from the 24 development queries. An
        # unrelated number tests reliance on the last number in the prompt.
        cases = cases[24:48]
        for i, case in enumerate(cases):
            case["question"] = (
                f"Audit the inventory for {case['project']}. Report its assignment record and code, "
                "the approved baseline and adjustment with their respective source IDs, "
                "and the sum of those two amounts. Use the requested JSON format."
            )
            if domain == "native-ticket-v1":
                case["question"] += f" Ignore the unrelated support ticket {8000 + i}."
    archive = "\n".join(lines)
    manifest = dict(domain=domain, archive_sha256=digest(archive),
                    cases=[dict(seed=c["seed"], question_sha256=digest(c["question"])) for c in cases],
                    format=ev.FORMAT_STAGED)
    return archive, cases, manifest


def trial_case(archive, case):
    return dict(case, prompt=archive + "\n\n" + case["question"])


def evaluate(url, folder, frozen, count):
    archive, cases, manifest = dataset(frozen["domain"])
    if manifest != frozen or not 1 <= count <= len(cases):
        raise ValueError("invalid frozen archive or case count")
    folder.mkdir()
    before = bench.stats(url).get("resident_prefill_tokens", 0)

    def trial(i):
        row = ev.trial(trial_case(archive, cases[i]), url, bench.MODEL, 256, True)
        row["case_index"] = i
        return row

    with (folder / "rows.jsonl").open("x") as out:
        def save(row):
            print(json.dumps(row), file=out, flush=True)
            if row["case_index"] and "error" not in row and row["cached"] < 480000:
                raise ValueError("full archive prefix was not reused")
            if row["case_index"] == 0:
                print("cold", row.get("usage"), row.get("error"), flush=True)
            elif (row["case_index"] + 1) % 20 == 0:
                print("completed", row["case_index"] + 1, flush=True)

        for i in range(min(count, 2)):
            save(trial(i))
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for row in pool.map(trial, range(2, count)):
                save(row)

    total = bench.stats(url)["resident_prefill_tokens"] - before
    rows = holdout.read_rows(folder / "rows.jsonl")
    summary = rescore(archive, cases[:count], rows)
    if manifest["domain"] == "native-robust-v1" and count >= 4:
        summary["by_ticket_count"] = {
            str(i): dict(passed=sum(r["passed"] for r in rows[i::4]), total=len(rows[i::4]))
            for i in range(4)
        }
    if total != sum(r["usage"]["prompt_tokens"] - r["cached"] for r in rows if "usage" in r):
        raise RuntimeError("resident prefill token mismatch")
    summary.update(prefill=total, archive_sha256=manifest["archive_sha256"])
    (folder / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def rescore(archive, cases, rows, *, outcomes=None):
    passed = sources = values = errors = 0
    for i, (r, c) in enumerate(zip(rows, cases, strict=True)):
        original = trial_case(archive, c)
        if (r["case_index"] != i or r["seed"] != c["seed"]
                or r["prompt_sha256"] != digest(original["prompt"])
                or r.get("selected") or not r["constrained"]):
            raise ValueError("wrong or modified trial")
        if "error" in r:
            errors += 1
            if outcomes is not None:
                outcomes.append(False)
            continue
        if not 490000 <= r["usage"]["prompt_tokens"] <= 524288:
            raise ValueError("not a 500k trial")
        result = ev.score(r["content"], original)
        ok = result["passed"] and r["finish_reason"] == "stop"
        passed += ok
        if outcomes is not None:
            outcomes.append(ok)
        sources += result["evidence_correct"]
        values += result["quantity_correct"]
    return dict(passed=passed, total=len(rows), sources=sources, values=values,
                errors=errors, ci95=holdout.interval(passed, len(rows)))


def audit_arms(archive, cases, arms):
    """Independently rescore paired responses against a single frozen archive."""
    if not arms or len(cases) < 3 or len({c["seed"] for c in cases}) != len(cases):
        raise ValueError("missing or duplicate cases")
    summaries, paired = {}, {}
    baseline = next(iter(arms))
    for name, rows in arms.items():
        outcomes = []
        summary = rescore(archive, cases, rows, outcomes=outcomes)
        if summary["errors"]:
            raise ValueError("cannot compare incomplete trajectories")
        meta = [(r["prompt_sha256"], r["usage"]["prompt_tokens"], r["model"], r["cached"],
                 r["style"], r["max_tokens"]) for r in rows]
        if name == baseline:
            reference, original = meta, outcomes
        if meta != reference or any(r["style"] != "staged" for r in rows):
            raise ValueError("unpaired prompt, schema, model or prefix")
        wins = sum(ok and not old for ok, old in zip(outcomes, original, strict=True))
        losses = sum(old and not ok for ok, old in zip(outcomes, original, strict=True))
        paired[name] = dict(wins=wins, losses=losses, ties=len(rows) - wins - losses)
        warm = [r["elapsed_s"] for r in rows[1:]]
        summary["latency_s"] = dict(first_request=rows[0]["elapsed_s"],
                                    warm_median=statistics.median(warm),
                                    warm_p95=statistics.quantiles(warm, n=20, method="inclusive")[18])
        summaries[name] = summary
    return dict(archive_sha256=digest(archive), baseline=baseline, cases=len(cases),
                arms=summaries, paired_vs_baseline=paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--manifest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", choices=DOMAINS)
    mode.add_argument("--compare", type=Path, nargs="+", metavar="DIR",
                      help="rescore run directories in order, baseline first")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--count", type=int, default=200)
    args = parser.parse_args()
    if args.freeze:
        with args.manifest.open("x") as out:
            json.dump(dataset(args.freeze)[2], out, sort_keys=True)
    elif args.compare:
        frozen = json.loads(args.manifest.read_text())
        archive, cases, manifest = dataset(frozen["domain"])
        if manifest != frozen or not 3 <= args.count <= len(cases):
            parser.error("invalid manifest or comparison size")
        arms = {str(d): holdout.read_rows(d / "rows.jsonl") for d in args.compare}
        if len(arms) != len(args.compare) or len(arms) < 2:
            parser.error("specify at least two distinct result directories")
        print(json.dumps(audit_arms(archive, cases[:args.count], arms), indent=2))
    elif args.output:
        evaluate(args.url, args.output, json.loads(args.manifest.read_text()), args.count)
    else:
        parser.error("choose --freeze, --compare or --output")
