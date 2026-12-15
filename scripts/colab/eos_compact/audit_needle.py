"""Audit the effect of adding a single needle on existing native requests.

The same deterministic decoder uses only the ordered active IDs and weights.
After checking frozen files, decode both versions only when those inputs differ.
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from check_gates import query, rows
from compare_deployment import weights
from evaluate_lm import requests_for, score
from run import digest


def fingerprint(path):
    files = [path / "base.mll", *sorted(path.glob("*.needle"))]
    if path.is_symlink() or any(p.is_symlink() or not p.is_file() or not p.stat().st_size for p in files):
        raise ValueError("expected nonempty model files")
    return {p.name: digest(p) for p in files}


def selection(reply):
    ordered = tuple(weights(reply).items())
    if len(ordered) > 2:
        raise ValueError("expected at most two active needles")
    return ordered


def audit(cli, before, after, paths):
    frozen, installed = fingerprint(before), fingerprint(after)
    if not frozen.items() <= installed.items() or len(installed) != len(frozen) + 1:
        raise ValueError("expected exactly one additional needle with all prior files unchanged")
    extra = (installed.keys() - frozen.keys()).pop()
    seen = set()
    cases = []
    suites = []
    counts = defaultdict(Counter)
    for path in paths:
        for x in rows(path):
            key = (x["question"], x["context"])
            if key in seen:
                counts[path.name]["duplicate_prompts"] += 1
                continue
            seen.add(key)
            counts[path.name]["n"] += 1
            cases.append(x)
            suites.append(path.name)
    requests = [req for _, _, req in requests_for(cases, None, False)]
    probes = [dict(req, route_only=True) for req in requests]

    def routes(bundle):
        replies = query(cli, bundle, probes)
        if any(r["stop_reason"] != "route_only" or r["generated_tokens"] != 0 for r in replies):
            raise ValueError("invalid routing response")
        return [selection(r) for r in replies]

    old, new = routes(before), routes(after)
    affected = [i for i, (a, b) in enumerate(zip(old, new, strict=True)) if a != b]
    if affected:
        changed = [requests[i] for i in affected]
        left, right = (query(cli, folder, changed) for folder in (before, after))
        for i, a, b in zip(affected, left, right, strict=True):
            if (selection(a), selection(b)) != (old[i], new[i]):
                raise ValueError("route changed between probe and decoding")
            was, now = (score(cases[i], r["answer"])["exact"] for r in (a, b))
            counts[suites[i]].update(
                changed_route=1,
                changed_answer=int(a["answer"] != b["answer"]),
                gained=int(now and not was),
                lost=int(was and not now),
            )
    total = Counter(duplicate_prompts=0, changed_route=0, changed_answer=0, gained=0, lost=0)
    for group in counts.values():
        total.update(group)
    return {
        "files": installed,
        "added": extra,
        "suites": [{"name": p.name, "sha256": digest(p)} for p in paths],
        "total": total,
        "by_suite": dict(counts),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cli", required=True)
    ap.add_argument("--cases", type=Path, nargs="+", required=True)
    for key in ("before", "after", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    result = audit(args.cli, args.before, args.after, args.cases)
    result["cli_sha256"] = digest(Path(args.cli))
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result["total"])
