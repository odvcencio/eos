"""Mine local outrankers, preserving uncertainty and excluding blind targets."""

import argparse
import json
from pathlib import Path

# Reviewed judgments on the development pilot only. Other outrankers
# need separate review since multiple files can answer the same question.
REVIEWED = {
    (
        "eos",
        "how do we validate an omni index checksum",
        "runtime/omni/index.go",
        "runtime/aoqt_sidecar_forward_consistency_probe.go",
    ): "Checks sidecar binding manifests, not the Omni index.",
    (
        "buckley",
        "isReadOnlyCommand",
        "pkg/approval/modes.go",
        "pkg/reviewstate/qa.go",
    ): "Missing the requested command predicate.",
    (
        "buckley",
        "isReadOnlyCommand",
        "pkg/approval/modes.go",
        "pkg/oneshot/gitattrs_test.go",
    ): "Git attributes test without the requested predicate.",
    (
        "corkscrewdb",
        "TokenizeCodeAware",
        "bm25_index.go",
        "tokenizer.go",
    ): "Does not define the requested function.",
    (
        "corkscrewdb",
        "where is the default embedding provider chosen",
        "default_provider.go",
        "embed.go",
    ): "Defines interfaces. Selection lives in newDefaultProvider.",
}


def mine(rows, held):
    blocked = {(r["Repo"], r["Target"]) for r in held}
    queries = {r["Query"].casefold() for r in held}
    for row in rows:
        repo, q, pos = (row[k] for k in ("repo", "query", "target"))
        if (repo, pos) in blocked or q.casefold() in queries:
            continue
        rejected = {}
        for mode in ("hybrid", "semantic", "lexical"):
            for i, path in enumerate(row[mode]["paths"], 1):
                if path == pos:
                    break
                if (repo, path) not in blocked:
                    rejected.setdefault(path, {}).setdefault(mode, i)
        for neg, ranks in rejected.items():
            reason = REVIEWED.get((repo, q, pos, neg))
            yield dict(
                repo=repo,
                query=q,
                positive=pos,
                negative=neg,
                ranks=ranks,
                review=reason,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pilot", "blind", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    rows = list(
        mine(json.loads(args.pilot.read_text()), json.loads(args.blind.read_text()))
    )
    for accepted, name in [(True, "negatives"), (False, "review")]:
        group = [r for r in rows if bool(r["review"]) == accepted]
        with (args.out / (name + ".jsonl")).open("x") as f:
            for r in group:
                print(json.dumps(r), file=f)
        print(name, len(group))


if __name__ == "__main__":
    main()
