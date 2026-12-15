"""Reconstruct teacher-forced training data from verified EOS train-only generations."""
import argparse
import json
from pathlib import Path
import random

import eval_qwen4_evidence as ev
import eval_qwen4_holdout as holdout
from eval_qwen4_shared_archive import build_archive


def verified_trajectories(path):
    seen = set()
    for row, case in zip(holdout.read_rows(path), holdout.cases("train"), strict=True):
        holdout.check_row(row, "train", case)
        if case["seed"] in seen or row.get("finish_reason") != "stop":
            raise ValueError("duplicate or incomplete training trajectory")
        seen.add(case["seed"])
        content = row.get("content", "")
        if not ev.score(content, case)["passed"]:
            raise ValueError("unverified training answer")
        obj = json.loads(content, object_pairs_hook=ev._unique)
        if tuple(obj) != ev.STAGED_FIELDS:
            raise ValueError("unexpected answer field order")
        staged = ev.make_case(case["seed"], 8, "staged")
        if not ev.score(content, staged)["passed"]:
            raise ValueError("answer failed full source verification")
        text, question = staged["prompt"].split("\n\n", 1)
        facts = [s for s in text.splitlines() if ": sensor " not in s]
        a, b, c = case["records"]
        # Only the offline loss receives source supervision. The final sum
        # is a generation target, even when its value also occurs in the text.
        yield facts, dict(question=question, answer=content, sources=[a, a, b, b, c, c, 0],
                          seed=str(case["seed"]))


def teacher_archive(path):
    examples = list(verified_trajectories(path))
    lines = [s for facts, _ in examples for s in facts]
    ids = {s.split()[1] for s in lines}
    projects = {s.split()[3] for s in lines if ": project " in s}
    codes = {s.split()[4] for s in lines if ": inventory code " in s}
    if (len(ids), len(projects), len(codes)) != (280, 40, 80):
        raise ValueError("colliding training sources")
    # Include 160 independent distractor projects so each training query
    # must locate its own evidence in a full-length context.
    extra, _ = build_archive(220, 15200, "native-train-distractors-v1")
    lines.extend(s for s in extra if ": sensor " in s)
    groups = {}
    for s in extra:
        if ": sensor " not in s:
            fields = s.split()
            code = fields[-1].rstrip(".") if fields[2] == "project" else fields[4]
            groups.setdefault(code, []).append(s)
    for code, records in groups.items():
        assignments = [s for s in records if ": project " in s]
        if not assignments:
            continue
        near = str(int(code) + (-1 if code.endswith("9") else 1))
        candidates = records + groups[near]
        project = assignments[0].split()[3]
        if (project in projects or code in codes or near in codes
                or any(s.split()[1] in ids for s in candidates)):
            continue
        lines.extend(candidates)
        projects.add(project)
        if len(projects) == 200:
            break
    if len(lines) != 16600:
        raise ValueError("incomplete archive")
    random.Random("native-teacher-v1").shuffle(lines)
    return dict(archive="\n".join(lines), examples=[e for _, e in examples],
                response_format=ev.FORMAT_STAGED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = teacher_archive(args.train)
    with args.output.open("x") as out:
        json.dump(data, out)
