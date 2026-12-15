"""Evaluate two clients asking independent questions against one shared archive."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import random
import re

import bench_qwen4_500k_wsl as b
import eval_qwen4_evidence as ev
import eval_qwen4_holdout as holdout
import qwen4_specialists as spec


_PROJECT_RE = re.compile(r"^Record (\d+): project (Lark-\d+) is assigned inventory code (\d+)\.$")
_CODE_RE = re.compile(r"\binventory code (\d+)\b")


def build_archive(n_cases=200, filler_count=15200, domain="archive-test"):
    """Resample only record, code or project collisions, including near-code distractors."""
    seen_projects, seen_codes, seen_ids = set(), set(), set()
    archive, cases = [], []
    candidate = 0
    while len(cases) < n_cases:
        seed = holdout.case_seed(domain, candidate)
        candidate += 1
        made = ev.make_case(seed, 8, "staged")
        source, question = made["prompt"].split("\n\n", 1)
        lines = [line for line in source.splitlines() if ": sensor " not in line]
        assignment, = [m for line in lines if (m := _PROJECT_RE.fullmatch(line))]
        project = assignment[2]
        codes = {code for line in lines for code in _CODE_RE.findall(line)}
        ids = {int(line.split()[1][:-1]) for line in lines}
        if len(ids) != 7 or len(codes) != 2:
            raise ValueError("invalid source geometry")
        if project in seen_projects or codes & seen_codes or ids & seen_ids:
            continue
        seen_projects.add(project)
        seen_codes.update(codes)
        seen_ids.update(ids)
        archive.extend(lines)
        cases.append(dict(seed=seed, project=project, question=question, style="staged",
                          quantity=made["quantity"], records=made["records"]))

    salt = "v1" if domain == "archive-test" else domain
    rng = random.Random(f"filler:archive:{salt}:{filler_count}")
    archive.extend(
        f"Record {1000000+i}: sensor {i % 89} reported humidity "
        f"{rng.randrange(25, 90)}% and temperature {i % 13 + 20} C; status nominal."
        for i in range(filler_count)
    )
    random.Random(f"archive-shuffle:{salt}:{n_cases}:{filler_count}").shuffle(archive)
    return archive, cases


def evaluate(url, folder, train):
    weights = spec.fit_evidence(holdout.verified_pairs(holdout.read_rows(train)))
    archive, cases = build_archive()
    text = "\n".join(archive)
    digest = hashlib.sha256(text.encode()).hexdigest()
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps(dict(
        sha256=digest, seeds=[c["seed"] for c in cases], native=20, selected=len(cases),
        weights=weights), sort_keys=True))

    def trial(item):
        i, selected = item
        case = cases[i]
        question = case["question"]
        original = dict(case, prompt=text + "\n\n" + question)
        request = original
        if selected:
            # Repeat the selector's source lines near the query. No gold data
            # is available to the retriever or the learned ranking function.
            linked = ev.retrieve_linked(archive, case["project"])
            excerpt = spec.select_evidence("\n".join(linked) + "\n\n" + question, weights)
            request = dict(case, prompt=text + "\n\nRetrieved records:\n" + excerpt)
        row = ev.trial(request, url, b.MODEL, 256, True)
        # Always score against the original, unabridged source.
        row.update(ev.score(row.get("content", ""), original))
        row["passed"] &= row.get("finish_reason") == "stop"
        row.update(selected=selected, case_index=i)
        return row

    before = b.stats(url)["resident_prefill_tokens"]
    with (folder / "rows.jsonl").open("x") as out:
        def save(row):
            print(json.dumps(row), file=out, flush=True)
            if "error" in row:
                raise RuntimeError(row["error"])
            if row["case_index"] or row["selected"]:
                if row.get("cached", 0) < 480000:
                    raise RuntimeError("expected one shared long prefix")

        cold = trial((0, False))
        save(cold)
        print("shared archive cold", cold["usage"], flush=True)
        # Confirm reuse before concurrent clients enter the serving slot.
        save(trial((1, False)))
        todo = [(i, False) for i in range(2, 20)] + [(i, True) for i in range(len(cases))]
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            for n, row in enumerate(pool.map(trial, todo), 3):
                save(row)
                if n % 20 == 0:
                    print("archive", n, flush=True)
    rows = holdout.read_rows(folder / "rows.jsonl")
    total = b.stats(url)["resident_prefill_tokens"] - before
    if total != sum(r["usage"]["prompt_tokens"] - r["cached"] for r in rows):
        raise RuntimeError("resident prefill counter mismatch")
    report = dict(prefill=total, cached=rows[1]["cached"])
    for selected, name in [(False, "native"), (True, "selected")]:
        arm = [r for r in rows if r["selected"] == selected]
        n = sum(r["passed"] for r in arm)
        report[name] = dict(passed=n, total=len(arm), ci95=holdout.interval(n, len(arm)))
    print(report, flush=True)
    (folder / "summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.url, args.output, args.train)
