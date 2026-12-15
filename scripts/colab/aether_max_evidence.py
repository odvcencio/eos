"""Fit and compare a short-context Aether Max evidence adapter on a Colab GPU.

Run with a prepared TQ3 cache and an Eos CUDA binary. All examples are synthetic.
Only the semantic copy head is trained. The underlying checkpoint stays frozen.
"""
import argparse
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_qwen4_semantic as ev
import qwen4_semantic_data as data
from train_qwen4_semantic import contrastive


REVISION = "c06f0c19d9411aba77f8d5948f69ae825c7161cb"
CONTEXT = 8192
TRAIN, VALID, TEST = 24, 8, 24


def dataset(split):
    """Verify each chain against the rendered records, including inactive decoys."""
    count = {"train": TRAIN + VALID, "test": TEST}[split]
    entities = data.identities(split)[:count]
    layouts = data.STYLES[split]
    styles = {key: layouts[i % len(layouts)] for i, triple in enumerate(entities) for key in triple}
    rows = [r for r in data.make_rows(split) if r.left in styles]
    lines = [data.render(r, styles[r.left]) for r in rows]
    if len(rows) != count * 6 or list(map(data.parse, lines)) != rows:
        raise ValueError("missing or corrupted evidence")
    index = data.index_archive(lines)
    examples = []
    for i, (project, symbol, owner) in enumerate(entities):
        answer, sources = data.verified_chain(index, project)
        values = json.loads(answer)
        if values["b_symbol"] != symbol or values["d_owner"] != owner:
            raise ValueError("chain mismatch")
        examples.append(dict(seed=f"max-short-{split}-{i}", question=data.question(project, split, i),
                             answer=answer, sources=sources, style=styles[project]))
    return dict(task="semantic-v1", archive="\n".join(lines), examples=examples, response_format=data.FORMAT)


def challenge():
    """Change the answer for every test project while keeping the same six-field schema."""
    original = dataset("test")
    projects = data.identities("test")[:TEST]
    # Preserve a complete chain and make every active symbol different from
    # both the original and the adjacent inactive decoy.
    new_symbols = {p: projects[(i + 5) % TEST][1] for i, (p, _, _) in enumerate(projects)}
    lines = []
    for line in reversed(original["archive"].splitlines()):
        row = data.parse(line)
        if row.role == "binding" and row.status in data.ACTIVE:
            row = row._replace(right=new_symbols[row.left])
        lines.append(data.render(row, "brief"))
    index = data.index_archive(lines)
    cases = []
    for i, (project, _, _) in enumerate(projects):
        answer, sources = data.verified_chain(index, project)
        cases.append(dict(seed=f"max-changed-{i}", question=data.question(project, "dev", i),
                          answer=answer, sources=sources, style="brief"))
    return dict(task="semantic-v1", archive="\n".join(lines), examples=cases, response_format=data.FORMAT)


def verify_trace(rows, examples):
    """Check the six native readouts per chain before allowing an optimizer step."""
    if len(rows) != len(examples) * len(data.FIELDS):
        raise ValueError("incomplete trace")
    steps = iter(rows)
    for case in examples:
        answer = json.loads(case["answer"])
        last, length = -1, None
        for field, source in zip(data.FIELDS, case["sources"], strict=True):
            row = next(steps)
            n = row["prompt_tokens"]
            if (row["revision"] != REVISION or row["seed"] != case["seed"]
                    or row["value"] != answer[field] or row["source"] != source
                    or type(row["source"]) is not int or type(row["position"]) is not int
                    or row["position"] <= last or type(n) is not int or not 2048 <= n <= CONTEXT
                    or length not in (None, n)):
                raise ValueError("unverified teacher sequence, context or source")
            last, length = row["position"], n
            hidden = row["hidden"]
            if len(hidden) != 2048 or not all(type(x) in (int, float) and math.isfinite(x) for x in hidden):
                raise ValueError("invalid hidden state")
            pos, groups = row["positive"], row["groups"]
            if type(pos) is not int or not 0 <= pos < len(groups) or groups[pos]["count"] != 1:
                raise ValueError("missing or ambiguous source")
            for group in groups:
                keys = group["keys"]
                if (type(group["count"]) is not int or group["count"] < 1 or not isinstance(keys, list)
                        or not keys or any(not isinstance(k, str) or not 0 < len(k) <= 64 for k in keys)
                        or len(set(keys)) != len(keys)):
                    raise ValueError("invalid semantic group")
            if not any(k.startswith("link/") for k in groups[pos]["keys"]):
                raise ValueError("unaligned source")
            row["query"] = []


def save(path, value):
    with path.open("x") as out:
        json.dump(value, out, allow_nan=False)


def fit(out):
    trace = (out / "states.jsonl").read_text()
    rows = [json.loads(line) for line in trace.splitlines()]
    verify_trace(rows, dataset("train")["examples"])
    import torch
    from train_qwen4_native import fit_pointer

    torch.manual_seed(0)
    torch.set_num_threads(3)
    cut = TRAIN * len(data.FIELDS)
    head, report = fit_pointer(list(contrastive(rows[:cut])), list(contrastive(rows[cut:])),
                               "cuda", epochs=500, shifts=2)
    if not 0 < len(head["keys"]) <= 4096 or head["query"]:
        raise ValueError("unexpected copy head vocabulary")
    weights = dict(version=2, revision=REVISION, hidden=2048, **head)
    report.update(revision=REVISION, train_chains=TRAIN, validation_chains=VALID,
                  trace_sha256=data.digest(trace), parameters=len(head["keys"]) * 2048,
                  gpu=torch.cuda.get_device_name(), conditions=["source", "without_links"])
    (out / "fit").mkdir()
    save(out / "fit/adapter.json", weights)
    save(out / "fit/metrics.json", report)
    print(json.dumps(report), flush=True)


def command(args, block):
    return [str(args.eos), "serve", "--listen", "127.0.0.1:0", "--warmup=false",
            "--qwen4-cache", str(args.cache), "--lm-backend", "cuda",
            "--qwen4-expert-format", "tq3", "--qwen4-expert-storage", "gpu",
            "--qwen4-profile", "resident", "--qwen4-prefill-block", str(block),
            "--qwen4-tq3-norm-bytes", "1", "--qwen4-fp16-state", "all", "--qwen4-kv-format", "q4",
            "--qwen4-shared-format", "bf16", "--qwen4-expert-uva-layers", "0",
            "--qwen4-expert-uva-banks", str(args.banks), "--max-length", str(CONTEXT),
            "--qwen4-prefix-cache-mib", "256", "--qwen4-continuation-cache",
            "--qwen4-shared-prefix", "--qwen4-max-batch", "1"]


def trace(args):
    out = args.out
    teacher = out / "teacher.json"
    if json.loads(teacher.read_text()) != dataset("train"):
        raise ValueError("changed teacher data")
    # The last full block must end before the question changes. Shift the
    # boundary once if Eos reports that the first question crossed it.
    for block in (1024, 960):
        states = out / f"states-{block}.jsonl"
        log = out / f"trace-{block}.log"
        with log.open("x") as stream:
            result = subprocess.run(command(args, block) + ["--qwen4-trace-in", str(teacher),
                                    "--qwen4-trace-out", str(states)], stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode == 0:
            verify_trace([json.loads(line) for line in states.read_text().splitlines()],
                         dataset("train")["examples"])
            states.rename(out / "states.jsonl")
            save(out / "trace.json", dict(block=block, revision=REVISION))
            return
        error = log.read_text()
        if block == 960 or "training archive not shared at sequence" not in error:
            raise RuntimeError(f"Eos trace failed, see {log}\n{error[-1500:]}")


def summarize(test, rows):
    hits, fields = [], [0] * len(data.FIELDS)
    for case, row in zip(test["examples"], rows, strict=True):
        prompt = test["archive"] + "\n\n" + case["question"]
        if ("error" in row or row["seed"] != case["seed"] or row["prompt_sha256"] != data.digest(prompt)
                or row["request_sha256"] != data.digest(json.dumps(ev.payload(prompt)))
                or not 2048 <= row["usage"]["prompt_tokens"] <= CONTEXT
                or not 0 < row["elapsed_s"] < math.inf):
            raise ValueError("changed request, failed inference or invalid measurement")
        matches = ev.score(row["content"], case)
        hits.append(all(matches) and row["finish_reason"] == "stop")
        for i, correct in enumerate(matches):
            fields[i] += correct
    times = [r["elapsed_s"] for r in rows]
    return dict(total=len(rows), passed=sum(hits), per_field=dict(zip(data.FIELDS, fields)),
                incomplete=sum(r["finish_reason"] != "stop" for r in rows),
                first_s=times[0], warm_median_s=statistics.median(times[1:]),
                warm_p95_s=sorted(times[1:])[math.ceil(.95 * (len(rows)-1)) - 1],
                correct_per_second=sum(hits) / sum(times),
                cached_requests=sum(r["cached"] > 0 for r in rows)), hits


def run_arm(args, block, test, name, prefix=""):
    cmd = command(args, block)
    if name == "trained":
        cmd.extend(["--qwen4-semantic-adapter", str(args.out / "fit/adapter.json")])
    log = args.out / f"{prefix}{name}.log"
    rows = []
    with log.open("x") as stream, (args.out / f"{prefix}{name}.jsonl").open("x") as results:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 360
            while not (match := re.search(r"HTTP listening on (http://127\.0\.0\.1:\d+)", log.read_text())):
                if proc.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(f"Eos failed to start, see {log}\n{log.read_text()[-1500:]}")
                time.sleep(.5)
            for case in test["examples"]:
                row = ev.trial(match[1], test["archive"], case)
                print(json.dumps(row, allow_nan=False), file=results, flush=True)
                if "error" in row:
                    raise RuntimeError(row["error"])
                rows.append(row)
                print(prefix + name, case["seed"], row["usage"]["prompt_tokens"], row["finish_reason"], flush=True)
        finally:
            ev.bench._stop(proc)
    return summarize(test, rows)


def evaluate(args):
    out = args.out
    test = dataset("test")
    if json.loads((out / "test.json").read_text()) != test:
        raise ValueError("changed holdout")
    block = json.loads((out / "trace.json").read_text())["block"]
    adapter_hash = data.digest((out / "fit/adapter.json").read_text())
    prefix = ""
    if args.stage == "challenge":
        if adapter_hash != json.loads((out / "comparison.json").read_text())["adapter_sha256"]:
            raise ValueError("adapter changed after the first comparison")
        prefix = "challenge-"
        test = challenge()
        save(out / "challenge.json", test)
        # Reverse arm order to expose cache-warming effects.
        trained, after = run_arm(args, block, test, "trained", prefix)
        baseline, before = run_arm(args, block, test, "baseline", prefix)
    else:
        baseline, before = run_arm(args, block, test, "baseline")
        trained, after = run_arm(args, block, test, "trained")
    comparison = dict(revision=REVISION, adapter_sha256=adapter_hash, block=block, banks=args.banks,
                      baseline=baseline, trained=trained,
                      gained=sum(b and not a for a, b in zip(before, after, strict=True)),
                      lost=sum(a and not b for a, b in zip(before, after, strict=True)))
    save(out / f"{prefix}comparison.json", comparison)
    print(json.dumps(comparison), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument("--cache", type=Path, default=Path("/content/max"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--banks", type=int, default=0, help="expert banks to spill to pinned host RAM")
    parser.add_argument("--stage", choices=("all", "prepare", "trace", "fit", "evaluate", "challenge"), default="all")
    args = parser.parse_args()
    if args.stage in ("all", "prepare"):
        args.out.mkdir(parents=True, exist_ok=True)
        save(args.out / "teacher.json", dataset("train"))
        save(args.out / "test.json", dataset("test"))
    if args.stage in ("all", "trace"):
        trace(args)
    if args.stage == "fit":
        fit(args.out)
    if args.stage == "all":
        # Exit the CUDA training process before loading either Eos server.
        subprocess.run([sys.executable, __file__, "--stage", "fit", "--out", str(args.out)], check=True)
    if args.stage in ("all", "evaluate", "challenge"):
        evaluate(args)


if __name__ == "__main__":
    main()
