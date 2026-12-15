"""Train or score an opt-in reader that may decline to choose any retrieved note."""

import argparse
from collections import Counter
from contextlib import chdir
import gzip
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

from addon import read_kit, write, write_inputs, SCRIPTS
from addon_examples import rehearsal
from check_gates import rows
from evaluate_lm import normalized, score
from export import archive
from note_choices import train_label, extract
from notes import Notes, context, words
from run import adapters, digest
from score_notes import measure
from unpack import unpack

INPUTS = ("notes.jsonl.gz", "examples/notes_closed_dev.jsonl", "examples/notes_closed.jsonl")
TAG = "verify"


def target(item, rng=None):
    lines = item["context"].split("\n")
    if not 1 <= len(lines) <= 3 or any(
        not line.startswith("Q: ") or line.count(" A: ") != 1 for line in lines
    ):
        return None
    if not any(normalized(a, "open_nq") for a in [item["answer"], *item["aliases"]]):
        return None
    chosen = train_label(item, rng)
    if chosen is None:
        chosen = {**item, "answer": "?", "aliases": []}
    return {**chosen, "tags": [TAG]}


def passage_key(text):
    return tuple(sorted(" ".join(s.casefold().split()) for s in text.split("\n")))


def sample(index, held, seed, limit=90000):
    """Retrieve without the source row. Use natural misses as hard negatives."""
    rng = random.Random(seed)
    forbidden = {tuple(words(x["question"])) for x in held}
    blocked = {passage_key(x["context"]) for x in held}
    order = list(range(len(index.qa)))
    rng.shuffle(order)
    train = []
    for i in order:
        q, a = index.qa[i]
        key = tuple(words(q))
        if key in forbidden:
            raise ValueError("held-out question appears in notes")
        group = [index.qa[j] for j, _ in index.search(q, 3, skip=i) if tuple(words(index.qa[j][0])) != key]
        text = context(group)
        fingerprint = passage_key(text)
        if not group or fingerprint in blocked:
            continue
        item = target(dict(question=q, answer=a, context=text, aliases=[], kind="note"), rng)
        if item:
            train.append(item)
            blocked.add(fingerprint)
        if len(train) == limit:
            break
    return train


def interval(right, n, z=1.959963984540054):
    if n == 0:
        return None
    p = right / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def assess(cases, outputs, notes):
    if not cases or len(cases) != len(outputs):
        raise ValueError("incomplete evaluation")
    stats = Counter(n=len(cases), right=0, wrong=0, abstained=0, invalid=0)
    for item, reply in zip(cases, outputs, strict=True):
        ids, label = item["note_ids"], reply.get("choice", "")
        if ids != reply.get("note_ids", []) or [v["id"] for v in reply["active"]] != [TAG]:
            raise ValueError("wrong notes or reader")
        stop = reply["stop_reason"]
        if stop == "abstained" and label == "?" and not reply["answer"]:
            stats["abstained"] += 1
        elif stop == "invalid_choice" and not reply["answer"]:
            stats["invalid"] += 1
        elif stop == "eos_token" and reply["answer"] and reply["answer"] == extract(label, ids, notes):
            stats["right" if score(item, reply["answer"])["exact"] else "wrong"] += 1
        else:
            raise ValueError("inconsistent note prediction")
    emitted = stats["right"] + stats["wrong"]
    return {
        **stats,
        "emitted": emitted,
        "coverage": emitted / len(cases),
        "precision": stats["right"] / emitted if emitted else None,
        "precision_ci95": interval(stats["right"], emitted),
        "all_exact": stats["right"] / len(cases),
    }


def interpret(case, output, notes):
    ids = case["note_ids"]
    choice = output["answer"]
    answer = extract(choice, ids, notes)
    reason = "abstained" if choice == "?" else "eos_token" if answer else "invalid_choice"
    return dict(choice=choice, answer=answer, note_ids=ids, stop_reason=reason, active=output["active"])


def read_notes(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f]


def train(kit, dataset, out, work):
    from qa_common import tokenize_supervised
    from tasks import SEED
    from tokenizers import Tokenizer

    _, original = read_kit(kit, work)
    folder = work / "inputs"
    unpack(dataset, folder)
    if set(json.loads((folder / "manifest.json").read_bytes())) != set(INPUTS):
        raise ValueError("unexpected reader inputs")
    notes = read_notes(folder / INPUTS[0])
    dev, test = (rows(folder / p) for p in INPUTS[1:])
    index = Notes(notes)
    held = dev + test
    questions = {tuple(words(x["question"])) for x in held}
    if len(questions) != len(held) or any(tuple(words(q)) in questions for q, _ in notes):
        raise ValueError("duplicate or contaminated held-out queries")
    for x in held:
        ids = [i for i, _ in index.search(x["question"])]
        if ids != x["note_ids"] or x["context"] != context([notes[i] for i in ids]):
            raise ValueError("retrieval mismatch")
    print("Index verified", len(notes), len(held))
    tok = Tokenizer.from_file(str(work / "base/tokenizer.json"))

    def usable(examples):
        return [x for x, _, _ in tokenize_supervised(examples, tok, 176)]

    train_rows = usable(sample(index, held, SEED + 503))
    valid = usable([t for x in dev if (t := target(x)) is not None])
    counts = Counter(x["answer"] for x in train_rows)
    print("training", counts, "development", len(valid))
    del index
    with chdir(work):
        Path("public").mkdir()
        qa = Path("examples")
        qa.mkdir()
        _, background = rehearsal()
        write_inputs(qa, {"train": train_rows, "dev": valid}, background)
        for name, group in [("dev", dev), ("test", test)]:
            write(qa / f"verify_{name}.jsonl", [{**x, "tags": [TAG]} for x in group])
    del train_rows, background

    def run(script, *args):
        subprocess.run([sys.executable, "-u", SCRIPTS / script, *args], cwd=work, check=True)

    run(
        "train_addon.py",
        "--base",
        "base",
        "--bank",
        "bank",
        "--id",
        TAG,
        "--train",
        "examples/addon_train.jsonl",
        "--dev",
        "examples/addon_dev.jsonl",
        "--out",
        "new",
        "--rank",
        "8",
        "--alpha",
        "16",
        "--batch",
        "80",
        "--length",
        "176",
        "--epochs",
        "3",
        "--warm",
        "0",
        "--lr",
        "0.001",
        "--requires-context",
    )
    run(
        "bench_bank.py",
        "--base",
        "base",
        "--cases",
        "examples/verify_dev.jsonl",
        "examples/verify_test.jsonl",
        "--bank",
        "bank",
        "new/adapters",
        "--rounding",
        "x86",
        "--out",
        "reports",
        "--ablate",
    )
    if any(digest(work / p) != h for p, h in original.items()):
        raise ValueError("starter changed")
    report = {"kit": digest(kit), "dataset": digest(dataset), "training": dict(counts)}
    files = ["metrics.json", "new/history.json", *adapters("new/adapters", [TAG])]
    for name in ["dev", "test"]:
        data, answers = f"examples/verify_{name}.jsonl", f"reports/verify_{name}.json"
        cases = rows(work / data)
        raw = json.loads((work / answers).read_bytes())
        if raw["cases_sha256"] != digest(work / data):
            raise ValueError("mismatched held-out cases")
        preds = [interpret(x, raw["outputs"]["oracle"][str(i)], notes) for i, x in enumerate(cases)]
        report[name] = assess(cases, preds, notes)
        print(name, report[name])
        files.extend([data, answers])
    (work / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    archive(work, out, files)


def native(args):
    cases = rows(args.cases)
    notes = read_notes(args.notes)
    if args.notes.name != "notes.jsonl.gz":
        raise ValueError("expected notes.jsonl.gz")
    requests = "".join(json.dumps(dict(question=x["question"], max_tokens=16)) + "\n" for x in cases)
    command = [
        args.cli.resolve(),
        "ask",
        "--bundle",
        args.bundle,
        "--notes",
        args.notes.parent,
        "--use",
        TAG,
        "--jsonl",
    ]
    raw = subprocess.check_output(command, input=requests, text=True)
    outputs = [json.loads(line) for line in raw.split("\n") if line]
    result = assess(cases, outputs, notes)
    print(result)
    report = {
        "cases_sha256": digest(args.cases),
        "files": {
            p.name: digest(p)
            for p in [args.cli, args.notes, args.notes.parent / "verify.needle", args.bundle / "base.mll"]
        },
        "selective": result,
        "comparison": measure(cases, outputs, notes),
        "outputs": outputs,
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, type=Path)
    commands = ap.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser("inputs")
    inputs.add_argument("folder", type=Path)
    for mode, names in [("train", ["kit", "dataset"]), ("native", ["cli", "bundle", "cases", "notes"])]:
        sub = commands.add_parser(mode)
        for name in names:
            sub.add_argument("--" + name, type=Path, required=True)
    args = ap.parse_args()
    if args.command == "train":
        with tempfile.TemporaryDirectory() as tmp:
            train(args.kit, args.dataset, args.out, Path(tmp) / "run")
    elif args.command == "native":
        native(args)
    else:
        archive(args.folder, args.out, INPUTS)
