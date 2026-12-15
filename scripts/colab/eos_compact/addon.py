"""Train one plug-in against a sealed checkpoint without running pretraining."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from addon_examples import (
    additional_test,
    custom,
    dates,
    expose_frozen,
    rehearsal,
    train_pairs,
    validate_id,
)
from addon_kit import BANK, verify_binding
from check_gates import rows
from compare_deployment import compare
from evaluate_lm import score
from export import archive
from run import adapters, causal_model, digest
from unpack import unpack

SCRIPTS = Path(__file__).resolve().parent


def breakdown(examples, report, name, demo):
    modes = {}
    for mode, outputs in report["outputs"].items():
        if set(outputs) != {str(i) for i in range(len(examples))}:
            raise ValueError(f"missing output in {mode}")
        by_group = defaultdict(Counter)
        for i, ex in enumerate(examples):
            partner = next((t for t in ex["tags"] if t != name), None)
            key = "paired_" + partner if partner else ("new_template" if demo and i % 5 == 1 else "single")
            response = outputs[str(i)]
            active = sorted(entry["id"] for entry in response["active"])
            for g in (key, "all"):
                by_group[g].update(
                    n=1,
                    exact=score(ex, response["answer"])["exact"],
                    correct_selection=int(active == ex["tags"]),
                )
        modes[mode] = dict(by_group)
    return modes


def write(path, cases):
    with path.open("x", encoding="utf-8") as stream:
        for case in cases:
            print(json.dumps(case, ensure_ascii=False, allow_nan=False), file=stream)


def write_inputs(folder, splits, background):
    for part, cases in splits.items():
        write(folder / ("addon_" + part + ".jsonl"), cases)
    write(folder / "specialists.jsonl", background["train"])
    write(folder / "instructions.jsonl", background["instructions"])
    write(folder / "dev.jsonl", background["dev"])
    write(folder / "retention.jsonl", background["test"])


def read_kit(path, work):
    unpack(path, work)
    hashes = json.loads((work / "manifest.json").read_bytes())
    if set(hashes) != set(causal_model("base") + adapters("bank", BANK)):
        raise ValueError("unexpected starter kit contents")
    return verify_binding(work), hashes


def train(args, work):
    name = args.id
    bank, original = read_kit(args.kit, work)
    validate_id(name, bank)
    demo = args.data is None
    if demo and (name != "dates" or args.requires_context):
        raise ValueError("use --data for your own task")
    if not 1 <= args.epochs <= 100 or not 8 <= args.length <= 512:
        raise ValueError("invalid epoch count or sequence length")
    if not demo:
        splits = custom(args.data, name, bank, args.requires_context)

    def run(script, *opts):
        subprocess.run([sys.executable, "-u", SCRIPTS / script, *opts], cwd=work, check=True)

    # Work in an isolated directory containing only the allowlisted kit.
    from contextlib import chdir
    from tasks import QA
    from tokenizers import Tokenizer

    with chdir(work):
        Path("public").mkdir()
        QA.mkdir()
        partners, background = rehearsal()
        if demo:
            splits = dates(partners)
            write(QA / "followup.jsonl", additional_test(splits, partners))
            if args.ordering_pairs:
                splits["train"] = train_pairs(splits, partners, args.ordering_pairs)
        elif args.ordering_pairs:
            raise ValueError("ordering pairs apply only to the date demo")
        if args.expose:
            splits["train"] = expose_frozen(
                splits["train"], bank, Tokenizer.from_file("base/tokenizer.json")
            )
        write_inputs(QA, splits, background)

    task = "examples/addon_test.jsonl"
    previous = "examples/retention.jsonl"
    cases = [("test", task), ("retention", previous)]
    if demo:
        cases.append(("followup", "examples/followup.jsonl"))
    common = ["--base", "base", "--cases", *(v for _, v in cases), "--bank", "bank"]
    run(
        "train_addon.py",
        "--base",
        "base",
        "--bank",
        "bank",
        "--id",
        name,
        "--train",
        "examples/addon_train.jsonl",
        "--dev",
        "examples/addon_dev.jsonl",
        "--out",
        "new",
        "--epochs",
        str(args.epochs),
        "--warm",
        str(min(1, args.epochs - 1)),
        "--rank",
        "8",
        "--alpha",
        "16",
        "--length",
        str(args.length),
        "--batch",
        "80",
        "--lr",
        "0.0015",
        *(["--requires-context"] if args.requires_context else []),
    )
    run("bench_bank.py", *common, "--out", "before")
    run("bench_bank.py", *common, "new/adapters", "--out", "after")
    if any(digest(work / p) != h for p, h in original.items()):
        raise ValueError("starter weights changed")

    result = {"id": name, "kit_sha256": digest(args.kit), "demo": demo, "unchanged_files": len(original)}
    result.update(
        expose=args.expose, ordering_pairs=args.ordering_pairs, training_rows=len(splits["train"])
    )
    for key, filename in cases:
        path = work / filename
        a, b = [json.loads((work / d / (path.stem + ".json")).read_bytes()) for d in ["before", "after"]]
        examples = rows(path)
        for n, h in a["adapter_files"].items():
            if b["adapter_files"].get(n) != h:
                raise ValueError(f"existing adapter changed: {n}")
        if a["base"] != b["base"]:
            raise ValueError("wrong base")
        result[key] = {
            k.replace("native", "after").replace("simulated", "before"): v
            for k, v in compare(examples, digest(path), b, a).items()
        }
        if key != "retention":
            prefix = "" if key == "test" else key + "_"
            result[prefix + "before"] = breakdown(examples, a, name, demo)["auto"]
            result[prefix + "after"] = breakdown(examples, b, name, demo)["auto"]
    print(json.dumps(result, indent=2))
    (work / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    outputs = list(adapters("new/adapters", [name])) + ["new/history.json", "metrics.json"]
    if demo:
        outputs.extend(
            [
                task,
                previous,
                "examples/followup.jsonl",
                "before/followup.json",
                "after/followup.json",
                "before/addon_test.json",
                "after/addon_test.json",
                "before/retention.json",
                "after/retention.json",
            ]
        )
    archive(work, args.out, outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, help="custom train/dev/test JSONL, omit for ISO date example")
    parser.add_argument("--id", default="dates")
    parser.add_argument("--requires-context", action="store_true")
    parser.add_argument("--ordering-pairs", type=int, choices=(0, 384), default=0)
    parser.add_argument(
        "--expose", action="store_true", help="also train on collisions with frozen classifiers"
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--length", type=int, default=96)
    args = parser.parse_args()
    if args.out.exists() or args.out.is_symlink():
        parser.error("choose a new --out file")
    with tempfile.TemporaryDirectory() as temp:
        train(args, Path(temp) / "student")
