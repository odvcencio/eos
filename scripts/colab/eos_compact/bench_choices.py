"""Compare closed-set document predictions without rewarding output format compliance."""

import argparse
from itertools import product
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from bank import coefficients, install, read_bank
from bench_answers import prompt
from bench_language import Language
from check_gates import rows
from evaluate_lm import summary
from gates import encode, predict
from run import digest
from tasks import render
from text_tasks import LABELS


def labels(question):
    # Only inspect the instruction. A document or gold label must not change the menu.
    markers = {"News topic:": LABELS["news"], "Review sentiment:": LABELS["review"]}
    found = re.findall(r"News topic:|Review sentiment:", question)
    if not found or len(set(found)) != len(found):
        raise ValueError("absent or repeated choice list")
    return [" | ".join(p) for p in product(*(markers[m] for m in found))]


def positions(sequences):
    tokens, coords, targets, lengths = [], [], [], []
    for i, (prefix, label) in enumerate(sequences):
        if not prefix or not label:
            raise ValueError("need nonempty prompt and label")
        # The first label token is predicted from the last prompt state.
        tokens.append(prefix + label[:-1])
        lengths.append(len(label))
        coords.extend((i, len(prefix) - 1 + k) for k in range(len(label)))
        targets.extend(label)
    return tokens, coords, targets, lengths


def likelihoods(lm, sequences):
    tokens, coords, targets, lengths = positions(sequences)
    logits = lm.logits(tokens, coords)
    log_probs = -F.cross_entropy(logits, torch.tensor(targets, device=logits.device), reduction="none")
    sums = torch.stack([part.sum() for part in log_probs.split(lengths)]).tolist()
    return [(value, value / k) for value, k in zip(sums, lengths, strict=True)]


def load_needles(lm, model, roots):
    bank = {}
    identity = {}
    for root in roots:
        names = sorted(p.parent.name for p in root.glob("*/needle_spec.json"))
        if not names or set(names) & set(bank):
            raise ValueError("missing or duplicate needle")
        bank.update(read_bank(root, model, names))
        for name in names:
            for filename in ("needle_spec.json", "adapter_model.safetensors"):
                identity[name + "/" + filename] = digest(root / name / filename)
    active = install(lm.model, bank) if bank else [None]
    gates = {name: spec["token_gate"] for name, (spec, _) in bank.items()}
    ranks = {name: spec["rank"] for name, (spec, _) in bank.items()}
    return active, gates, ranks, identity


@torch.inference_mode()
def run(args):
    lm = Language(args.model)
    if args.bank and not lm.local:
        raise ValueError("needles require a matching EOS base")
    active, gates, ranks, identity = load_needles(lm, args.model, args.bank)
    for file in args.cases:
        examples = rows(file)
        choices = [labels(x["question"]) for x in examples]
        prefixes = [lm.encode(render(x) if lm.local else prompt(lm.tok, x)) for x in examples]
        if gates:
            routing = [
                predict(gates, codes, x["context"])[1]
                for x, codes in zip(examples, encode(lm.tok, examples), strict=True)
            ]
        jobs = [(i, s, lm.encode(s)) for i, options in enumerate(choices) for s in options]
        jobs.sort(key=lambda job: len(prefixes[job[0]]) + len(job[2]))
        result = [{} for _ in examples]
        for start in range(0, len(jobs), args.batch):
            group = jobs[start : start + args.batch]
            if gates:
                active[0] = coefficients([routing[i] for i, _, _ in group], ranks)
            output = likelihoods(lm, [(prefixes[i], ids) for i, _, ids in group])
            for (i, s, _), scores in zip(group, output, strict=True):
                result[i][s] = scores
        answers = {}
        for ix, mode in enumerate(("sum", "mean")):
            answers[mode] = {
                i: {"answer": max(menu, key=lambda s: result[i][s][ix])} for i, menu in enumerate(choices)
            }
        if any(x["answer"] not in menu for x, menu in zip(examples, choices, strict=True)):
            raise ValueError("label missing from menu")
        scores = {key: summary(examples, values) for key, values in answers.items()}
        report = {
            "cases_sha256": digest(file),
            "model": args.model,
            "identity": lm.identity,
            "adapter_files": identity,
            "scores": scores,
            "outputs": answers,
            "log_probability_sum_mean": result,
        }
        path = args.out / (file.stem + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, allow_nan=False))
        print(path, {m: {k: v["exact"] for k, v in parts.items()} for m, parts in scores.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bank", nargs="+", type=Path, default=[])
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument(
        "--cases",
        nargs="+",
        type=Path,
        default=[Path("examples/classify.jsonl"), Path("examples/imdb.jsonl")],
    )
    run(ap.parse_args())
