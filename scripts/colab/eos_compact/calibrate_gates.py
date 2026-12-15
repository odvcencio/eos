"""Calibrate independent LM token probes on broader negatives, then freeze them."""

import argparse
from collections import Counter, defaultdict
import hashlib
import heapq
import json
from pathlib import Path
import shutil
import tempfile
import unicodedata

import numpy as np
from tokenizers import Tokenizer

from gates import encode, predict
from prepare import OUT
from qa_common import read_cases, source_id
from robust_gates import fit_gates, report
from tasks import QA, SPECIALISTS, stream

TASKS = (*SPECIALISTS, "calendar")
SPLITS = ("test", "paraphrase", "calendar_test", "fresh", "contrast", "closed")


def cut(scores, truth):
    # Preserve at least 99.5% empirical positive recall when feasible.
    # Avoid an extreme cutoff from nearly saturated development positives.
    if not (truth.any() and (~truth).any() and np.isfinite(scores).all()):
        raise ValueError("need finite positive and negative calibration data")
    positive = np.sort(scores[truth])
    return float(np.clip(positive[len(positive) // 200], 1.0e-7, 0.95))


def key(text):
    normal = unicodedata.normalize("NFKC", text).casefold()
    return hashlib.sha256(" ".join(normal.split()).encode()).digest()


def negatives(blocked):
    # Sample each stratum by stable normalized question hash, without answers.
    pools = defaultdict(dict)
    for line in (QA / "general.jsonl").open():
        example = json.loads(line)
        q = example["question"]
        digest = key(q)
        if digest in blocked or example["tags"]:
            continue
        part = "open" if example["kind"] in ("open_nq", "trivia") else "other"
        pools[part].setdefault(digest, q)
    train = []
    dev = []
    for name, count in [("open", 40000), ("other", 30000)]:
        pool = pools[name]
        chosen = heapq.nsmallest(count + 2048, (k for k in pool if k not in blocked))
        if len(chosen) != count + 2048:
            raise ValueError("insufficient unique questions")
        blocked.update(chosen)
        for i, digest in enumerate(chosen):
            (dev if i < 2048 else train).append({"question": pool[digest], "tags": []})
    return train, dev


def evaluate(gates, examples, tok):
    counts = defaultdict(Counter)
    for x, codes in zip(examples, encode(tok, examples), strict=True):
        _, active = predict(gates, codes)
        tags = set(x["tags"])
        group = "pair" if len(tags) > 1 else ("single" if tags else "untagged")
        if x["kind"] == "informal":
            group = "informal"
        counts[group].update(n=1, correct=int(set(active) == tags), active=int(bool(active)))
    return dict(counts)


def read_sources(roots):
    result = {}
    for root in roots:
        for path in sorted(root.glob("*/needle_spec.json")):
            spec = json.loads(path.read_text())
            name = spec["id"]
            if name != path.parent.name or name in result or name not in TASKS:
                raise ValueError("unexpected or duplicate adapter")
            result[name] = (path.parent, spec)
    if set(result) != set(TASKS):
        raise ValueError("expected the four trained tasks")
    return result


def train(out, baseline=None):
    tok = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    train = read_cases("specialists") + read_cases("counter_all_train")
    dev = read_cases("dev") + read_cases("counter_all_dev")
    reserved = {key(ex["question"]) for ex in train + dev}
    more, calibration = negatives(reserved)
    dev += calibration
    gates = fit_gates(TASKS, train + more, dev, tok, cap=400, cut_fn=cut)
    report(gates, dev, tok, out)
    # The probe fits and thresholds are frozen before scoring any test rows.
    prior = read_sources(baseline or [Path("robust/adapters"), Path("counter_all/adapters")])
    old = {name: spec["token_gate"] for name, (_, spec) in prior.items()}
    summary = {
        "tokenizer": hashlib.sha256((OUT / "tokenizer.json").read_bytes()).hexdigest(),
        "extra_negatives": len(more),
        "calibration": len(calibration),
        "scores": {},
    }
    for group in [*SPLITS, "science"]:
        if group == "science":
            examples = [
                {"kind": "science", "question": e["question"], "tags": []}
                for e in stream("sciq_dev")
                if key(e["question"]) not in reserved
            ]
        else:
            examples = read_cases(group)
        scores = {
            name: evaluate(probe, examples, tok)
            for name, probe in [("original", old), ("calibrated", gates)]
        }
        summary["scores"][group] = scores
        print(group, json.dumps(scores))
    (out / "calibration.json").write_text(json.dumps(summary, indent=2))


def publish(out, source, base, roots):
    metadata = json.loads((source / "calibration.json").read_text())
    if hashlib.sha256((base / "tokenizer.json").read_bytes()).hexdigest() != metadata["tokenizer"]:
        raise ValueError("different token vocabulary")
    gates = json.loads((source / "probes/gates.json").read_text())
    identity = source_id(base)
    if out.exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        staging = Path(tmp) / "adapters"
        for name, (folder, spec) in read_sources(roots).items():
            if spec["base_model"] != identity:
                raise ValueError("different causal checkpoint")
            dest = staging / name
            dest.mkdir(parents=True)
            for file in ("adapter_config.json", "adapter_model.safetensors"):
                shutil.copyfile(folder / file, dest / file)
                if (folder / file).read_bytes() != (dest / file).read_bytes():
                    raise ValueError("adapter bytes changed")
            (dest / "needle_spec.json").write_text(
                json.dumps({**spec, "token_gate": gates[name]}, allow_nan=False)
            )
        staging.rename(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--baseline", nargs="+", type=Path, help="reference gates used for reporting only")
    ap.add_argument("--profile", type=Path)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--bank", nargs="+", type=Path)
    args = ap.parse_args()
    if args.baseline and (args.profile or args.base or args.bank):
        ap.error("--baseline is only available when fitting")
    if args.profile and args.base and args.bank:
        publish(args.out, args.profile, args.base, args.bank)
    elif args.profile or args.base or args.bank:
        ap.error("need all of --profile, --base and --bank to export calibrated adapters")
    else:
        train(args.out, args.baseline)
