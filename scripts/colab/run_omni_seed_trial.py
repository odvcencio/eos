#!/usr/bin/env python3
"""Compare 256d Omni seeds with the same teacher rows, optimizer, Q8 export and BEIR splits."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from omni_sources import sha256_file


def trial_settings(idf_corpus: Path | None):
    """Compare donors with matched preprocessing and measure its effect on the mix."""
    for source in ("random", "inkling", "qwen4", "both"):
        yield source, source, []
    yield "both-whiten", "both", ["--whiten"]
    if idf_corpus:
        idf = ["--idf-corpus", idf_corpus]
        yield "both-idf", "both", idf
        yield "random-idf", "random", idf
        for source in ("inkling", "qwen4", "both"):
            yield f"{source}-whiten-idf", source, ["--whiten", *idf]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eos", required=True, type=Path)
    p.add_argument("--cache-dir", required=True, type=Path)
    p.add_argument("--download", action="store_true")
    p.add_argument("--teacher-cache", required=True, type=Path)
    p.add_argument("--idf-corpus", type=Path, help="Optional training JSONL for the IDF controls")
    p.add_argument("--baseline", type=Path, help="Published static .mll for comparison")
    p.add_argument("--eval-dir", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    here = Path(__file__).resolve().parent
    eos = args.eos.resolve(strict=True)
    if len({d.name for d in args.eval_dir}) != len(args.eval_dir):
        p.error("evaluation directories need distinct names")
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error("use a new trial directory")
    teacher_files = sorted(args.teacher_cache.glob("teacher_cache_shard_*.parquet"))
    if not teacher_files:
        teacher_files = sorted(args.teacher_cache.glob("teacher_cache_shard_*.jsonl"))
    if not teacher_files:
        p.error("teacher cache has no shards")
    metrics = args.out / "metrics"
    metrics.mkdir()
    training = [
        "--batch-size",
        "16",
        "--max-length",
        "96",
        "--epochs",
        "2",
        "--lr",
        "0.001",
        "--seed",
        "42",
    ]
    config = {
        "eos_sha256": sha256_file(eos),
        "training": training,
        "teacher_shards": {f.name: sha256_file(f) for f in teacher_files},
    }
    (metrics / "inputs.json").write_text(json.dumps(config, indent=2) + "\n")

    def evaluate(label, model):
        scores = {}
        for dataset in args.eval_dir:
            report = json.loads(
                subprocess.check_output(
                    [
                        eos,
                        "eval-retrieval-static",
                        "--top-k",
                        "100",
                        "--json",
                        model,
                        dataset,
                    ]
                )
            )
            if report["output_dim"] != 256 or report["weight_dtype"] != "q8" or not report["queries"]:
                raise ValueError(f"incompatible result for {label} on {dataset}")
            scores[dataset.name] = report["dense"]["ndcg_at_10"]
            (metrics / f"{label}__{dataset.name}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(label, model.stat().st_size, scores, flush=True)

    if args.baseline:
        evaluate("baseline", args.baseline)
    for label, source, extra in trial_settings(args.idf_corpus):
        print(f"Starting {label}", flush=True)
        work = args.out / label
        seed = work / "seed"
        subprocess.run(
            [
                sys.executable,
                here / "build_omni_seed.py",
                "--cache-dir",
                args.cache_dir,
                "--source",
                source,
                "--output-dir",
                seed,
                *extra,
                *(["--download"] if args.download else []),
            ],
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                here / "distill_eos_embed_v2.py",
                "--mode",
                "static",
                "--static-init",
                seed / "static_export",
                "--teacher-cache",
                args.teacher_cache,
                "--output-dir",
                work,
                *training,
            ],
            check=True,
        )
        model = args.out / f"{label}-q8.mll"
        report = subprocess.check_output(
            [
                eos,
                "import-static-embedder",
                "--source",
                work / "static_export",
                "--weight-dtype",
                "q8",
                "--model-name",
                f"eos-omni-trial-{label}",
                "--out",
                model,
                "--json",
            ]
        )
        if json.loads(report)["package_sha256"] != sha256_file(model):
            raise ValueError(f"bad package hash for {label}")
        (metrics / f"{label}-import.json").write_bytes(report)
        (metrics / f"{label}-seed.json").write_bytes((seed / "seed.json").read_bytes())
        evaluate(label, model)


if __name__ == "__main__":
    main()
