"""Verify a sealed retrieval package on local CPU fixtures without any GPU calls."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def run(*args):
    return json.loads(subprocess.check_output([str(x) for x in args]))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(args):
    args.out.mkdir(exist_ok=True, parents=True)
    if Path(args.prefix + "student").name != args.prefix + "student":
        raise ValueError("expected a filename prefix")
    dims = {}
    for name in args.students:
        model = args.out / f"{args.prefix}{name}-{args.quant}.mll"
        if model.exists():
            raise FileExistsError(model)
        res = run(
            args.eos,
            "import-static-embedder",
            "--source",
            args.exports / name,
            "--out",
            model,
            "--weight-dtype",
            args.quant,
            "--json",
        )
        save(args.out / f"{model.stem}-import.json", res)
        dims[name] = {"bytes": model.stat().st_size, "sha256": digest(model)}
        print(model.name, dims[name], flush=True)
        for dataset in args.datasets:
            report = run(args.eos, "eval-retrieval-static", "--top-k", "100", "--json", model, dataset)
            assert report["qrels_sha256"] == digest(dataset / "qrels/test.tsv")
            assert report["output_dim"] == int(name.split("-")[-1])
            assert report["weight_dtype"] == args.quant
            save(args.out / f"{model.stem}__{dataset.name}.json", report)
            print(
                name, dataset.name, report["queries"], round(report["dense"]["ndcg_at_10"], 6), flush=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eos", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--exports", required=True, type=Path)
    parser.add_argument("--prefix", default="", help="distinguish sizes trained with a separate vocabulary")
    parser.add_argument("--students", required=True, nargs="+")
    parser.add_argument("--datasets", type=Path, required=True, nargs="+")
    parser.add_argument("--quant", default="q4", choices=["q4", "q8"])
    check(parser.parse_args())
