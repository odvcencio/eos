"""Use exactly the same training recipe for each optional initialization."""

import argparse
import subprocess
import sys


def run(script, *args):
    subprocess.run([sys.executable, "-u", script, *args], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--init", nargs="+", default=["both", "inkling", "qwen4"], choices=["both", "inkling", "qwen4"]
    )
    ap.add_argument("--reuse-seeds", action="store_true")
    ap.add_argument("--reuse-margins", action="store_true")
    args = ap.parse_args()
    if not args.reuse_seeds:
        run("lexical.py")
    for name in args.init:
        if not args.reuse_margins:
            run("train_retrieval.py", "--init", name)
        run("distill_vectors.py", "--init", name)
        run(
            "bench_static.py",
            *[f"{name}-{stage}-{d}" for stage in ("margins", "vectors") for d in [128, 256, 512]],
        )
