"""Paired CPU measurements with the same tokenizer, weights, corpus and queries."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from time_omni import measure
from verify_omni_index import timed


def compare(before, after, model):
    os.environ.update(
        GOMAXPROCS="1",
        CUDA_VISIBLE_DEVICES="",
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
    )
    observations = []
    with tempfile.TemporaryDirectory() as tmp:
        runners = (("baseline", before), ("packed", after))
        for repeat in range(4):
            for name, cli in runners[:: (-1) ** repeat]:
                metrics = measure(cli, model, 1100, 512)
                dest = Path(tmp) / f"{repeat}-{name}.q4"
                stats = timed(cli.resolve(), model, dest, 10000, 256)
                if (
                    observations
                    and observations[0]["index"]["index_sha256"]
                    != stats["index_sha256"]
                ):
                    raise ValueError("different indexes")
                observations.append(dict(name=name, embedding=metrics, index=stats))
                print(
                    repeat,
                    name,
                    metrics["128_words"]["p50_ms"],
                    stats["median_ms"],
                    flush=True,
                )
    return observations


def check_exact(before, after, models, lines):
    import subprocess

    records = {}
    for model in models:

        def output(binary):
            return subprocess.check_output(
                [binary.resolve(), "--model", model], input=lines
            )

        old = output(before)
        new = output(after)
        if old != new or len(old.splitlines()) != len(lines.splitlines()):
            raise ValueError(f"vector output changed for {model}")
        records[model.name] = dict(
            cases=len(old.splitlines()), sha256=hashlib.sha256(old).hexdigest()
        )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--before", type=Path, required=True)
    p.add_argument("--after", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--lines", type=Path)
    opts = p.parse_args()
    models = sorted(opts.models.glob("omni-563k-*.omni"))
    raw = opts.lines.read_bytes() if opts.lines else b""
    if raw and not raw.endswith(b"\n"):
        raw += b"\n"
    raw += b"\nfoo\na b a\n" + b"the " + b"same text " * 2048 + b"\n"
    for n in (2, 8, 32, 64, 127, 128, 129, 240, 4096):
        raw += (" ".join("v" + str(i) for i in range(n)) + "\n").encode()
    os.environ["GOMAXPROCS"] = "1"
    results = check_exact(opts.before, opts.after, models, raw)
    print("identical vector output", len(models), len(raw.splitlines()), flush=True)
    timings = compare(opts.before, opts.after, opts.models / "omni-563k-focus.omni")
    opts.out.write_text(
        json.dumps(dict(parity=results, timings=timings), indent=2) + "\n"
    )
