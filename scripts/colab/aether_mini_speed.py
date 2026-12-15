"""Measure warm Mini decode speed with exact greedy parity on two code prompts."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

import aether_mini_posttrain as mini


def _nonnegative_int(value: object) -> bool:
    return type(value) is int and value >= 0


def _is_finite_positive(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return value > 0


def _validate_report(report: dict, adapter: str) -> dict:
    if not isinstance(report, dict):
        raise ValueError("report must be a dict")

    required = {
        "backend": "cuda",
        "expert_format": "tq3",
        "dense_format": "q4",
        "kv_format": "q4",
        "speculative": "off",
        "needle": adapter,
    }
    for key, expected in required.items():
        if report.get(key) != expected:
            raise ValueError(f"invalid {key}")

    model = report.get("model")
    revision = report.get("revision")
    if not isinstance(model, str) or not model:
        raise ValueError("invalid model")
    if not isinstance(revision, str) or not revision:
        raise ValueError("invalid revision")

    prompt_token_ids = report.get("prompt_token_ids")
    if (
        not isinstance(prompt_token_ids, list)
        or not prompt_token_ids
        or not all(_nonnegative_int(token) for token in prompt_token_ids)
    ):
        raise ValueError("invalid prompt_token_ids")

    vram_stats = report.get("vram_stats")
    if not isinstance(vram_stats, dict):
        raise ValueError("invalid vram_stats")
    device_name = vram_stats.get("device_name")
    if not isinstance(device_name, str) or not device_name:
        raise ValueError("invalid device_name")

    per_run = report.get("per_run")
    if not isinstance(per_run, list) or len(per_run) != 3:
        raise ValueError("invalid per_run")

    for index, run in enumerate(per_run):
        if not isinstance(run, dict):
            raise ValueError("invalid per_run entry")
        if run.get("cold") is not (index == 0):
            raise ValueError("invalid cold pattern")
        generated = run.get("generated_token_ids")
        if (
            not isinstance(generated, list)
            or len(generated) < 2
            or not all(_nonnegative_int(token) for token in generated)
        ):
            raise ValueError("invalid generated_token_ids")
        for field in ("decode_tok_s", "prefill_tok_s"):
            if not _is_finite_positive(run.get(field)):
                raise ValueError(f"invalid {field}")

    size = vram_stats.get("total_device_buffer_bytes")
    if type(size) is not int or size <= 0:
        raise ValueError("invalid device buffer size")
    return report


def summarize(name: str, report: dict, reference: dict, adapter: str) -> dict:
    if not isinstance(name, str) or not name:
        raise ValueError("invalid name")
    if not isinstance(adapter, str) or not adapter:
        raise ValueError("invalid adapter")

    current = _validate_report(report, adapter)
    ref = _validate_report(reference, adapter)

    if (
        current["model"] != ref["model"]
        or current["revision"] != ref["revision"]
        or current["prompt_token_ids"] != ref["prompt_token_ids"]
        or current["vram_stats"]["device_name"] != ref["vram_stats"]["device_name"]
    ):
        raise ValueError("reports do not match")

    expected_generated = ref["per_run"][0]["generated_token_ids"]
    for parsed in (current, ref):
        for run in parsed["per_run"]:
            if run["generated_token_ids"] != expected_generated:
                raise ValueError("generated_token_ids differ")

    buffer_bytes = current["vram_stats"].get("total_device_buffer_bytes")

    warm_runs = current["per_run"][1:]
    return {
        "name": name,
        "tok_s": median(run["decode_tok_s"] for run in warm_runs),
        "prefill_tps": median(run["prefill_tok_s"] for run in warm_runs),
        "generated": len(expected_generated),
        "prompt_tokens": len(current["prompt_token_ids"]),
        "equal": True,
        "buffer_mib": buffer_bytes / 2**20,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eos", "baseline", "root", "adapter", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    root, adapter = args.root.resolve(), args.adapter.resolve(strict=True)
    mini.check_base(root)
    args.out.mkdir(parents=True, exist_ok=False)
    short = 'Write a detailed implementation.\n\nfrom collections import deque\n\ndef shortest_path(graph, source, target):\n    """Return a shortest path as a list of nodes, or an empty list when unreachable."""\n    frontier = deque([(source, [source])])\n'
    context = (
        "Write the graph function using these example directed edges. The example IDs are arbitrary.\n"
        + "".join(f"edge({i}, {i * 3 + 4})\n" for i in range(77))
        + "\n"
    )
    rows = []
    for size, prompt in (("short", short), ("long", context + short)):
        (args.out / f"{size}-prompt.txt").write_text(prompt)
        reference = None
        for label, binary, parallel in (
            ("main", args.baseline, "0"),
            ("new", args.eos, "1"),
        ):
            name = f"{size}-{label}"
            command = [
                str(binary.resolve(strict=True)),
                "moe",
                "bench",
                "--local",
                "--dir",
                str(root / "base"),
                "--backend",
                "cuda",
                "--expert-format",
                "tq3",
                "--dense-format",
                "q4",
                "--kv-format",
                "q4",
                "--speculative",
                "off",
                "--prompt",
                prompt,
                "--max-tokens",
                "128",
                "--runs",
                "3",
                "--json",
                "--needle",
                str(adapter),
            ]
            with (args.out / f"{name}.log").open("x") as log:
                result = subprocess.run(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=log,
                    check=True,
                    timeout=900,
                    env={
                        **os.environ,
                        "EOS_LOOPED_PARALLEL_ATTN": parallel,
                        "EOS_LOOPED_GRAPH_DEBUG": "1",
                    },
                )
            (args.out / f"{name}.json").write_bytes(result.stdout)
            report = json.loads(result.stdout)
            if report["model"] + "@" + report["revision"] != mini.BASE:
                raise ValueError("unexpected Mini revision")
            if reference is None:
                reference = report
            row = summarize(name, report, reference, str(adapter))
            rows.append(row)
            print(json.dumps(row, allow_nan=False), flush=True)
    (args.out / "summary.json").write_text(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
