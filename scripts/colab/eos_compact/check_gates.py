"""CPU integration check: compare the fitted probes on a packed bundle against Python."""

import json
from pathlib import Path
import subprocess


def rows(path):
    # JSON strings can contain literal Unicode line separators. Only LF
    # terminates a record. The JSON parser handles CR in CRLF itself.
    with path.open(encoding="utf-8", newline="\n") as f:
        return [json.loads(line) for line in f]


def query(cli, bundle, requests):
    data = "".join(json.dumps(r) + "\n" for r in requests)
    raw = subprocess.check_output([cli, "ask", "--bundle", bundle, "--jsonl"], input=data, text=True)
    outputs = [json.loads(line) for line in raw.removesuffix("\n").split("\n") if line]
    if len(outputs) != len(requests):
        raise RuntimeError("incomplete native reply")
    return outputs


def check(cli, bundle, probes):
    expected = rows(probes)
    actual = query(
        cli,
        bundle,
        [
            {
                "question": x["question"],
                "context": "present" if x.get("has_context") else "",
                "route_only": True,
            }
            for x in expected
        ],
    )
    biggest = 0.0
    for want, got in zip(expected, actual):
        weights = {r["id"]: r["weight"] for r in got["active"]}
        for name, data in [("scores", got["scores"]), ("active", weights)]:
            if set(want[name]) != set(data):
                raise ValueError(f"route mismatch for {want['question']!r}")
            for key in data:
                biggest = max(biggest, abs(want[name][key] - data[key]))
        if got["generated_tokens"] != 0:
            raise ValueError("route-only request generated tokens")
    if biggest > 1.0e-6:
        raise ValueError(f"score discrepancy {biggest}")
    print("matched", len(actual), "max disparity", biggest)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--probes", required=True, type=Path)
    args = ap.parse_args()
    check(args.cli, args.bundle, args.probes)
