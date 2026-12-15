"""Constrain automatic record lookup to passages with parallel sentences."""

import re
import json
from pathlib import Path
import shutil

_SPLIT = re.compile(r"[.?!;\r\n]+")
_WORD = re.compile(r"[A-Za-z0-9]+")


def structured(text: str) -> bool:
    """Look for rows with repeated phrasing. No task names or answers are consulted."""
    rows = []
    for part in _SPLIT.split(text):
        words = frozenset(w.lower() for w in _WORD.findall(part))
        if len(words) >= 3:
            rows.append(words)

    if not 2 <= len(rows) <= 64:
        return False

    matched = 0
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            if i == j:
                continue
            shared = len(a & b)
            if shared >= 3 and 4 * shared >= len(a) + len(b):  # Dice >= 1/2
                matched += 1
                break

    return matched >= 2 and matched * 3 >= len(rows) * 2  # >= 2/3 of rows


def constrain(source: Path, out: Path):
    spec = json.loads((source / "needle_spec.json").read_text())
    gate = spec["token_gate"]
    if spec["id"] != "reader" or gate["version"] != 1 or not gate["requires_context"]:
        raise ValueError("expected the context-specific reading adapter")
    gate.update(version=2, requires_records=True)
    out.mkdir(parents=True)
    for key in ("adapter_model.safetensors", "adapter_config.json"):
        shutil.copyfile(source / key, out / key)
        if (source / key).read_bytes() != (out / key).read_bytes():
            raise ValueError(f"unexpected change in {key}")
    (out / "needle_spec.json").write_text(json.dumps(spec, allow_nan=False) + "\n")


if __name__ == "__main__":
    constrain(Path("recall_adapter/adapters/reader"), Path("records/adapters/reader"))
