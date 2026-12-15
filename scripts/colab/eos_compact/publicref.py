"""Download public reference snapshots by revision and verify blob identities."""

from pathlib import Path
import hashlib
import json

import requests


def refs():
    return json.loads(Path("references.json").read_text())


def snapshot(key):
    spec = refs()[key]
    folder = Path("public") / key
    folder.mkdir(exist_ok=True, parents=True)
    for name, expected in spec["files"].items():
        path = folder / name
        path.parent.mkdir(exist_ok=True, parents=True)
        if not path.exists():
            url = "https://huggingface.co/{repo}/resolve/{revision}/".format(**spec) + name
            tmp = path.with_suffix(".part")
            with requests.get(url, timeout=240, stream=True) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as f:
                    for block in resp.iter_content(4 << 20):
                        f.write(block)
            candidate = tmp
        else:
            candidate = path
        if len(expected) == 40:
            data = candidate.read_bytes()
            digest = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        else:
            with candidate.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected blob for {key}/{name}")
        if candidate != path:
            candidate.replace(path)
    return folder
