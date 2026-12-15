"""Fetch the exact public training shards. Refuse truncated or changed downloads."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import time

import requests

DATA = Path("public")
DATA.mkdir(exist_ok=True)


def fetch(item):
    name, spec = item
    url = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}".format(**spec)
    suffix = ".jsonl.gz" if spec["path"].endswith(".jsonl.gz") else Path(spec["path"]).suffix
    if suffix not in (".parquet", ".jsonl.gz", ".jsonl", ".tsv"):
        raise ValueError("unsupported public input format")
    dest = DATA / (name + suffix)
    temp = dest.with_suffix(".part")
    if dest.exists() and dest.stat().st_size == spec["bytes"]:
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == spec["sha256"]:
                return
    for attempt in range(5):
        try:
            digest = hashlib.sha256()
            with requests.get(url, stream=True, timeout=(15, 180)) as req:
                req.raise_for_status()
                with temp.open("wb") as f:
                    for buf in req.iter_content(4 << 20):
                        f.write(buf)
                        digest.update(buf)
            if temp.stat().st_size != spec["bytes"] or digest.hexdigest() != spec["sha256"]:
                raise ValueError("checksum mismatch")
            temp.replace(dest)
            print("verified", name, spec["bytes"], flush=True)
            return
        except (requests.RequestException, ValueError) as exc:
            print(name, type(exc).__name__, "retry", attempt, flush=True)
            time.sleep(2**attempt)
    raise RuntimeError(f"Cannot fetch verified {name}")


if __name__ == "__main__":
    import sys

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, json.loads(Path(sys.argv[1]).read_text()).items()))
