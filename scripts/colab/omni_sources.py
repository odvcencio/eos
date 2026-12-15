"""Pinned input tables for the Omni seed experiment. No model code or expert weights."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    shard: str
    tensor: str
    shape: tuple[int, int]
    tensor_sha256: str
    tokenizer_sha256: str
    tokenizer: str = "tokenizer.json"


SOURCES = {
    "inkling": Source(
        "thinkingmachines/Inkling-2-Mini-Base",
        "b733a3f3232b24bf3f8015d80ca16705d972d40a",
        "model-00001-of-00001.safetensors",
        "model.llm.embed.weight",
        (201024, 2304),
        "181ae48318b7bbbd33dd291979a63fb9af3ad185152b4834ad04e7c5e820ecbb",
        "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
    ),
    "qwen4": Source(
        "Qwen/Qwen4-35B-A3B",
        "c06f0c19d9411aba77f8d5948f69ae825c7161cb",
        "model-00032-of-00033.safetensors",
        "model.language_model.embed_tokens.weight",
        (248320, 2048),
        "41b6777e2a8fa54ce5ba8b9884b61841a76184cc5d9e5c68cbc62f4036f53bb2",
        "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
        "tokenizer-compat/tokenizer.json",
    ),
}
VOCAB_URL = "https://huggingface.co/google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/vocab.txt"
VOCAB_SHA256 = "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_table(url: str, name: str, shape: tuple[int, int], dest: Path) -> None:
    """Read the safetensors index and stream just one BF16 tensor into a scratch file."""
    total = None

    def read_range(start: int, size: int, output=None) -> bytes:
        nonlocal total
        end = start + size - 1
        req = urllib.request.Request(
            url,
            headers={
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
            },
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            match = re.fullmatch(rf"bytes {start}-{end}/([0-9]+)", resp.headers.get("Content-Range", ""))
            if resp.status != 206 or not match:
                raise ValueError("missing or mismatched HTTP byte range")
            length = int(match[1])
            if end >= length or (total is not None and total != length):
                raise ValueError("inconsistent shard size")
            total = length
            if output is None:
                data = resp.read(size + 1)
                if len(data) != size:
                    raise ValueError("incorrect safetensors header length")
                return data
            remaining = size
            while remaining:
                block = resp.read(min(1 << 20, remaining))
                if not block:
                    raise ValueError("truncated tensor")
                output.write(block)
                remaining -= len(block)
            if resp.read(1):
                raise ValueError("oversized tensor")
            return b""

    n = int.from_bytes(read_range(0, 8), "little")
    if not 0 < n <= 8 << 20 or n + 8 > total:
        raise ValueError("invalid safetensors header size")
    info = json.loads(read_range(8, n)).get(name, {})
    if info.get("dtype") != "BF16" or info.get("shape") != list(shape):
        raise ValueError(f"missing or incompatible BF16 tensor {name}")
    start, end = info["data_offsets"]
    if (
        type(start) is not int
        or type(end) is not int
        or start < 0
        or end - start != math.prod(shape) * 2
        or end + 8 + n > total
    ):
        raise ValueError("invalid tensor offsets")
    with dest.open("wb") as out:
        read_range(8 + n + start, end - start, out)


def cached(path: Path, digest: str, download: bool, url: str, table: Source | None = None) -> Path:
    """Only publish complete, verified files. Never repair an existing cache in place."""
    if path.exists():
        if sha256_file(path) != digest:
            raise ValueError(f"SHA-256 mismatch for {path}")
        return path
    if not download:
        raise FileNotFoundError(f"missing {path}, use --download to populate the cache")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        if table:
            fetch_table(url, table.tensor, table.shape, tmp)
        else:
            with urllib.request.urlopen(url, timeout=60) as resp:
                tmp.write_bytes(resp.read(32 << 20))
        if sha256_file(tmp) != digest:
            raise ValueError(f"SHA-256 mismatch for download of {path.name}")
        os.link(tmp, path)
    return path


def materialize(source: Source, cache_dir: Path, download: bool) -> tuple[Path, Path]:
    # Match the native EOS Qwen4 cache layout so an existing table can be reused.
    root = cache_dir / source.revision
    url = f"https://huggingface.co/{source.repo}/resolve/{source.revision}/"
    key = hashlib.sha256(source.tensor.encode()).hexdigest()
    tok = cached(root / "tokenizer.json", source.tokenizer_sha256, download, url + source.tokenizer)
    table = cached(root / f"tensor-{key}.bin", source.tensor_sha256, download, url + source.shard, source)
    return tok, table
