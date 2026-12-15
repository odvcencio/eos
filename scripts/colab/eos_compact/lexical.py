"""An optional spelling-level transfer trial for the independent static model."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import struct
import time

import requests
from safetensors.torch import save_file
from tokenizers import Tokenizer
import torch
import torch.nn.functional as F

from prepare_retrieval import OUT

PUBLIC = Path("public/lexical")
SOURCES = json.loads(Path("lexical.json").read_text())


def fetch_slice(url, start, end, dst):
    if not 0 <= start < end:
        raise ValueError("invalid interval")
    headers = {"Range": f"bytes={start}-{end - 1}", "Accept-Encoding": "identity"}
    with requests.get(url, headers=headers, timeout=(20, 180), stream=True) as r:
        if r.status_code != 206 or not r.headers.get("Content-Range", "").startswith(
            f"bytes {start}-{end - 1}/"
        ):
            raise ValueError(f"invalid range response {r.status_code}")
        received = 0
        for buf in r.iter_content(4 << 20):
            received += len(buf)
            if received > end - start:
                raise ValueError("oversized response")
            dst.write(buf)
        if received != end - start:
            raise ValueError("short response")


def small(url, start, end):
    if end - start > 64 << 20:
        raise ValueError("oversized header")
    out = io.BytesIO()
    fetch_slice(url, start, end, out)
    return out.getvalue()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(name):
    PUBLIC.mkdir(exist_ok=True, parents=True)
    src = SOURCES[name]
    base = "https://huggingface.co/{repo}/resolve/{revision}/".format(**src)
    tok = PUBLIC / (name + ".json")
    if not tok.is_file() or digest(tok) != src["tokenizer_sha256"]:
        r = requests.get(base + src["tokenizer"], timeout=90)
        if r.status_code != 200 or hashlib.sha256(r.content).hexdigest() != src["tokenizer_sha256"]:
            raise ValueError("tokenizer hash mismatch")
        tok.write_bytes(r.content)
    matrix = PUBLIC / (name + ".bf16")
    if matrix.exists() and digest(matrix) == src["sha256"]:
        return matrix, tok
    url = base + src["file"]
    (n,) = struct.unpack("<Q", small(url, 0, 8))
    header = json.loads(small(url, 8, n + 8))
    info = header[src["tensor"]]
    if info["dtype"] != "BF16" or info["shape"] != src["shape"]:
        raise ValueError("unexpected embedding tensor")
    a, b = info["data_offsets"]
    if b - a != 2 * src["shape"][0] * src["shape"][1]:
        raise ValueError("wrong tensor size")
    print(name, src["tensor"], src["shape"], a, b)
    temp = matrix.with_suffix(".part")
    with temp.open("wb") as dst:
        for pos in range(a, b, 128 << 20):
            for trial in range(4):
                try:
                    dst.seek(pos - a)
                    fetch_slice(url, 8 + n + pos, 8 + n + min(b, pos + (128 << 20)), dst)
                    break
                except (requests.RequestException, ValueError) as exc:
                    print(name, "retry", pos, trial, type(exc).__name__)
                    if trial == 3:
                        raise RuntimeError("could not fetch public table") from None
                    time.sleep(2**trial)
    if digest(temp) != src["sha256"]:
        raise ValueError("wrong table checksum")
    temp.replace(matrix)
    return matrix, tok


def table(name, vocab):
    matrix, tokenizer = fetch(name)
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_padding()
    tok.no_truncation()
    rows, dim = SOURCES[name]["shape"]
    w = torch.from_file(str(matrix), size=rows * dim, dtype=torch.bfloat16).view(rows, dim).cuda()
    words = [v[2:] if v.startswith("##") else v for v in vocab]
    variants = []
    for prefix in ("", " "):
        items = tok.encode_batch_fast([prefix + x for x in words], add_special_tokens=False)
        ids = [token for entry in items for token in entry.ids]
        if not ids or min(ids) < 0 or max(ids) >= rows:
            raise ValueError("unexpected base vocabulary")
        indices = torch.tensor(ids, device=w.device)
        lengths = torch.tensor([len(x.ids) for x in items], device=w.device)
        offsets = lengths.cumsum(0) - lengths
        means = F.embedding_bag(indices, w.float(), offsets, mode="mean")
        variants.append(F.normalize(means))
    continuation = torch.tensor([v.startswith("##") for v in vocab], device=w.device)
    spaced = torch.where(continuation, 0.0, 0.5)[:, None]
    x = (1 - spaced) * variants[0] + spaced * variants[1]
    x[:5] = 0.0
    if not torch.isfinite(x).all() or (x[5:].norm(dim=1) < 1.0e-7).any():
        raise ValueError("unmapped student spelling")
    return F.normalize(x)


def project(x, width, remove=2):
    # Remove common directions, then reduce and partially whiten. Each
    # resulting row has the same norm as the random initialization.
    x = x[5:].float()
    x = x - x.mean(0)
    eigen, basis = torch.linalg.eigh(x.T @ x / len(x))
    span = slice(remove, remove + width)
    basis = basis.flip(1)[:, span]
    eigen = eigen.flip(0)[span].clamp_min(1e-8)
    z = (x @ basis) * eigen.pow(-0.25)
    return F.pad(F.normalize(z), (0, 0, 5, 0))


def run(args):
    if args.download_only:
        for name in SOURCES:
            print("verified", fetch(name))
        return
    folder = OUT / str(args.vocab)
    path = folder / "vocab.txt"
    vocab = path.read_text().splitlines()
    signature = digest(path)
    matrices = {name: table(name, vocab) for name in SOURCES}
    # Fuse aligned row geometry. No cross-model tensor addition or LM transplant.
    matrices["both"] = torch.cat([F.normalize(x) for x in matrices.values()], dim=1)
    for name, x in matrices.items():
        seed = project(x, 512)
        assert seed.shape == (args.vocab, 512) and torch.isfinite(seed).all()
        target = folder / (name + "-init.safetensors")
        save_file({"w": seed.cpu()}, target, metadata={"vocab_sha256": signature, "name": name})
        print(name, signature, digest(target))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-only", action="store_true")
    ap.add_argument("--vocab", type=int, default=32768)
    run(ap.parse_args())
