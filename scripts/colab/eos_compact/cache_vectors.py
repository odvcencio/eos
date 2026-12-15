"""Collect normalized passage targets. The frozen encoders never ship with the student."""

import argparse
import hashlib
import json
from itertools import islice
import time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from bench_encoders import PREFIX
from prepare_retrieval import OUT, rows
from publicref import snapshot


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_cache(folder, name):
    path = folder / f"{name}.npy"
    meta = json.loads((folder / f"{name}.json").read_text())
    if (
        meta["train_sha256"] != json.loads((OUT / "train.json").read_text())["sha256"]
        or checksum(path) != meta["sha256"]
    ):
        raise ValueError(f"teacher data mismatch for {name}")
    data = np.load(path, mmap_mode="r")
    if data.dtype != np.float16 or data.ndim != 3 or data.shape[:2] != (meta["rows"], 3):
        raise ValueError("teacher cache shape or dtype")
    return data


@torch.inference_mode()
def collect(name, count, extend=False):
    total_rows = json.loads((OUT / "train.json").read_text())["length"]
    if not 0 < count <= total_rows:
        raise ValueError("need enough training examples")
    folder = OUT / "full" if extend else OUT
    folder.mkdir(exist_ok=True)
    path = folder / f"{name}.npy"
    if path.exists():
        if len(read_cache(folder, name)) == count:
            print("verified existing cache", name, count)
            return
        raise FileExistsError(path)
    model_path = snapshot(name)
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False, local_files_only=True)
    enc = (
        AutoModel.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            use_safetensors=True,
            local_files_only=True,
            trust_remote_code=False,
        )
        .cuda()
        .eval()
    )
    start = time.monotonic()
    temp = path.with_suffix(".partial.npy")
    mem = np.lib.format.open_memmap(temp, "w+", np.float16, (count, 3, enc.config.hidden_size))
    iterator = rows("train")
    total = 0
    if extend:
        prefix = read_cache(OUT, name)
        total = len(prefix)
        if total >= count or prefix.shape[2] != mem.shape[2]:
            raise ValueError("incompatible prefix")
        mem[:total] = prefix
        next(islice(iterator, total - 1, total))
        print("copied", name, total)
    for base in range(total, count, 32768):
        window = list(islice(iterator, min(32768, count - base)))
        if len(window) != min(32768, count - base):
            raise ValueError("unexpected end of training data")
        sentences = [
            (i, j, (PREFIX[name] if not j else "") + text)
            for i, row in enumerate(window)
            for j, text in enumerate(row[1:4])
            if text
        ]
        sentences.sort(key=lambda item: len(item[2]))
        output = torch.zeros(len(window), 3, enc.config.hidden_size, device="cuda", dtype=torch.float16)
        for k in range(0, len(sentences), 176):
            ii, jj, texts = zip(*sentences[k : k + 176])
            inputs = tok(
                list(texts),
                max_length=128,
                padding=True,
                truncation=True,
                pad_to_multiple_of=8,
                return_tensors="pt",
            ).to("cuda")
            z = enc(**inputs).last_hidden_state
            if name == "bge":
                v = z[:, 0].float()
            else:
                v = (z.float() * inputs.attention_mask[:, :, None]).sum(1)
            output[list(ii), list(jj)] = F.normalize(v).half()
        if not torch.isfinite(output).all() or (output[:, :2].norm(dim=2) < 0.9).any():
            raise ValueError("invalid teacher vectors")
        mask = torch.tensor([bool(r[3]) for r in window], device="cuda")
        if not torch.equal(mask, output[:, 2].norm(dim=1) > 0.9):
            raise ValueError("invalid negative mask")
        mem[base : base + len(window)] = output.cpu().numpy()
        total += len(window)
        print(name, total, round(time.monotonic() - start, 2))
    assert total == count
    mem.flush()
    del mem
    sums = {
        "train_sha256": json.loads((OUT / "train.json").read_text())["sha256"],
        "sha256": checksum(temp),
        "rows": total,
    }
    meta = path.with_suffix(".json.partial")
    meta.write_text(json.dumps(sums))
    meta.replace(path.with_suffix(".json"))
    temp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=393216)
    parser.add_argument("--extend", action="store_true", help="extend the verified cache to all pairs")
    args = parser.parse_args()
    if args.extend:
        args.count = json.loads((OUT / "train.json").read_text())["length"]
    for teacher in ("minilm", "bge"):
        collect(teacher, args.count, args.extend)
        torch.cuda.empty_cache()
