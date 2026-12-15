"""Package or run a static EOS text encoder with NumPy and tokenizers, without PyTorch."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import zipfile

import numpy as np

VERSION = "eos.compact.wordpiece.q4.v1"
PARTS = ("tokenizer.json", "codes.bin", "weights.f32")


def quantize(rows, weights):
    rows = np.asarray(rows, dtype=np.float32)
    weights = np.asarray(weights, dtype="<f4")
    if rows.ndim != 2 or rows.shape[1] % 2 or min(rows.shape) < 1 or weights.shape != (len(rows),):
        raise ValueError("expected even width and one scalar per token")
    if not (np.isfinite(rows).all() and np.isfinite(weights).all() and (weights >= 0.0).all()):
        raise ValueError("nonfinite or negative scale")
    if np.abs(rows).max() > 1.000001:
        raise ValueError("expected row-normalized weights")
    # Magnitude was already factored into the independent token weights at export.
    codes = (np.rint(rows * 7) + 7).astype(np.uint8)
    return (codes[:, ::2] | (codes[:, 1::2] << 4)).tobytes(), weights.tobytes()


def table(packed, scales, vocab, width):
    if type(width) is not int or type(vocab) is not int or width < 2 or width % 2 or vocab < 1:
        raise ValueError("invalid dimensions")
    if len(packed) != vocab * (width // 2) or len(scales) != vocab * 4:
        raise ValueError("invalid table size")
    codes = np.frombuffer(packed, dtype=np.uint8).reshape(vocab, -1)
    weights = np.frombuffer(scales, dtype="<f4")
    if (codes >= 240).any() or ((codes & 15) == 15).any():
        raise ValueError("invalid Q4 code")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("invalid weights")
    return codes, weights


LOW_VERSION = "eos.compact.wordpiece.odd.v1"
LOW_PARTS = ("tokens.json", "codes.bin", "scales.f16")


def encode_planes(codes, bits):
    """Bit planes, least significant plane first, first column in bit 0."""
    codes = np.asarray(codes)
    if (
        type(bits) is not int
        or not 1 <= bits <= 3
        or codes.dtype != np.uint8
        or codes.ndim != 2
        or min(codes.shape) < 1
        or codes.shape[1] % 8
        or codes.max() >= (1 << bits)
    ):
        raise ValueError("expected uint8 token codes and whole eight-column blocks")
    return np.stack(
        [np.packbits((codes >> k) & 1, axis=1, bitorder="little") for k in range(bits)], 1
    ).tobytes()


def plane_table(packed, scales, vocab, width, bits):
    if (
        any(type(x) is not int for x in (vocab, width, bits))
        or not 1 <= bits <= 3
        or vocab < 1
        or width < 8
        or width % 8
        or len(packed) != vocab * bits * (width // 8)
        or len(scales) != vocab * 2
    ):
        raise ValueError("invalid bit-packed table size or shape")
    weights = np.frombuffer(scales, dtype="<f2").astype(np.float32)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("invalid low-bit scales")
    return np.frombuffer(packed, dtype=np.uint8).reshape(vocab, bits, width // 8), weights


def decode_planes(planes):
    """Expand requested rows only, mapping ordered indices to odd signed levels."""
    bits = planes.shape[1]
    values = np.unpackbits(planes, axis=2, bitorder="little")
    indices = values[:, 0].copy()
    for k in range(1, bits):
        indices |= values[:, k] << k
    return 2.0 * indices.astype(np.float32) - ((1 << bits) - 1)


def compact_tokenizer(raw):
    # Token IDs are consecutive and implicit in list order.
    spec = json.loads(raw)
    vocab = spec["model"]["vocab"]
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("non-contiguous token IDs")
    spec["model"]["vocab"] = sorted(vocab, key=vocab.get)
    return json.dumps(spec, separators=(",", ":"), ensure_ascii=False).encode()


def restore_tokenizer(raw):
    spec = json.loads(raw)
    tokens = spec["model"]["vocab"]
    if not isinstance(tokens, list) or len(tokens) != len(set(tokens)):
        raise ValueError("invalid token list")
    spec["model"]["vocab"] = {t: i for i, t in enumerate(tokens)}
    return json.dumps(spec, ensure_ascii=False)


def pool(codes, weights, ids):
    width = codes.shape[1] * 2 if codes.ndim == 2 else codes.shape[2] * 8
    total = np.zeros(width, dtype=np.float32)
    # Only expand the rows needed by this request.
    for start in range(0, len(ids), 512):
        idx = np.asarray(ids[start : start + 512], dtype=np.int64)
        if idx.min() < 0 or idx.max() >= len(codes):
            raise ValueError("token id out of range")
        block = codes[idx]
        if codes.ndim == 2:
            rows = np.empty((len(idx), width), dtype=np.float32)
            rows[:, 0::2] = block & 15
            rows[:, 1::2] = block >> 4
            rows = (rows - 7.0) / 7.0
        else:
            rows = decode_planes(block)
        total += (rows * weights[idx, None]).sum(axis=0)
    norm = np.linalg.norm(total)
    if not np.isfinite(norm):
        raise ValueError("invalid norm")
    return total / norm if norm else total


class Encoder:
    def __init__(self, path):
        from tokenizers import Tokenizer

        with zipfile.ZipFile(path) as z:
            if sum(p.file_size for p in z.infolist()) > 64 << 20:
                raise ValueError("too large for a compact model")
            meta = json.loads(z.read("meta.json"))
            low = meta["schema"] == LOW_VERSION
            members = LOW_PARTS if low else PARTS
            if sorted(z.namelist()) != sorted(["__main__.py", "meta.json", *members]):
                raise ValueError("unexpected archive members")
            data = {k: z.read(k) for k in members}
        if meta["schema"] not in (VERSION, LOW_VERSION) or meta["sha256"] != hashes(data):
            raise ValueError("invalid data or schema")
        source = restore_tokenizer(data["tokens.json"]) if low else data["tokenizer.json"].decode()
        self.tok = Tokenizer.from_str(source)
        self.tok.no_truncation()
        self.tok.no_padding()
        if self.tok.get_vocab_size() != meta["vocab"]:
            raise ValueError("unexpected tokenizer vocabulary")
        if low:
            self.codes, self.weights = plane_table(
                data["codes.bin"], data["scales.f16"], meta["vocab"], meta["width"], meta["bits"]
            )
        else:
            self.codes, self.weights = table(
                data["codes.bin"], data["weights.f32"], meta["vocab"], meta["width"]
            )

    def embed(self, text):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        return pool(self.codes, self.weights, ids)


def hashes(parts):
    return {name: hashlib.sha256(buf).hexdigest() for name, buf in parts.items()}


def pack(folder, out):
    from safetensors.numpy import load_file

    tensors = load_file(folder / "eos_static_embedder.safetensors")
    rows = tensors["token_embeddings.weight"]
    packed, weights = quantize(rows, tensors["token_weights"])
    parts = {
        "tokenizer.json": (folder / "tokenizer.json").read_bytes(),
        "codes.bin": packed,
        "weights.f32": weights,
    }
    vocab, width = rows.shape
    write(parts, {"schema": VERSION, "vocab": vocab, "width": width}, out)


def write_planes(tokenizer, codes, scales, bits, out):
    vocab, width = codes.shape
    if np.asarray(scales).shape != (vocab,):
        raise ValueError("one scale per row required")
    packed = encode_planes(codes, bits)
    raw = np.asarray(scales, dtype="<f2").tobytes()
    plane_table(packed, raw, vocab, width, bits)
    parts = {"tokens.json": compact_tokenizer(tokenizer), "codes.bin": packed, "scales.f16": raw}
    write(parts, {"schema": LOW_VERSION, "bits": bits, "vocab": vocab, "width": width}, out)


def write(parts, meta, out):
    parts = dict(parts)
    meta = {**meta, "sha256": hashes(parts)}
    parts["meta.json"] = json.dumps(meta, sort_keys=True).encode()
    parts["__main__.py"] = Path(__file__).read_bytes()
    with zipfile.ZipFile(out, "x") as z:
        for name, buf in parts.items():
            info = zipfile.ZipInfo(name)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o644 << 16
            z.writestr(info, buf)
    Encoder(out)
    print(out, out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest())


def main():
    ap = argparse.ArgumentParser()
    if not getattr(sys.modules[__name__].__loader__, "archive", None):
        ap.add_argument("source", type=Path)
        ap.add_argument("out", type=Path)
        args = ap.parse_args()
        pack(args.source, args.out)
        return
    ap.add_argument("text", nargs="*", help="omit to read one text per line from stdin")
    args = ap.parse_args()
    model = Encoder(sys.argv[0])
    for text in args.text or (line.rstrip("\r\n") for line in sys.stdin):
        print(json.dumps(model.embed(text).tolist(), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
