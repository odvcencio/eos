"""Repack the verified 563k checkpoint and selected Colab coefficients."""

import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from word_portable import Encoder, TERMS, VERSION, read_cues

BASE_HASH = "79807000ab6b45e373770f3ce5ad80c5c3693e9cab87cbb611eed8964b8a6114"
BUDGET = 563301


def prefix_code(data):
    obj = json.loads(data)
    model = obj["model"]
    prefixes, suffixes = [], []
    prev = ""
    for word in model["vocab"]:
        n = 0
        while n < min(len(word), len(prev), 25) and prev[n] == word[n]:
            n += 1
        prefixes.append(chr(65 + n))
        suffixes.append(word[n:])
        prev = word
    model.update(vocab=suffixes, prefixes="".join(prefixes))
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode()


def pack(source, params, out, gate=None, mix=0.0, rows=None, rotation=None):
    if hashlib.sha256(source.read_bytes()).hexdigest() != BASE_HASH:
        raise ValueError("the baseline checkpoint has changed")
    if out.suffix not in (".omni", ".pyz"):
        raise ValueError("use .omni for data or .pyz for the Python zip application")
    with zipfile.ZipFile(source) as z:
        blobs = {k: z.read(k) for k in ("tokens.json", "codes.bin", "scales.f16")}
    blobs["tokens.json"] = prefix_code(blobs["tokens.json"])
    if rows is not None:
        if rows.dtype != np.dtype("<u2") or rows.shape != (8192,) or gate is None:
            raise ValueError("expected packed frequency rows and a neural network")
        del blobs["scales.f16"]
        blobs["rows.u16"] = rows.tobytes()
    if set(params) != set(TERMS) or (gate is None) != (mix == 0.0):
        raise ValueError("unexpected pooling recipe")
    pool = np.array([*(params[k] for k in TERMS), mix], dtype="<f4").tobytes()
    if gate is not None:
        pool += (
            np.asarray(gate, dtype="<f2")
            .reshape(221 if rows is not None else 113)
            .tobytes()
        )
    if rotation is not None:
        if rows is None:
            raise ValueError("rotation needs focus rows")
        data = (
            np.asarray([rotation["angle"]], dtype="<f4").tobytes()
            + np.asarray(rotation["codes"], dtype="<u4").tobytes()
        )
        read_cues(data)
        pool += data
    blobs["pool.bin"] = pool
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()}
    meta = dict(schema=VERSION, width=512, bits=1, vocab=8192, sha256=hashes)
    blobs["meta.json"] = json.dumps(
        meta, separators=(",", ":"), sort_keys=True
    ).encode()
    if out.suffix == ".pyz":
        blobs["__main__.py"] = Path(__file__).with_name("word_portable.py").read_bytes()
    with zipfile.ZipFile(out, "x") as z:
        for k, v in blobs.items():
            entry = zipfile.ZipInfo(k)
            entry.create_system = 3
            entry.external_attr = 0o644 << 16
            z.writestr(entry, v, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    Encoder(out)
    size = out.stat().st_size
    if size > BUDGET:
        raise ValueError(f"budget exceeded by {size - BUDGET} bytes")
    print(out, size, hashlib.sha256(out.read_bytes()).hexdigest(), flush=True)


def export(source, choice, gate, dest, focus=None, calibrated=None):
    report = json.loads(choice.read_text())
    params = report["configs"][report["selected"]]
    dest.mkdir(exist_ok=True)
    trained = np.load(gate)
    variants = [
        ("order", None, 0.0, None),
        ("context", trained, 0.5, None),
        ("full", trained, 1.0, None),
    ]
    rotations = {}
    if calibrated is not None and focus is None:
        raise ValueError("calibration needs a focus checkpoint")
    if focus is not None:
        net = np.load(focus / "focus.npy")
        rows = np.load(focus / "focus-rows.npy")
        variants.extend([("focus", net, 1.0, rows), ("partial", net, 0.5, rows)])
        if calibrated is not None:
            rotations = json.loads((calibrated / "release.json").read_bytes())["models"]
            if {k: v["source"] for k, v in rotations.items()} != {
                "sense": "focus",
                "refined": "tuned",
            }:
                raise ValueError("unexpected calibrated checkpoint")
            tuned = np.load(calibrated / "tuned.npy")
            variants.extend(
                [
                    ("sense", net, 1.0, rows),
                    ("tuned", tuned, 1.0, rows),
                    ("refined", tuned, 1.0, rows),
                ]
            )
    for name, w, mix, bins in variants:
        for ext in ("omni", "pyz"):
            pack(
                source,
                params,
                dest / f"omni-563k-{name}.{ext}",
                w,
                mix,
                bins,
                rotations.get(name),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("omni-563k.pyz"))
    parser.add_argument("--choice", type=Path, default=Path("words/choice.json"))
    parser.add_argument("--gate", type=Path, default=Path("words/gate.npy"))
    parser.add_argument("--dest", type=Path, default=Path("words"))
    parser.add_argument(
        "--focus", type=Path, help="directory with focus.npy and focus-rows.npy"
    )
    parser.add_argument(
        "--calibrated", type=Path, help="directory with release.json and tuned.npy"
    )
    args = parser.parse_args()
    export(args.source, args.choice, args.gate, args.dest, args.focus, args.calibrated)
