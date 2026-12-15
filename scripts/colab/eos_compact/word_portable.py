"""Reference encoder for ordered Omni archives. No tensor runtime."""

import hashlib
import json
import math
import sys
import zipfile

import numpy as np
from tokenizers import Tokenizer

LEGACY = "eos.compact.wordpiece.order.v1"
VERSION = "eos.compact.wordpiece.order.v2"
TERMS = (
    "front",
    "repeat",
    "tf_length",
    "order_length",
    "position",
    "next",
    "skip",
    "role",
)


def expand_vocabulary(model, version):
    vocab = model["vocab"]
    if len(vocab) != 8192:
        raise ValueError("wrong vocabulary size")
    if version == VERSION:
        prefixes = model.pop("prefixes")
        if not isinstance(prefixes, str) or len(prefixes) != len(vocab):
            raise ValueError("missing prefix lengths")
        prev = ""
        for i, (tag, suffix) in enumerate(zip(prefixes, vocab, strict=True)):
            n = ord(tag) - 65
            if not 0 <= n <= min(25, len(prev)):
                raise ValueError("invalid prefix length")
            prev = prev[:n] + suffix
            if not 1 <= len(prev) <= 100:
                raise ValueError("invalid token length")
            vocab[i] = prev
    if len(set(vocab)) != 8192:
        raise ValueError("duplicate token")
    return vocab


def read_cues(data):
    if not 8 <= len(data) <= 260 or len(data) % 4:
        raise ValueError("invalid cue record length")
    angle = float(np.frombuffer(data[:4], "<f4")[0])
    codes = np.frombuffer(data[4:], "<u4")
    a, b = codes // 8192, codes % 8192
    if (
        not 0 < angle <= 1
        or np.any((a > 0) & (a < 5))
        or np.any(a >= 8192)
        or np.any(b < 5)
        or np.any(codes[:-1] >= codes[1:])
    ):
        raise ValueError("invalid cue table")
    return angle, frozenset(codes.tolist())


class Encoder:
    def __init__(self, path):
        with zipfile.ZipFile(path) as z:
            self.focus = "rows.u16" in z.namelist()
            members = [
                "tokens.json",
                "codes.bin",
                "rows.u16" if self.focus else "scales.f16",
                "pool.bin",
            ]
            names = [*members, "meta.json"]
            if "__main__.py" in z.namelist():
                names.append("__main__.py")
            if (
                sorted(z.namelist()) != sorted(names)
                or sum(p.file_size for p in z.infolist()) > 2 << 20
            ):
                raise ValueError("unexpected archive")
            meta = json.loads(z.read("meta.json"))
            parts = {k: z.read(k) for k in members}
        version = meta["schema"]
        if version != VERSION and (self.focus or version != LEGACY):
            raise ValueError("unsupported archive version")
        if meta != dict(
            schema=version,
            bits=1,
            width=512,
            vocab=8192,
            sha256={k: hashlib.sha256(v).hexdigest() for k, v in parts.items()},
        ):
            raise ValueError("invalid model or digest")
        obj = json.loads(parts["tokens.json"])
        vocab = expand_vocabulary(obj["model"], version)
        self.cont = np.array([s.startswith("##") for s in vocab])
        obj["model"]["vocab"] = {s: i for i, s in enumerate(vocab)}
        self.tok = Tokenizer.from_str(json.dumps(obj))
        self.tok.no_padding()
        self.tok.no_truncation()
        self.codes = np.frombuffer(parts["codes.bin"], np.uint8).reshape(8192, 64)
        if self.focus:
            rows = np.frombuffer(parts["rows.u16"], "<u2").reshape(8192)
            if rows.max() >= 1 << 14 or rows[0]:
                raise ValueError("invalid focus codes")
            self.w = (rows >> 3) / 8192.0
            self.idf = (rows & 7) / 3.5 - 1
            self.kind = np.array(
                [
                    [
                        float(w.isascii() and w.isdigit()),
                        float(len(w) == 1 and w.isascii() and not w.isalnum()),
                        min(len(w), 10) / 5 - 1,
                    ]
                    for w in (s.removeprefix("##") for s in vocab)
                ]
            )
        else:
            self.w = (
                np.frombuffer(parts["scales.f16"], "<f2").astype(float).reshape(8192)
            )
        spec = parts["pool.bin"]
        self.angle, self.cues = 0.0, frozenset()
        if self.focus and len(spec) > 478:
            self.angle, self.cues = read_cues(spec[478:])
            spec = spec[:478]
        self.params = np.frombuffer(spec[:36], "<f4").astype(float)
        self.net = np.frombuffer(spec[36:], "<f2").astype(float)
        if (
            not np.isfinite(np.r_[self.w, self.params, self.net]).all()
            or self.w.min() < 0
            or self.w[0]
        ):
            raise ValueError("invalid weights")
        median = np.partition(self.w, 4095)[4095]
        if (
            self.params.size != 9
            or self.params.min() < 0
            or min(self.params[2:4]) < 1
            or max(self.params[2:4]) > 4096
            or max(*self.params[:2], *self.params[4:]) > 1
            or (self.focus and not self.params[8])
            or self.net.size != (221 if self.focus else 113 if self.params[8] else 0)
            or median <= 0
        ):
            raise ValueError("invalid pooling parameters")
        self.relative = np.minimum(3, self.w / median) - 1

    def signs(self, ids):
        return (
            np.unpackbits(self.codes[ids], axis=1, bitorder="little").astype(float) * 2
            - 1
        )

    def coherence(self, count):
        # Exclude every occurrence of the current wordpiece. Working by
        # unique id bounds memory even for very long repeated passages.
        active = np.flatnonzero(count)
        sizes = self.w * count
        total = np.zeros(512)
        for i in range(0, len(active), 512):
            k = active[i : i + 512]
            total += sizes[k] @ self.signs(k)
        cosine = np.zeros(8192)
        for i in range(0, len(active), 512):
            k = active[i : i + 512]
            rows = self.signs(k)
            other = total - rows * sizes[k, None]
            rms = np.sqrt((other * other).mean(1))
            cosine[k] = np.divide(
                (rows * other).mean(1), rms, out=np.zeros_like(rms), where=rms > 0.001
            )
        return cosine

    def adjust(self, rows, ids, pos, lead, tf, repeat, idx, n, cosine):
        left = idx > 0
        right = idx < n - 1
        agreement = (rows[1:] * rows[:-1]).mean(1) * 4
        rel = self.relative[ids]
        feat = np.stack(
            [
                pos,
                pos * lead,
                (idx < 16) * lead,
                np.full_like(pos, tf),
                repeat,
                rel[2:-1],
                self.cont[ids[2:-1]],
                self.cont[ids[3:]] * right,
                rel[1:-2] * left,
                rel[3:] * right,
                agreement[1:-1] * left,
                agreement[2:] * right,
            ],
            axis=1,
        )
        w = self.net
        h = 8
        if self.focus:
            h = 10
            current = ids[2:-1]
            prior = self.idf[ids]
            feat = np.column_stack(
                (
                    feat,
                    cosine[current] * 3,
                    prior[2:-1],
                    (prior[1:-2] * left + prior[3:] * right) * 0.5,
                    np.full_like(pos, min(np.log2(n), 10) / 5 - 1),
                    (idx < 5) * np.clip((n - 5) / 15, 0, 1),
                    self.kind[current],
                )
            )
        m = h * feat.shape[1]
        hidden = np.tanh(feat @ w[:m].reshape(h, -1).T + w[m : m + h])
        return 1 + 0.75 * self.params[8] * np.tanh(hidden @ w[m + h : -1] + w[-1])

    def embed(self, text):
        tokens = self.tok.encode(text, add_special_tokens=False).ids
        n = len(tokens)
        total = np.zeros(512)
        front, rep, h, j, p, a, b, r, mix = self.params
        tf = 1 / (1 + (n / h) ** 2)
        order = 1 / (1 + (n / j) ** 2)
        lead = min(1, max(0, (n - 8) / 24))
        count = np.bincount(tokens, minlength=8192)
        cosine = self.coherence(count) if self.focus else None
        buf = np.asarray([0, 0, *tokens, 0])
        for start in range(0, n, 512):
            end = min(start + 512, n)
            ids = buf[start : end + 3]
            idx = np.arange(start, end)
            pos = (n - 1 - 2 * idx) / max(1, n - 1)
            rows = self.signs(ids)
            w = self.w[ids]
            x = rows[2:-1]
            s = w[2:-1]
            repeat = 1 / np.sqrt(count[ids[2:-1]]) - 1
            weight = s * (1 + rep * tf * repeat + front * pos * lead)
            if mix:
                weight *= self.adjust(rows, ids, pos, lead, tf, repeat, idx, n, cosine)
            total += weight @ x
            trend = (pos * s) @ x
            total += order * p * np.r_[-trend[256:], trend[:256]]
            total += order * r * np.roll((np.sign(pos) * s) @ x, 97)
            for lag, c in ((1, a), (2, b)):
                left = np.roll(rows[2 - lag : -1 - lag], 113, axis=1)
                total += order * c * (np.sqrt(s * w[2 - lag : -1 - lag]) @ (left * x))
        if self.cues and any(
            t in self.cues or (i and tokens[i - 1] * 8192 + t in self.cues)
            for i, t in enumerate(tokens)
        ):
            theta = self.angle / (1 + (max(n - 20, 0) / 24) ** 2)
            total = (
                math.cos(theta) * total
                + math.sin(theta) * np.r_[-total[256:], total[:256]]
            )
        return (total / (np.linalg.norm(total) or 1)).astype(np.float32)


if __name__ == "__main__":
    model = Encoder(sys.argv[0])
    for line in sys.argv[1:] or sys.stdin:
        print(
            json.dumps(model.embed(line.rstrip("\n\r")).tolist(), allow_nan=False),
            flush=True,
        )
