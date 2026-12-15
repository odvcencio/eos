"""CPU-only first-hop diagnostics, independent of the EOS server and the answer strings.

These scores exclude the underlying copy head, decoder and grammar. Use
eval_qwen4_intent.py to evaluate answers from the full model.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from qwen4_scope_data import examples
from train_qwen4_intent import checked_pairs, sentence, table_encoder, words


def roles(s, rows):
    W = s["width"]
    in_proj = np.asarray(s["input"], dtype=np.float64).reshape(2, W, -1)
    R = np.asarray(s["recurrent"], dtype=np.float64).reshape(2, W, W)
    b = np.asarray(s["bias"], dtype=np.float64).reshape(2, W)
    out_proj = np.asarray(s["output"], dtype=np.float64).reshape(3, 2 * W)
    o = np.asarray(s["offset"], dtype=np.float64)

    a = np.asarray(rows, dtype=np.float64)
    if a.shape[0] == 0:
        return np.empty((0, 3))
    hs = []
    for d in (0, 1):
        q = a if d == 0 else a[::-1]
        h = np.zeros(W)
        y = np.empty((len(q), W))
        for i, v in enumerate(q):
            h = np.tanh(in_proj[d] @ v + R[d] @ h + b[d])
            y[i] = h
        hs.append(y if d == 0 else y[::-1])
    z = np.concatenate(hs, 1) @ out_proj.T + o
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


class IntentProjection:
    def __init__(self, head, model_dir):
        p = head["intent"]
        if model_dir.name != head["revision"] or np.any(p["hidden"]) or p.get("context") is not None:
            raise ValueError("need a matching revision and a context-free routing projection")
        self._cache = {}
        self._scope_cache = {}
        self.scope = p.get("scope")
        self.embedding = np.asarray(p["embedding"], dtype="f").astype("d")
        self.unembedding = np.asarray(p["unembedding"], dtype="f").astype("d")
        self.bias, self.gain = p["bias"], p["gain"]
        self.scope_embedding = self.scope_unembedding = None
        if self.scope is not None and not isinstance(self.scope, dict):
            raise ValueError("malformed scope")
        if self.scope:
            self.scope = {
                k: np.asarray(v, dtype="f").astype("d") if isinstance(v, list) and k not in ("embedding", "unembedding") else v
                for k, v in self.scope.items()
            }
            if ("embedding" in self.scope) != ("unembedding" in self.scope):
                raise ValueError("scope embedding and unembedding must be provided together")
            if "embedding" in self.scope:
                scoped = []
                for key, main in (("embedding", self.embedding), ("unembedding", self.unembedding)):
                    try:
                        raw = np.asarray(self.scope[key])
                        if raw.dtype.kind not in "fiu":
                            raise ValueError(f"non-numeric scope {key}")
                        arr = raw.astype("f").astype("d")
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"malformed scope {key}") from exc
                    if arr.ndim != 1 or arr.size == 0 or arr.shape != main.shape or not np.isfinite(arr).all() or np.any(np.abs(arr) > 1e4):
                        raise ValueError(f"malformed scope {key}")
                    self.scope[key] = arr
                    scoped.append(arr)
                self.scope_embedding, self.scope_unembedding = scoped

        self._rows = table_encoder(model_dir)

    def _word(self, word):
        if word not in self._cache:
            inp, out = self._rows(word)
            value = inp.sum(0) @ self.embedding + out.sum(0) @ self.unembedding
            self._cache[word] = (inp.mean(0), value, len(inp))
            if self.scope_embedding is not None:
                self._scope_cache[word] = (
                    inp.sum(0) @ self.scope_embedding + out.sum(0) @ self.scope_unembedding
                )
        return self._cache[word]

    def features(self, text):
        tokens = words(text)
        if not 0 < len(tokens) <= 128 or len(sentence(text).encode()) > 4096:
            return None
        feats = [self._word(w) for w in tokens]
        if sum(f[2] for f in feats) > 128:
            return None
        evidence = np.asarray([f[1] for f in feats])
        if not self.scope:
            return evidence.sum(), 0., 0., 0.
        probs = roles(self.scope, np.stack([f[0] for f in feats]))
        scoped_evidence = evidence
        if self.scope_embedding is not None:
            scoped_evidence = np.asarray([self._scope_cache[w] for w in tokens], dtype=np.float64)
        return (evidence.sum(), scoped_evidence @ (probs[:, 1] - probs[:, 2]),
                probs[:, 1:].mean(0).min(), probs[:, 2].max())

    def logit(self, text):
        values = self.features(text)
        if values is None:
            return 0.0, False
        base, scoped, mass, peak = values
        activated = bool(self.scope and mass >= self.scope.get("min_mass", 0.0)
                         and peak >= self.scope.get("min_peak", 0.8))
        return (scoped if activated else base + self.bias), activated

    def score(self, text):
        score, activated = self.logit(text)
        return float(self.gain * np.tanh(score)), activated

    def measure(self, pairs):
        def summary(questions):
            values, active = zip(*(self.score(t) for t in questions))
            margin = np.asarray(values).reshape(-1, 2) * [1, -1]
            return dict(
                total=len(values),
                positive=int((margin[:, 0] > 0).sum()),
                negative=int((margin[:, 1] > 0).sum()),
                both=int((margin > 0).all(1).sum()),
                correct=int((margin > 0).sum()),
                activated=sum(active),
                mean_margin=float(margin.mean()),
            )

        singles = ["Follow the chain for " + s for pair in pairs for s in pair]
        contrasts = [" ".join(ws) for ws, labels in examples(pairs, validation=True) if 2 in labels]
        return dict(single=summary(singles), contrast=summary(contrasts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--validation", type=Path, required=True)
    ap.add_argument("adapters", type=Path, nargs="+")
    args = ap.parse_args()
    pairs = checked_pairs(args.validation, [])
    for path in args.adapters:
        p = IntentProjection(json.loads(path.read_text()), args.model_dir)
        print(path, json.dumps(p.measure(pairs)), flush=True)
