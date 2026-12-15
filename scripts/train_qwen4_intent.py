"""Train one contrastive routing direction on verified Qwen4 evidence pairs.

The existing copy head still scores every field. Only the first-hop choice
between two question-linked record markers gets an opposed logit adjustment.
The fit uses NumPy and tokenizers, with no GPU or backbone updates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

from qwen4_intent_data import CHANNELS, FIT_PAIRS
from qwen4_semantic_data import frozen
from train_qwen4_semantic import load_teacher_traces

KEYS = tuple("word/" + c for c in CHANNELS)
HIDDEN = 2048
VOCAB = 248320


def sentence(text):
    return re.split(r"[.!?\r\n]", text.rstrip(" \t\r\n.!?"))[-1]


def words(text):
    return [w.lower() for w in re.findall("[a-zA-Z]+", sentence(text))]


def checked_pairs(path, examples):
    pairs = json.loads(path.read_text())
    seen = {tuple(words(ex["question"])) for ex in examples}
    if not isinstance(pairs, list):
        raise ValueError("expected a list of paired qualifiers")
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("expected two phrases per pair")
        for text in pair:
            if not isinstance(text, str) or not words(text) or set(words(text)).intersection(CHANNELS):
                raise ValueError("invalid or explicit label in augmentation")
            key = tuple(words("Follow the chain for " + text))
            if key in seen:
                raise ValueError("duplicate or overlapping qualifier")
            seen.add(key)
    return pairs


def label(ex, row):
    """Verify roles using the archive-derived supervision, never question text."""
    positive = row["groups"][row["positive"]]["keys"]
    choice = CHANNELS.index(ex["channel"])
    if ("link/q" not in positive or KEYS[choice] not in positive or KEYS[1-choice] in positive or
            not any("link/q" in g["keys"] and KEYS[1-choice] in g["keys"] for g in row["groups"])):
        raise ValueError("missing counterfactual or incorrect channel supervision")
    return 1 if choice == 0 else -1


def unit(x):
    import numpy as np
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("invalid token or hidden row")
    return x / norms


def table_encoder(model_dir):
    import numpy as np
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tables = []
    for name in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        path = model_dir / f"tensor-{hashlib.sha256(name.encode()).hexdigest()}.bin"
        if path.stat().st_size != VOCAB * HIDDEN * 2:
            raise ValueError("invalid BF16 table size")
        tables.append(np.memmap(path, dtype="<u2", mode="r", shape=(VOCAB, HIDDEN)))

    def encode(text):
        ids = [i for w in words(text) for i in tokenizer.encode(" " + w, add_special_tokens=False).ids]
        if not 0 < len(ids) <= 128 or min(ids) < 0 or max(ids) >= VOCAB or len(sentence(text).encode()) > 4096:
            raise ValueError("unsupported qualifier")
        return tuple(unit((table[ids].astype("<u4") << 16).view("<f4").astype("d"))
                     for table in tables)
    return encode


def encoder(model_dir):
    import numpy as np
    rows = table_encoder(model_dir)
    return lambda text: np.concatenate([v.sum(0) for v in rows(text)])


def paired_design(pooled, hidden, y, fit, aug, common_weight=1.0):
    """Dual ridge, then fold fit-only centering and scales into a single vector.

    Each balanced pair trains both the difference and the common offset.
    Augmentation supplies no hidden states. Its centered hidden feature is zero.
    """
    import numpy as np
    use = np.r_[0:fit, len(hidden):len(pooled)]
    h_mean = hidden[:fit].mean(0)
    center = np.r_[pooled[use].mean(0), h_mean]
    x = np.column_stack([pooled, np.vstack([hidden, np.tile(h_mean, (len(aug), 1))])]) - center
    rms = np.sqrt(np.mean((x[use] ** 2).reshape(len(use), 3, HIDDEN).sum(2), axis=0))
    normalizer = np.repeat(1 / np.maximum(rms, 1e-12), HIDDEN)
    design = x[use] * normalizer
    response = np.r_[y[:fit], aug]
    if not np.isfinite(common_weight) or not 0 <= common_weight <= 16:
        raise ValueError("invalid common weight")
    if common_weight != 1.0:
        # Reweight only the nuisance component shared by a pair. Its
        # target is zero because the two labels always have opposite signs.
        if len(response) % 2 or not np.all(response[::2] == -response[1::2]):
            raise ValueError("expected opposed training pairs")
        pairs = design.reshape(len(response)//2, 2, -1)
        pairs += (np.sqrt(common_weight) - 1) * pairs.mean(1, keepdims=True)
    # Reuse the three Gram matrices across modality and penalty sweeps.
    parts = np.split(design, 3, axis=1)
    grams = [v @ v.T for v in parts]

    def solve(scales, lam):
        gram = sum(g * scale ** 2 for g, scale in zip(grams, scales, strict=True))
        gram.flat[::len(use)+1] += lam
        alpha = np.linalg.solve(gram, response)
        direction = (design.T @ alpha) * normalizer * np.repeat(np.square(scales), HIDDEN)
        bias = -float(center @ direction)
        return direction, bias, x[:len(hidden)] @ direction

    return solve


def metrics(margin):
    return dict(correct=int((margin > 0).sum()), total=len(margin),
                both=int((margin.reshape(-1, 2) > 0).all(1).sum()),
                worst=float(margin.min()), mean=float(margin.mean()))


def average_adapters(a, b):
    """Fold two compatible routing projections into a single direction before tanh."""
    first, second = a.copy(), b.copy()
    x, y = first.pop("intent").copy(), second.pop("intent")
    if (set(x) != set(y) or "scope" in x or "context" in x or first != second
            or any(x[k] != y[k] for k in ("positive_key", "negative_key", "gain"))):
        raise ValueError("cannot average unrelated semantic heads")
    for key in ("embedding", "unembedding", "hidden"):
        x[key] = [(i + j) * 0.5 for i, j in zip(x[key], y[key], strict=True)]
    x["bias"] = (x["bias"] + y["bias"]) * 0.5
    return dict(first, intent=x)


def train(manifest, trace, adapter, model_dir, augmentation, output, average_with=None,
          common_weight=1.0, lexical_only=False):
    import numpy as np
    meta, data = frozen(manifest)
    if meta.get("task") != "intent-v1" or meta["split"] != "train":
        raise ValueError("expected a frozen intent training archive")
    ex = data["examples"]
    sequences = load_teacher_traces(manifest, trace)
    head = json.loads(adapter.read_text())
    revision = sequences[0][0]["revision"]
    if (head.get("version") != 2 or head["hidden"] != HIDDEN or head.get("query") or "intent" in head
            or revision != head["revision"] or model_dir.name != revision):
        raise ValueError("expected matching unmodified semantic head, trace and EOS revision directory")
    y = np.asarray([label(case, seq[0]) for case, seq in zip(ex, sequences, strict=True)])
    fit = 2 * FIT_PAIRS
    for i in range(0, len(ex), 2):
        if (ex[i]["project"] != ex[i+1]["project"] or y[i] == y[i+1] or
                any(e["family"] != ("train" if i < fit else "validation") for e in ex[i:i+2])):
            raise ValueError("inconsistent paired split")
    pairs = checked_pairs(augmentation, ex)
    aug = np.tile([1, -1], len(pairs))
    encode = encoder(model_dir)
    pooled = np.stack([encode(case["question"]) for case in ex] +
                      [encode("Follow the chain for " + phrase) for pair in pairs for phrase in pair])
    hidden = unit(np.stack([seq[0]["hidden"] for seq in sequences]).astype("d"))
    solve = paired_design(pooled, hidden, y, fit, aug, common_weight=common_weight)
    best = None
    candidates = []
    for scales in [(1, 1, 0.25), (1, 1, 0), (1, 0, 0.25), (1, 0, 0), (0, 0, 1)]:
        if lexical_only and scales[2]:
            continue
        for lam in (0.1, 1.0, 4.0, 16.0):
            w, b, scores = solve(scales, lam)
            report = metrics((scores * y)[fit:])
            candidates.append(dict(scales=scales, lam=lam, **report))
            key = (report["both"], report["correct"], report["worst"], report["mean"])
            if best is None or key > best[0]:
                best = key, w, b, len(candidates)-1

    _, w, b, winner = best
    # Calibrate the sign with a bounded boost. No effect without matched
    # question links, including when the copy head should abstain.
    w = (4*w).astype("f")
    if not np.isfinite(w).all() or abs(w).max() > 1e4 or not abs(4*b) <= 1e4:
        raise ValueError("invalid projection")
    embedding, unembedding, native = w.reshape(3, HIDDEN).tolist()
    head["intent"] = dict(positive_key=KEYS[0], negative_key=KEYS[1],
                          embedding=embedding, unembedding=unembedding, hidden=native,
                          bias=4*b, gain=4.0)
    if average_with:
        head = average_adapters(head, json.loads(average_with.read_text()))
    intent = head["intent"]
    weights = np.concatenate([intent[k] for k in ("embedding", "unembedding", "hidden")]).astype("f")
    logits = np.column_stack([pooled[:len(ex)], hidden]) @ weights + intent["bias"]
    def source(x):
        return hashlib.sha256(x.read_bytes()).hexdigest()

    report = dict(train=metrics((logits*y)[:fit]), validation=metrics((logits*y)[fit:]),
                  paired_swap=metrics((logits[fit:].reshape(-1, 2)[:, ::-1].ravel()*y[fit:])),
                  fit_pairs=FIT_PAIRS, augmentation_pairs=len(pairs), parameters=int(w.size)+1,
                  chosen=candidates[winner], candidates=candidates, trace_sha256=source(trace),
                  base_sha256=source(adapter), augmentation_sha256=source(augmentation),
                  train_archive=meta["archive_sha256"], revision=revision)
    if average_with:
        report["averaged_with_sha256"] = source(average_with)
    report.update(common_weight=common_weight, lexical_only=lexical_only)
    output.mkdir()
    for name, obj in (("adapter", head), ("metrics", report)):
        (output / f"{name}.json").write_text(json.dumps(obj, allow_nan=False) + "\n")
    print(report["chosen"], "training", report["train"], "validation", report["validation"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "trace", "adapter", "model-dir", "augmentation", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--average-with", type=Path, help="fold in a second trained projection with equal weight")
    parser.add_argument("--common-weight", type=float, default=1.,
                        help="weight shared features of opposed pairs relative to their difference")
    parser.add_argument("--lexical-only", action="store_true",
                        help="restrict routing candidates to normalized input and output embeddings")
    train(**vars(parser.parse_args()))
