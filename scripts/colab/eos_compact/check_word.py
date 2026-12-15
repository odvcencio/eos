"""Exercise token boundaries, packing, selection and CPU/GPU parity on Colab."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from word_bench import Family, seen_mask
from word_gain import initial, write_json
from word_gate import Contextual
from word_pool import FEATURES, blocks
from word_portable import Encoder
from word_prepare import OUT, best, key, shortlist, texts
from word_transfer import auc, paired_auc, rank_list


def check_math():
    a = np.array
    words = ["foo", " foo ", "a", "b", "BAR", "quux", "baz"]
    ids = np.array([int.from_bytes(key(t)[:8], "little", signed=True) for t in words])
    for known in (np.unique(ids[::2]), ids[:0], np.unique(ids)):
        assert np.array_equal(seen_mask(known, words), np.isin(ids, known, kind="sort"))
    assert len(shortlist(a([]), a([]), a([]), a([]))) == 0
    assert len(shortlist(a([1]), a([1]), a([1]), a([5.0]))) == 0
    selected = shortlist(
        a([0, 0, 0, 0, 1, 1]),
        a([1, 1, 3, 1, 8, 8]),
        a([3, 2, 4, 2, 9, 10]),
        a([5.0, 4.0, 3.0, 6.0, 1.0, 5.0]),
    )
    assert selected.tolist() == [1, 2, 5]  # Never label known positive 3 negative.
    picked = best(
        a([1, 1, 1, 2]),
        a([5.0, 6.0, 8.0, 5.0]),
        a([4, 5, 6, 1]),
        a([0.3, -0.1, -0.1, 0.1]),
    )
    assert picked.tolist() == [2, 3]
    labels = [0, 0, 1, 1]
    assert auc(labels, [0.0, 1.0, 1.0, 1.0]) == 0.75
    assert paired_auc(labels, labels, [0.0, 1.0, 1.0, 1.0])["delta"] == 0.25
    q = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    d = torch.cat([q, torch.tensor([[1.0, 0.0]])])
    rel = {"1": {"a": 0, "b": 1}, "2": {"b": 1, "c": 0}}
    results = rank_list(q, d, {"a": "x", "b": "y", "c": "z"}, rel)
    assert results["mrr"] == 0.75 and results["map"] == 0.75
    signs, w = initial()
    batch = [[3], [5, 6], [7], [], [8, 9, 10, 10]]

    def terms(items):
        ids = torch.tensor(
            [x for t in items for x in t], device="cuda", dtype=torch.int32
        )
        lengths = torch.tensor(list(map(len, items)), device="cuda")
        return blocks(ids, lengths, signs, w)

    together = terms(batch)
    assert together.shape == (5, len(FEATURES), 512)
    torch.testing.assert_close(together, torch.cat([terms([t]) for t in batch]))
    assert together[1, FEATURES.index("skip")].count_nonzero() == 0


def probes():
    values = [
        "",
        "a",
        "a b",
        "a b c",
        "a a a",
        "zero " * 2050,
        "this " * 882 + "amplifies",
        "one two three " * 2048,
        "No cars here",
        "She can't swim",
        "She can’t swim",
        "Neither cold nor hot",
        "You are not wrong",
        "not not never nothing",
        "never " * 54,
        "the " * 511 + "can't end",
        "can [PAD] t",
        "cannot",
        "[UNK]",
        "[PAD]",
        "a [PAD] b",
        "[CLS] a [SEP] b [MASK]",
        "ice cream",
        "cream ice",
        "éclair Café café !",
        "東京 mobile",
        "fingerprints 123-45",
    ]
    values.extend(
        "one " * n + "two three"
        for n in (14, 15, 30, 46, 62, 508, 509, 510, 511, 512, 513, 1024, 2500)
    )
    for triples in json.loads(Path("short_queries.json").read_text()).values():
        values.extend(t for row in triples for t in row)
    return list(dict.fromkeys(values))


@torch.inference_mode()
def check(folder=OUT):
    check_math()
    sentences = probes()
    manual = len(sentences)
    for corpus in ("android", "ubuntu", "overflow"):
        sentences.extend(x for _, x in list(texts(corpus + "_corpus"))[:256])
    modes = [("fixed", "order"), ("half", "context"), ("learned", "full")]
    if (folder / "omni-563k-focus.omni").exists():
        from word_focus import Enhanced

        family = Enhanced()
        modes += [("focus", "focus"), ("partial", "partial")]
    else:
        family = Contextual()
    vector = family.encode(sentences)
    if (folder / "omni-563k-refined.omni").exists():
        from word_final import Combined

        extra = Combined().encode(sentences)
        torch.testing.assert_close(
            vector["focus"], extra.pop("original"), rtol=1e-4, atol=2e-5
        )
        vector.update(extra)
        modes += [(k, k) for k in extra]
    static = Family({"original": ["original", {}]}).encode(sentences)["original"]
    torch.testing.assert_close(vector["original"], static, rtol=1e-4, atol=2e-5)
    report = {"manual": manual, "n": len(sentences), "files": {}}
    original = family.tok.get_vocab()
    for variant, mode in modes:
        for ext in ("pyz", "omni"):
            path = folder / f"omni-563k-{mode}.{ext}"
            ref = Encoder(path)
            assert ref.tok.get_vocab() == original
            target = vector[variant].cpu().numpy()
            value = np.stack([ref.embed(text) for text in sentences])
            if not np.isfinite(value).all():
                raise ValueError("nonfinite CPU output")
            np.testing.assert_allclose(target, value, atol=2e-5, rtol=1e-5)
            report["files"][path.name] = dict(
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size,
                max_abs=float(np.abs(target - value).max()),
            )
            print(path.name, report["files"][path.name], flush=True)
    tag = "release" if len(modes) > 5 else "focus" if len(modes) > 3 else "portable"
    write_json(tag + "-check.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=OUT)
    check(parser.parse_args().folder)
