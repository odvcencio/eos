import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from train_qwen4_context import context_logit, fit_context_head


def _fixture(seed=0, flip=False):
    rng = np.random.default_rng(seed)
    dim = 16
    direction = rng.normal(size=dim)
    direction /= np.linalg.norm(direction)
    s0 = -1.0 if flip else 1.0

    def make(pairs):
        common = rng.normal(size=(pairs, dim))
        prompt = np.empty((2 * pairs, dim))
        opener = rng.normal(size=(2 * pairs, dim))
        prompt[0::2] = common + 4 * s0 * direction + 0.05 * rng.normal(size=(pairs, dim))
        prompt[1::2] = common - 4 * s0 * direction + 0.05 * rng.normal(size=(pairs, dim))
        y = np.empty(2 * pairs)
        y[0::2], y[1::2] = s0, -s0
        return prompt, opener, y

    ptr, otr, ytr = make(32)
    pva, ova, yva = make(16)
    return dict(prompt_train=ptr, opener_train=otr, y_train=ytr,
                prompt_val=pva, opener_val=ova, y_val=yva)


def _fit(f, f_val=None, **kw):
    v = f if f_val is None else f_val
    return fit_context_head(
        f["opener_train"], f["prompt_train"], f["y_train"],
        v["opener_val"], v["prompt_val"], v["y_val"], **kw)


class ContextFitTest(unittest.TestCase):
    def test_context_head_pair_orientation_and_parity(self):
        grid = dict(
            view_scales=((1.0, 0.0), (0.0, 1.0), (1.0, 1.0)),
            common_weights=(1.0, 4.0),
            lambda_rels=(0.1, 1.0, 10.0),
            top_k=3,
        )
        for flip in (False, True):  # either alternating orientation
            f = _fixture(flip=flip)
            before = f["prompt_train"].copy()
            out = _fit(f, **grid)

            assert np.array_equal(f["prompt_train"], before)  # inputs immutable
            assert out[-1]["context"]["bias"] == 0.0
            assert all(v == 0.0 for v in out[-1]["context"]["prompt"])

            best = out[0]
            assert len(best["context"]["prompt"]) == len(best["context"]["opener"]) == 16
            assert best["metrics"]["validation"]["both_pairs"] >= 15
            rebuilt = context_logit(best["context"], f["prompt_val"], f["opener_val"])
            assert np.allclose(rebuilt, best["scores"]["validation"], atol=1e-6)


    def test_validation_data_does_not_train_weights(self):
        grid = dict(
            view_scales=((1.0, 0.0),),
            common_weights=(1.0,),
            lambda_rels=(0.1,),
            top_k=1,
        )
        f = _fixture(seed=3)
        other_val = _fixture(seed=99)
        a = _fit(f, **grid)[0]["context"]
        b = _fit(f, other_val, **grid)[0]["context"]
        assert a == b  # alpha, centers, and scales came only from training rows


class ContextDataTest(unittest.TestCase):
    def setUp(self):
        from qwen4_intent_data import build, intent_manifest
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.train = root / "train.json"
        self.archive = build("train", 1)
        self.train.write_text(json.dumps(intent_manifest("train", 1, self.archive)))
        self.paths = []
        for prefix, count in (("amber", 480), ("indigo", 160)):
            text = [prefix + " " + chr(i // 26 + 97) + chr(i % 26 + 97) for i in range(count)]
            path = root / (prefix + ".json")
            path.write_text(json.dumps([["live " + t, "practice " + t] for t in text]))
            self.paths.append(path)

    def test_disjoint_and_provenance(self):
        from collections import Counter
        from qwen4_context_data import build_teacher
        from train_qwen4_intent import words
        data = build_teacher(self.train, *self.paths)
        self.assertTrue(data["first_field_only"])
        self.assertEqual(data["archive"], self.archive["archive"])
        labels = {(e["project"], e["channel"]): (e["answer"], e["sources"])
                  for e in self.archive["examples"]}
        examples = data["examples"]
        self.assertEqual(len({e["seed"] for e in examples}), 1280)
        for e in examples:
            self.assertEqual(labels[e["project"], e["channel"]], (e["answer"], e["sources"]))
        groups = {k: {e["project"] for e in examples if e["family"] == k}
                  for k in ("fit", "validation")}
        self.assertEqual((len(groups["fit"]), len(groups["validation"])), (48, 16))
        self.assertTrue(groups["fit"].isdisjoint(groups["validation"]))
        self.assertEqual(Counter(e["kind"] for e in examples),
                         {"single": 640, "desired": 320, "excluded": 320})
        for a, b in zip(examples[::2], examples[1::2], strict=True):
            self.assertEqual(a["pair_id"], b["pair_id"])
            self.assertNotEqual(a["channel"], b["channel"])
            self.assertNotEqual(a["answer"], b["answer"])
            if a["kind"] != "single":
                self.assertEqual(Counter(words(a["question"])), Counter(words(b["question"])))
        with self.assertRaises(ValueError):
            build_teacher(self.train, self.paths[0], self.paths[0])

    def test_trace_identity_and_shape(self):
        from qwen4_context_data import build_teacher
        from qwen4_semantic_data import FIELDS
        from train_qwen4_context import load_trace
        examples = build_teacher(self.train, *self.paths)["examples"][:2]
        groups = [dict(keys=["link/q", "word/" + ex["channel"]], count=1) for ex in examples]
        rows = [dict(revision="rev", seed=ex["seed"], value=json.loads(ex["answer"])[FIELDS[0]],
                     source=ex["sources"][0], position=5, prompt_tokens=503000, groups=groups,
                     positive=i, hidden=[1] * 2048, prompt_hidden=[2] * 2048)
                for i, ex in enumerate(examples)]
        trace = self.train.parent / "trace.jsonl"

        def read(sample):
            trace.write_text("".join(json.dumps(row) + "\n" for row in sample))
            return load_trace(examples, trace, "rev")
        self.assertEqual(read(rows)[0].shape, (2, 2048))
        for k, v in [("positive", 1), ("position", 4), ("revision", "other"), ("source", -1),
                     ("seed", "other"), ("value", ""), ("prompt_hidden", [0.]),
                     ("prompt_hidden", [float("nan")] * 2048)]:
            with self.subTest(field=k), self.assertRaises(ValueError):
                read([dict(rows[0], **{k: v}), rows[1]])
        with self.assertRaises(ValueError):
            read(rows[:1])

    def test_fusion_requires_project_robustness(self):
        from train_qwen4_context import select_fusion
        y = np.tile([1., -1.], 4)
        examples = [dict(kind="single" if i % 4 < 2 else "desired", project=i//4)
                    for i in range(8)]
        x = np.column_stack((y, np.zeros_like(y)))
        model = dict(meta={}, context=dict(prompt=[1., 0.], opener=[0., 0.], bias=0.))
        for count, acceptable in [(0, False), (2, False), (4, False), (6, True)]:
            base = y.copy()
            base[:count] *= -0.1
            ctx, report = select_fusion(examples, base, y, x, x, [model])
            self.assertEqual(ctx is not None, acceptable)
            self.assertEqual(report["selected"]["scale"] > 0, acceptable)
