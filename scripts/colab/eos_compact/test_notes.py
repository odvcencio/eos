"""Offline checks for optional retrieval, scoring and scale calibration."""

import unittest

import numpy as np

from calibrate_scales import choose, scales
from deployment import unpacked_weights
from notes import Notes, context
from note_choices import extract, train_label
from score_notes import measure
from similarity import spearman


class NoteTests(unittest.TestCase):
    def test_index_and_answer_isolation(self):
        pairs = [
            (q, str(i))
            for i, q in enumerate(("fox red scarf", "fox red scarf", "red fox scarf", "red fox scarf"))
        ]
        pairs.extend((f"a spare record number {i}", "forbidden") for i in range(60))
        notes = Notes(pairs)

        def ids(q, **kw):
            return [i for i, _ in notes.search(q, **kw)]

        self.assertEqual(ids("red FOX"), [2, 3, 0])
        self.assertEqual(ids("red fox", skip=2), [3, 0, 1])
        self.assertEqual(ids("red red RED"), [0, 1, 2])
        self.assertEqual(ids("fox RED"), [0, 1, 2])
        self.assertEqual(ids("fox missing red"), [0, 1, 2])
        self.assertEqual(ids("forbidden"), [])
        self.assertEqual(ids("a spare record"), [])

    def test_position_supervision(self):
        pairs = [("First?", "wrong"), ("Second?", "answer"), ("Last?", "irrelevant")]
        x = {"answer": "right", "aliases": ["answer"], "context": context(pairs)}
        self.assertEqual(train_label(x)["answer"], "B")
        self.assertIsNone(train_label({**x, "aliases": []}))
        self.assertIsNone(train_label({**x, "context": x["context"] + " A: ambiguous"}))
        self.assertEqual(extract("B", [0, 1, 2], pairs), "answer")
        for invalid in ("", "AC", "a", "D", "B.", "A and B"):
            self.assertEqual(extract(invalid, [0, 1, 2], pairs), "")
        self.assertEqual(extract("C", [0, 1], pairs), "")

    def test_frozen_note_alignment(self):
        pairs = [("Q?", "first"), ("Question?", "second")]
        item = {
            "kind": "open_nq",
            "tags": ["facts"],
            "question": "Unseen?",
            "note_ids": [0, 1],
            "context": context(pairs),
            "answer": "second",
            "aliases": [],
        }
        hit = {"answer": "second", "note_ids": [0, 1]}
        for p in ([], [{**hit, "note_ids": [1, 0]}]):
            with self.assertRaises(ValueError):
                measure([item], p, pairs)
        miss = {**item, "answer": "none"}
        data = measure([item, miss], [hit, hit], pairs)["counts"]["all"]
        self.assertEqual(
            (data["n"], data["search"], data["any_note"], data["generated"], data["wrong_copy"]),
            (2, 0, 1, 1, 1),
        )
        for key in ([-1, 0], [0, 0], [0, 2], [True]):
            with self.assertRaises(ValueError):
                measure([{**item, "note_ids": key}], [hit], pairs)


class MetricTests(unittest.TestCase):
    def test_deployment_rounding(self):
        for k in (7, 127):
            x = np.zeros((3, 67), dtype=np.float32)
            x[1, :5] = [k, 0.5, -0.5, np.nextafter(np.float32(0.5), np.float32(0)), -1.5]
            x[1, 64:] = [2 * k, -1, 1]
            x[2, :2] = [-4 * k, 2]
            expected = x.copy()
            expected[1, 1:5] = [1, -1, 0, -2]
            expected[1, 65:] = [-2, 2]
            expected[2, 1] = 4
            np.testing.assert_array_equal(unpacked_weights(x, k), expected)
        for invalid in (np.array([[np.inf]]), np.empty((2, 0)), np.ones(3)):
            with self.assertRaises(ValueError):
                unpacked_weights(invalid, 7)

    def test_scale_guard(self):
        base = dict(nli_accuracy=0.8, marco_accuracy=0.8, marco_mrr10=0.8)
        scores = {
            (0, 0): base,
            (1, 0): {**base, "nli_accuracy": 0.79, "marco_mrr10": 0.9},
            (0.25, 0): {**base, "marco_mrr10": 0.8001},
        }
        self.assertEqual(choose(scores), (0, 0))
        scores[(0.5, 0)] = {**base, "marco_mrr10": 0.81}
        self.assertEqual(choose(scores), (0.5, 0))
        weights = [0] * 5 + [0.125, 0.25]
        df = [24, 0, 0, 0, 0, 8, 11]
        np.testing.assert_array_equal(scales(weights, df, 18, 0, 0), weights)
        for i, j in ((-0.5, 0.25), (0.5, 0.5), (0.25, -0.25)):
            x = scales(weights, df, 18, i, j)
            np.testing.assert_array_equal(x > 0, np.array(weights) > 0)
        for invalid in ([0, -1], [0, 0, 0, 0, 0, 33, 0], [0] * 6 + [float("nan")]):
            with self.assertRaises(ValueError):
                scales(weights, invalid, 18, 0, 0)

    def test_tied_similarity_ranks(self):
        a = [1, 2, 2, 4]
        self.assertAlmostEqual(spearman(a, [1, 7, 7, 9], [True] * 4), 1)
        self.assertAlmostEqual(spearman(a, [4, 2, 2, 1], [True] * 4), -1)
        self.assertAlmostEqual(spearman(a, [1, 7, 7, 0], [True] * 3 + [False]), 1)
        for y, mask in (
            (a, [True]),
            (a, [False] * 4),
            ([1] * 4, [True] * 4),
            ([1, 2, 3, float("nan")], [True] * 4),
        ):
            with self.assertRaises(ValueError):
                spearman(a, y, mask)
