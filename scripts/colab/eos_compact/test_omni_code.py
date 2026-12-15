"""Check the candidate sets and code ranking metrics without any model files."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare_omni_code import bm25, callers, order, quality, reciprocal, terms


class CodeRanking(unittest.TestCase):
    def test_mask_and_ties(self):
        scores = np.array([[1.0, 4.0, 1.0, 0.0], [1.0, 1.0, 3.0, 4.0]])
        mask = [1, 2]
        np.testing.assert_array_equal(order(scores, mask), [[0, 2, 3], [3, 0, 1]])
        r = quality(scores, [{2}, {3, 1}], mask)
        self.assertAlmostEqual(r["per_query"]["0"], 1 / math.log2(3))
        self.assertAlmostEqual(r["per_query"]["1"], 1.5 / (1 + 1 / math.log2(3)))
        self.assertAlmostEqual(r["recall"], 1)
        self.assertAlmostEqual(r["mrr"], 0.75)
        expected = np.array([[1 / 61, 0, 1 / 62, 1 / 63], [1 / 62, 1 / 63, 0, 1 / 61]])
        np.testing.assert_allclose(reciprocal(scores, mask), expected)
        for bad in (set(), {1}, {4}, {-1}):
            with self.assertRaises(ValueError):
                quality(scores, [bad, {3}], mask)
        self.assertEqual(quality(np.ones((1, 13)), [set(range(13))])["ndcg"], 1.0)
        self.assertAlmostEqual(
            quality(np.ones((1, 13)), [set(range(13))])["recall"], 10 / 13
        )

    def test_group_callers_and_remove_self(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "eos-code").mkdir()
            corpus = root / "eos-code" / "corpus.jsonl"
            pairs = root / "raw_pairs.jsonl"

            def write(path, items):
                path.write_text("".join(json.dumps(x) + "\n" for x in items))

            write(
                corpus,
                [
                    {"text": t, "title": str(i)}
                    for i, t in enumerate(["a b", "go", "set"])
                ],
            )
            write(
                pairs,
                [
                    {"pair_type": "caller_to_callee", "query": "A    B", "positive": p}
                    for p in ("go", "go", "set")
                ],
            )
            docs, q, hits, mask, _ = callers(root, ["other"])
            self.assertEqual(
                (docs, q, hits, mask),
                (["0 a b", "1 go", "2 set"], ["A B"], [{1, 2}], [0]),
            )
            with self.assertRaises(ValueError):
                callers(root, ["a b"])
            write(
                pairs,
                [{"pair_type": "caller_to_callee", "query": "a b", "positive": "a b"}],
            )
            with self.assertRaises(ValueError):
                callers(root, [])

    def test_lexical_control(self):
        self.assertEqual(
            list(terms("loadHTTPClient_4")),
            ["loadhttpclient", "load", "http", "client", "4"],
        )
        s = bm25(["client", "unknown"], ["client getClient", "worker", "getHTTP"])
        self.assertEqual(s.shape, (2, 3))
        self.assertGreater(s[0, 0], 0)
        self.assertEqual(np.count_nonzero(s), 1)
