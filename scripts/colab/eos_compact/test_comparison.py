"""Check task balancing, deterministic intervals and mismatched evaluation sets."""

import unittest
from compare_deployment import compare as compare_deployment
from compare_retrieval import compare, exclude
from short_queries import diagnose


class ComparisonTests(unittest.TestCase):
    def test_short_contrasts(self):
        data = {"q": [1.0, 0.0], "p": [1.0, 0.0], "n": [0.0, 1.0], "x": [0.0, 0.0]}
        for a, b, outcome in [("p", "n", "wins"), ("n", "p", "losses"), ("p", "q", "ties")]:
            self.assertEqual(diagnose(data.__getitem__, [("q", a, b)])[outcome], 1)
        for rows in [[], [("q", "n", "n")], [("q", "p", "x")], [("q", "p", "n")] * 2]:
            with self.assertRaises(ValueError):
                diagnose(data.__getitem__, rows)

    def test_native_pairing(self):
        cases = [{"answer": "Tokyo", "kind": "capital", "aliases": []}]
        active = [{"id": s, "weight": 1.0} for s in ("news", "review")]

        def record(answer, ids=active):
            return {"cases_sha256": "abc", "outputs": {"auto": {"0": {"answer": answer, "active": ids}}}}

        base = record("Tokyo")
        delta = compare_deployment(cases, "abc", base, record("Tunis", active[::-1]))
        self.assertEqual((delta["native_only"], delta["changed_weights"]), (1, 0))
        delta = compare_deployment(cases, "abc", base, record("Tokyo.", []))
        self.assertEqual((delta["changed_ids"], delta["changed_answer"], delta["native_only"]), (1, 1, 0))
        for other in [
            record("Tokyo", active * 2),
            {**base, "cases_sha256": "xyz"},
            {**base, "outputs": {"auto": {}}},
        ]:
            with self.assertRaises(ValueError):
                compare_deployment(cases, "abc", base, other)

    def test_constant(self):
        current = {"one": {"x": 0.5}, "two": {"a": 1.0, "b": 1.0}}
        control = {"two": {"b": 0.0, "a": 0.0}, "one": {"x": 1.0}}
        result = compare(current, control, n_boot=100)
        self.assertEqual(result["delta"], 0.25)
        self.assertEqual(result["ci95"], [0.25, 0.25])
        self.assertEqual(result["macro"], 0.75)
        self.assertEqual(result["control_macro"], 0.5)
        self.assertEqual(compare(current, current)["ci95"], [0.0, 0.0])

    def test_overlap(self):
        data = {"one": {"x": 0.1, "y": 0.2}}

        def filtered(ids):
            return exclude(data, {"one": {"queries": 2, "exclude_from_clean": ids}})

        self.assertEqual(filtered(["x"]), {"one": {"y": 0.2}})
        self.assertEqual(len(data["one"]), 2)
        for invalid in (["z"], ["x", "x"], ["x", "y"]):
            with self.assertRaises(ValueError):
                filtered(invalid)

    def test_invalid(self):
        a = {"one": {"x": 0.3}}
        for bad in ({}, {"one": {}}, {"one": {"x": float("nan")}}, {"one": {"x": 2}}, {"one": {"y": 1.0}}):
            with self.assertRaises(ValueError):
                compare(a, bad)

    def test_order_and_seed(self):
        a = {"one": {"x": 0.3, "y": 0.9}}
        b = {"one": {"y": 0.8, "x": 0.1}}
        first = compare(a, b, n_boot=121)
        self.assertEqual(first, compare(a, {"one": {"x": 0.1, "y": 0.8}}, n_boot=121))
        self.assertLess(first["ci95"][0], first["ci95"][1])
