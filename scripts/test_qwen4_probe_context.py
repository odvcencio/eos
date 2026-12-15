import unittest

import numpy as np

import train_qwen4_context as t


def _row(probes, vecs):
    return {"probes": probes, "probe_hidden": [v.tolist() for v in vecs]}


class ProbeBindingTest(unittest.TestCase):
    def test_validate_probe(self):
        t._validate_probe("choose the safer option")
        for bad in ("", " leading", "trailing ", "tab\tsep", "café",
                    "x" * 513, "<|im_start|>", "a |> b"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                t._validate_probe(bad)

    def test_index_by_matching_string_not_position(self):
        dim = t.HIDDEN
        a = np.full(dim, 1.0, dtype="f")
        b = np.full(dim, 2.0, dtype="f")
        _, idx, arr = t._bound_probe_row(_row(["alpha probe", "beta probe"], [a, b]),
                                         "beta probe", None)
        self.assertEqual(idx, 1)
        self.assertTrue(np.array_equal(arr[idx], b))
        _, idx, arr = t._bound_probe_row(_row(["beta probe", "alpha probe"], [b, a]),
                                         "beta probe", None)
        self.assertEqual(idx, 0)
        self.assertTrue(np.array_equal(arr[idx], b))  # same vector follows its string

    def test_rejects_unbound_duplicate_mismatched_and_bad_vectors(self):
        dim = t.HIDDEN
        good = np.ones(dim, dtype="f")
        cases = [
            _row(["beta probe", "beta probe"], [good, good]),   # duplicate
            _row(["alpha probe"], [good]),                        # unrequested string below
            _row(["alpha probe", "beta probe"], [good]),          # wrong count
            _row(["beta probe"], [np.zeros(dim, dtype="f")]),    # zero
            _row(["beta probe"], [np.full(dim, np.nan, dtype="f")]),  # nonfinite
            _row(["beta probe"], [np.ones(dim - 1, dtype="f")]),  # shape
        ]
        for row in cases:
            with self.assertRaises(ValueError):
                t._bound_probe_row(row, "beta probe", None)
        with self.assertRaises(ValueError):  # list changed across rows
            t._bound_probe_row(_row(["beta probe"], [good]), "beta probe",
                               ["alpha probe"])

    def test_export_only_on_selected_nonzero_scale(self):
        ctx = {"prompt": [1.0], "opener": [2.0], "bias": 0.5}
        self.assertEqual(t._export_probe(ctx, "alpha probe"),
                         {**ctx, "probe": "alpha probe"})
        self.assertIsNone(t._export_probe(None, "alpha probe"))  # zero fallback: no export
        self.assertEqual(t._export_probe(ctx, None), ctx)        # ordinary path unchanged


if __name__ == "__main__":
    unittest.main()
