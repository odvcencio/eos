import math
import unittest

from train_qwen4_draft import fit_first_prototype, fit_prototypes


def _seq(scale, seed):
    rows = []
    for field in range(6):
        hidden = [0.0] * 2048
        hidden[field] = float(scale * (field + 1))
        rows.append({"hidden": hidden, "position": 100 + field, "seed": seed})
    return rows


def _seq_with_first(first, seed):
    seq = _seq(1.0, seed)
    seq[0] = {"hidden": list(first), "position": 100, "seed": seed}
    return seq


class FitPrototypesTest(unittest.TestCase):
    def test_five_unit_prototypes_skip_field_one(self):
        draft = fit_prototypes([_seq(2.0, 1), _seq(3.0, 2)])
        self.assertEqual(len(draft), 5)
        for offset, row in enumerate(draft):
            self.assertEqual(len(row), 2048)
            self.assertTrue(all(math.isfinite(x) for x in row))
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in row)), 1.0, places=12)
            self.assertAlmostEqual(row[offset + 1], 1.0, places=12)

    def test_include_first_prepends_identically_fitted_field_one(self):
        seqs = [_seq(2.0, 1), _seq(3.0, 2)]
        default = fit_prototypes(seqs)
        self.assertEqual(default, fit_prototypes(seqs, include_first=False))
        with_first = fit_prototypes(seqs, include_first=True)
        self.assertEqual(len(with_first), 6)
        self.assertEqual(with_first[1:], default)
        self.assertEqual(with_first[0], fit_first_prototype(seqs))
        self.assertEqual(len(with_first[0]), 2048)
        self.assertAlmostEqual(math.sqrt(sum(x * x for x in with_first[0])), 1.0, places=12)
        self.assertAlmostEqual(with_first[0][0], 1.0, places=12)

    def test_include_first_is_mean_of_unit_field_one_rows(self):
        a = [0.0] * 2048
        a[0] = 2.0
        b = [0.0] * 2048
        b[1] = 3.0
        first = fit_first_prototype([_seq_with_first(a, 1), _seq_with_first(b, 2)])
        # Unit rows are e0/e1; normalized mean is (e0 + e1) / sqrt(2), float32.
        self.assertAlmostEqual(first[0], math.sqrt(0.5), places=6)
        self.assertAlmostEqual(first[1], math.sqrt(0.5), places=6)
        self.assertEqual(first[2], 0.0)

    def test_include_first_fits_only_sequences_passed_in(self):
        train = _seq(2.0, 1)
        extra_first = [0.0] * 2048
        extra_first[1] = 5.0
        first = fit_prototypes([train], include_first=True)[0]
        self.assertAlmostEqual(first[0], 1.0, places=12)
        self.assertEqual(first[1], 0.0)
        changed = fit_first_prototype([train, _seq_with_first(extra_first, 2)])
        self.assertAlmostEqual(changed[1], math.sqrt(0.5), places=6)

    def test_fit_first_prototype_rejects_bad_rows(self):
        bad = _seq_with_first([0.0] * 2047, 1)
        with self.assertRaises(ValueError):
            fit_first_prototype([bad])
        bad = _seq(1.0, 1)
        bad[0]["hidden"][0] = math.nan
        with self.assertRaises(ValueError):
            fit_first_prototype([bad])

    def test_rejects_bad_order_and_width(self):
        bad = _seq(1.0, 1)
        bad[3]["position"] = bad[2]["position"]
        with self.assertRaises(ValueError):
            fit_prototypes([bad])
        bad = _seq(1.0, 1)
        bad[2]["hidden"] = bad[2]["hidden"][:-1]
        with self.assertRaises(ValueError):
            fit_prototypes([bad])
        bad = _seq(1.0, 1)
        bad[4]["hidden"][0] = math.inf
        with self.assertRaises(ValueError):
            fit_prototypes([bad])


if __name__ == "__main__":
    unittest.main()
