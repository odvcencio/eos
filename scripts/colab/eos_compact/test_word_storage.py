"""Analytic and synthetic checks for the two storage experiments."""

import importlib.util
import unittest

import numpy as np

from verify_omni_index import reference


class PackedRows(unittest.TestCase):
    def test_zero_rounding_and_signed_pair_order(self):
        x = np.array([[0] * 8, [-7, 7, 1, -2, -3.5, 4.5, -1.5, 0]], dtype=float)
        raw, vectors = reference(x)
        self.assertEqual(raw, bytes.fromhex("00000000 79e14c0e"))
        np.testing.assert_equal(vectors[0], 0)
        np.testing.assert_allclose(
            vectors[1], np.array([-7, 7, 1, -2, -4, 4, -2, 0]) / np.sqrt(139)
        )


@unittest.skipUnless(
    all(
        importlib.util.find_spec(name)
        for name in ("torch", "pyarrow", "scipy", "tokenizers")
    ),
    "requires the experiment environment",
)
class SizeExperiments(unittest.TestCase):
    def test_q4_direction_and_zeros(self):
        import torch
        from word_size import quantized

        rng = np.random.default_rng(945)
        features = rng.normal(size=(32, 512)).astype(np.float32)
        features[0] = 0
        features[1, 3] = 100
        x = torch.from_numpy(features)
        _, expected = reference(features.astype(float))
        np.testing.assert_allclose(quantized(x, 4, "rms3"), expected, atol=1e-7)
        for b, mode in ((1, "maxabs"), (4, "fit"), (4, "rms3"), (8, "maxabs")):
            rows = quantized(x, b, mode)
            self.assertEqual(rows[0].abs().sum(), 0)
            np.testing.assert_allclose(rows[1:].norm(dim=1), 1, atol=1e-6)
        with self.assertRaises(ValueError):
            quantized(x, 1, "rms3")

    def test_replay_length(self):
        import torch
        from word_size import variants

        n = torch.tensor([0, 96, 160, 256, 320, 1280])
        x = torch.zeros(len(n), 512)
        y = x.clone()
        x[:, 0] = y[:, 1] = 1
        r = variants(x, y, torch.zeros_like(y), n)
        torch.testing.assert_close(r["original"], y)
        torch.testing.assert_close(r["fade"][:3], y[:3])
        torch.testing.assert_close(r["linear"][3:], x[3:])
        torch.testing.assert_close(r["fade"][4], (x[4] + y[4]) / (2**0.5))

    def test_left_singular_directions(self):
        import torch
        import torch.nn.functional as F
        from word_axes import compress, operator

        # A stretches input axes 1 and 3, then rotates the result. A
        # right-singular-vector approximation would stretch unrelated axes.
        a = torch.eye(16)
        a[1, 1] = 2
        a[3, 3] = 0.5
        a = torch.roll(a, 4, dims=1)
        spec = compress(a, 2)
        transform = operator(spec, device="cpu")
        rng = torch.Generator().manual_seed(12)
        x = F.normalize(torch.randn(12, 16, generator=rng))
        expected = F.normalize(x @ a)
        got = transform(x)
        torch.testing.assert_close(got @ got.T, expected @ expected.T)
        self.assertEqual(spec["rows"].dtype, np.int8)
        self.assertEqual(spec["gain"].dtype, np.float16)
        self.assertEqual(abs(spec["rows"]).max(), 7)
