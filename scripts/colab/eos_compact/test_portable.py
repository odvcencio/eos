import unittest
import numpy as np
from portable import (
    pool,
    quantize,
    table,
    encode_planes,
    decode_planes,
    plane_table,
    compact_tokenizer,
    restore_tokenizer,
)
import json


class PortableTests(unittest.TestCase):
    def test_packed_rows(self):
        rows = np.array([[-1.0, 1.0, 0.0, 0.0], [0.5, -0.5, 0.3, 0.9], [0.0, 0.0, 0.0, 0.0]], np.float32)
        scales = np.array([1.0, 0.25, 0.0], np.float32)
        packed, weights = quantize(rows, scales)
        self.assertEqual(packed[:2], bytes([224, 119]))
        codes, s = table(packed, weights, *rows.shape)
        for ids in ([], [2], [1, 1, 0, 2], [0, 1, 1] * 275):
            actual = pool(codes, s, ids)
            expected = (np.round(rows[ids] * 7) / 7 * scales[ids, None]).sum(0, dtype=np.float64)
            if np.linalg.norm(expected):
                expected /= np.linalg.norm(expected)
            np.testing.assert_allclose(actual, expected, atol=2.0e-6)
        for bad in [[-1], [3]]:
            with self.assertRaises(ValueError):
                pool(codes, s, bad)

    def test_corruption(self):
        rows = np.array([[0.0, 1.0]])
        for w in [-1.0, float("inf"), float("nan")]:
            with self.assertRaises(ValueError):
                quantize(rows, [w])
            with self.assertRaises(ValueError):
                table(bytes([0]), np.array([w], dtype="<f4").tobytes(), 1, 2)
        for invalid in [b"", bytes([15]), bytes([240])]:
            with self.assertRaises(ValueError):
                table(invalid, bytes(4), 1, 2)
        with self.assertRaises(ValueError):
            quantize([[2.0, 1.0]], [0.0])

    def test_bit_planes(self):
        for bits in (1, 2, 3):
            codes = np.tile(np.arange(8, dtype=np.uint8) % (1 << bits), (3, 2))
            codes[1] = codes[1, ::-1].copy()
            packed = encode_planes(codes, bits)
            expected = bytes([170, 170, 204, 204, 240, 240])[: bits * 2]
            self.assertEqual(packed[: 2 * bits], expected)
            self.assertEqual(len(packed), 3 * 2 * bits)
            raw = np.array([0.25, 0.5, 0], dtype="<f2").tobytes()
            planes, scale = plane_table(packed, raw, 3, 16, bits)
            rows = 2 * codes.astype(np.float32) - ((1 << bits) - 1)
            np.testing.assert_array_equal(decode_planes(planes), rows)
            for ids in ([], [1], [2], [0, 1, 2, 0], [1, 2, 0, 0, 1] * 205):
                total = (rows[ids] * scale[ids, None]).sum(axis=0)
                np.testing.assert_allclose(
                    pool(planes, scale, ids), total / (np.linalg.norm(total) or 1.0), atol=1e-6
                )
            for p in (packed[:-1], packed + b"x"):
                with self.assertRaises(ValueError):
                    plane_table(p, raw, 3, 16, bits)
            for bad in (np.nan, np.inf, -0.25):
                with self.assertRaises(ValueError):
                    plane_table(packed, np.full(3, bad, dtype="<f2").tobytes(), 3, 16, bits)
            codes[0, 0] = 1 << bits
            with self.assertRaises(ValueError):
                encode_planes(codes, bits)

    def test_tokenizer_roundtrip(self):
        spec = {"model": {"vocab": {"a": 1, "ñ": 0, "##x": 2}}, "added_tokens": []}
        self.assertEqual(json.loads(restore_tokenizer(compact_tokenizer(json.dumps(spec)))), spec)
        spec["model"]["vocab"]["X"] = 7
        with self.assertRaises(ValueError):
            compact_tokenizer(json.dumps(spec))
