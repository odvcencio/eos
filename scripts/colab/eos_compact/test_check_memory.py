"""Memory replay must keep each response and sample reproducible."""

import copy
import unittest

from check_memory import ids_for, prove


def make_outputs(n=50, tokens=None):
    tokens = tokens or (lambda i: i)
    return {str(i): {"prompt_tokens": tokens(i)} for i in range(n)}


class IdsForTests(unittest.TestCase):
    def test_longest_eight_first_then_reproducible_sample(self):
        outputs = make_outputs(50)
        ids = ids_for(outputs, seed=7)

        self.assertEqual(ids[:8], list(range(49, 41, -1)))
        self.assertEqual(len(ids), 48)
        self.assertEqual(len(set(ids)), 48)
        self.assertTrue(set(ids[8:]).issubset(set(range(42))))
        self.assertEqual(ids, ids_for(outputs, seed=7))

    def test_ties_broken_by_smallest_index(self):
        outputs = make_outputs(48, tokens=lambda i: 10)
        self.assertEqual(ids_for(outputs, seed=1)[:8], list(range(8)))

    def test_rejects_gaps_and_too_few_rows(self):
        with self.assertRaises(ValueError):
            ids_for(make_outputs(47), seed=1)

        gapped = make_outputs(48)
        gapped["48"] = gapped.pop("47")  # 48 rows, missing index 47
        with self.assertRaises(ValueError):
            ids_for(gapped, seed=1)


def make_pair(n=3):
    def row(i, elapsed_ms):
        return {
            "answer": f"answer-{i}",
            "active": [{"id": "geography", "weight": 1.0}],
            "stop_reason": "stop",
            "prompt_tokens": 10 + i,
            "generated_tokens": 3 + i,
            "elapsed_ms": elapsed_ms,
        }

    replies = [row(i, 100 + i) for i in range(n)]
    expected = [row(i, 999) for i in range(n)]  # latency may differ
    return replies, expected


class ProveTests(unittest.TestCase):
    def test_prove_allows_latency_difference(self):
        replies, expected = make_pair()
        result = prove(replies, expected)

        self.assertEqual(result["n"], 3)
        self.assertEqual(result["max_prompt_tokens"], 12)
        self.assertRegex(result["sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(result, prove(replies, expected))

    def test_rejects_empty_and_length_mismatch(self):
        with self.assertRaises(ValueError):
            prove([], [])
        replies, expected = make_pair(2)
        with self.assertRaises(ValueError):
            prove(replies, expected[:1])

    def test_rejects_changed_predictions_or_counts(self):
        replies, expected = make_pair()
        changes = [
            ("answer", "other"),
            ("active", [{"id": "geography", "weight": 0.25}]),
            ("stop_reason", "length"),
            ("prompt_tokens", replies[0]["prompt_tokens"] + 1),
            ("generated_tokens", replies[0]["generated_tokens"] + 1),
        ]
        for field, value in changes:
            with self.subTest(field=field):
                changed = copy.deepcopy(replies)
                changed[0][field] = value
                with self.assertRaises(ValueError):
                    prove(changed, expected)


if __name__ == "__main__":
    unittest.main()
