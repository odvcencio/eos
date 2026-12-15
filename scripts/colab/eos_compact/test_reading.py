"""Small offline regression tests for the reading adapter curriculum."""

from collections import Counter
from itertools import islice
import random
import json
from pathlib import Path
import unittest

import recall
from records import structured
from reading_report import joint
from reading import HELD, PEOPLE, challenge, occurs, train_groups


class BindingTest(unittest.TestCase):
    def test_passage_shape(self):
        for p in (
            "Ola chose a red tie. Ivo chose a blue tie.",
            "Order 123 shipped today\rORDER 899 shipped today! A story ends.",
            "A B C D E F; a b c x y z",
        ):
            self.assertTrue(structured(p), p)
        for p in (
            "",
            "one sentence about records",
            "one one one? one one one.",
            "A B C D E F G; a b c x y z",
            "We signed the memo. The ship sailed for Chile.",
            "The cat slept. The cat jumped.",
            "Ola chose a red tie. Ivo chose a blue tie. Too much rain. More food please.",
            "order 123 shipped today\n" * 65,
        ):
            self.assertFalse(structured(p), p)

    def test_swaps(self):
        cases = challenge(random.Random(256))
        self.assertEqual(cases, challenge(random.Random(256)))
        count = Counter()
        for i in range(0, len(cases), 3):
            group = cases[i : i + 3]
            query, change, missing = group
            self.assertEqual(len({x["question"] for x in group}), 1)
            self.assertEqual(len({x["context"] for x in group}), 3)
            self.assertEqual(len({x["answer"] for x in group}), 3)
            (who,) = [n for n in PEOPLE if n in query["question"]]
            frame = HELD[i // 120][0]
            for x in [query, change]:
                self.assertIn(frame.format(who, x["answer"]), x["context"])
                self.assertEqual(occurs(x["context"], x["answer"]), 1)
            self.assertNotIn(who, missing["context"])
            self.assertEqual(missing["answer"], "unknown")
            # The two passages have the same answer inventory, in different assignments.
            self.assertEqual(sorted(query["context"].split()), sorted(change["context"].split()))
            for j, fact in enumerate(query["context"].split(". ")):
                if who in fact:
                    count[j] += 1
        self.assertEqual(count, Counter({i: 32 for i in range(5)}))

    def test_value_families(self):
        source = Path(__file__).with_name("reading_frames.json")
        data = json.loads(source.read_text())
        rng = random.Random(43)
        items = recall.test_cases(data["challenge"], rng)
        self.assertEqual(len(items), 720)
        self.assertEqual(
            joint(items, [1] * len(items)), {"n": 240, "both_assignments": 240, "all_three": 240}
        )
        self.assertEqual(joint(items, [1, 1, 0] * 240)["all_three"], 0)
        self.assertEqual(joint(items, [1, 0, 1] * 240)["both_assignments"], 0)
        with self.assertRaises(ValueError):
            joint(items[1:], [1] * 719)
        for item in items:
            if item["answer"] != "unknown":
                self.assertEqual(occurs(item["context"], item["answer"]), 1)
        held = {x["question"] for x in items}
        for x in islice(recall.examples(data["training"], rng), 500):
            self.assertNotIn(x["question"], held)
            if x["answer"] != "unknown":
                self.assertEqual(occurs(x["context"], x["answer"]), 1)
                self.assertFalse(occurs(x["question"], x["answer"]))

    def test_generated_training_groups(self):
        n = 0
        for batch in islice(train_groups(random.Random(38)), 500):
            self.assertEqual(len({x["answer"] for x in batch}), len(batch))
            self.assertEqual(len({x["question"] for x in batch}), 1)
            for case in batch:
                if case["answer"] != "unknown":
                    self.assertEqual(occurs(case["context"], case["answer"]), 1)
                    self.assertEqual(occurs(case["question"], case["answer"]), 0)
                else:
                    n += 1
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
