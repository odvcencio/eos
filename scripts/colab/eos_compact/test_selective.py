"""Offline checks of selective reading and its Colab notebook."""

from pathlib import Path
import unittest

from make_selective import build
from selective import assess, interpret, passage_key, sample, target


class SelectiveTests(unittest.TestCase):
    def setUp(self):
        self.notes = [("first", "New York"), ("second", "London"), ("third", "Paris")]
        self.item = dict(
            question="Which city?",
            answer="NYC",
            aliases=["New York"],
            kind="open_nq",
            note_ids=[2, 0, 1],
            context="Q: third A: Paris\nQ: first A: New York\nQ: second A: London",
        )

    def test_targets(self):
        self.assertEqual(target(self.item)["answer"], "B")
        missing = dict(self.item, aliases=[])
        self.assertEqual(target(missing)["answer"], "?")
        self.assertEqual(target(missing)["tags"], ["verify"])
        self.assertIsNone(target(dict(missing, answer="...")))
        self.assertIsNone(target(dict(self.item, context="malformed")))
        self.assertEqual(passage_key("A\nB"), passage_key("b\n a "))

    def test_holdout(self):
        class Index:
            qa = self.notes

            def search(self, q, k, skip):
                return [(i, 1) for i in range(3) if i != skip]

        examples = sample(
            Index(), [dict(self.item, context="Q: second A: London\nQ: first A: New York")], 7
        )
        self.assertEqual(len(examples), 2)
        self.assertTrue(all(x["question"] != "third" and x["answer"] == "?" for x in examples))
        with self.assertRaises(ValueError):
            sample(Index(), [dict(self.item, question="second")], 7)

    def test_coverage(self):
        def reply(choice):
            return interpret(self.item, dict(answer=choice, active=[{"id": "verify"}]), self.notes)

        res = assess([self.item] * 4, list(map(reply, ["A", "B", "?", "AB"])), self.notes)
        self.assertEqual((res["precision"], res["coverage"], res["all_exact"]), (0.5, 0.5, 0.25))
        self.assertEqual((res["right"], res["wrong"], res["abstained"], res["invalid"]), (1, 1, 1, 1))
        self.assertIsNone(assess([self.item], [reply("?")], self.notes)["precision_ci95"])
        for broken in (
            dict(reply("A"), note_ids=[]),
            dict(reply("A"), answer="fake"),
            dict(reply("?"), choice="B"),
        ):
            with self.assertRaises(ValueError):
                assess([self.item], [broken], self.notes)

    def test_cells(self):
        doc = build(Path(__file__).resolve().parent)
        for cell in doc["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), cell["id"], "exec")
