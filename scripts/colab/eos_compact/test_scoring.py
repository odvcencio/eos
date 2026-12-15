"""Offline unit tests for the public scoring protocol. No ML dependencies."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_gates import rows
from evaluate_lm import exact, modes, paired_delta, reference_present, score, summary


class Scores(unittest.TestCase):
    def test_unicode_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "answers.jsonl"
            items = [{"question": "ñ\u0085a\u2028b\u2029c"}, {"answer": "🌱"}]
            file.write_bytes("\r\n".join(json.dumps(r, ensure_ascii=False) for r in items).encode())
            self.assertEqual(rows(file), items)
            file.write_bytes(b'{"ok":1}\n{"unfinished":')
            with self.assertRaises(json.JSONDecodeError):
                rows(file)

    def test_mixed_documents(self):
        example = {
            "kind": "classification_pair",
            "answer": "negative | business",
            "aliases": [],
            "tags": ["news", "review"],
        }
        for pred, valid, correct in [
            ("negative | Business.", 1, 1),
            ("positive | business", 1, 0),
            ("business | negative", 0, 0),
            ("negative", 0, 0),
        ]:
            stats = summary([example], {0: {"answer": pred}})["classification_pair"]
            self.assertEqual((stats["valid_label"], stats["exact"]), (valid, correct))

    def test_closed_answers(self):
        item = {"kind": "trivia", "answer": "the United States", "aliases": ["USA", "U.S."]}
        for answer in ["U.S.", "USA", "United States!"]:
            self.assertEqual(score(item, answer)["exact"], 1)
        for actual, gold in [("2", "-2"), ("1.23", "123"), ("", "A"), ("an", "The")]:
            self.assertFalse(exact(actual, gold, "open_nq"))

    def test_mentions(self):
        self.assertTrue(reference_present("Washington, D.C.", "Washington D.C.", "capital"))
        self.assertTrue(reference_present("The answer is TUNIS.", "Tunis", "capital"))
        for actual, gold in [("12", "1"), ("-1", "1"), ("1.3", "1"), ("Ca", "C"), ("Tunisia", "Tunis")]:
            self.assertFalse(reference_present(actual, gold, "single"))
        self.assertTrue(reference_present("Answers are Ｏ and 8.", "O | 8", "mix"))
        self.assertFalse(reference_present("8 then O", "O | 8", "mix"))
        self.assertFalse(reference_present("O", "O | O", "mix"))
        self.assertTrue(reference_present("O then O", "O | O", "mix"))

    def test_exact_order_and_aliases(self):
        self.assertTrue(exact(" A | B. ", "A|B", "mix"))
        self.assertFalse(exact("A then B", "A|B", "mix"))
        self.assertFalse(exact("B | A", "A|B", "mix"))
        item = {"answer": "Sodium", "kind": "element", "aliases": ["Na"], "tags": ["elements"]}
        self.assertTrue(score(item, "na")["exact"])
        r = summary([item], {0: {"answer": "It is not Na", "active": [{"id": "elements"}]}})
        self.assertEqual(r["elements"]["selection_correct"], 1)
        self.assertEqual(r["elements"]["reference_present"], 1)
        self.assertEqual(r["elements"]["exact"], 0)

    def test_paired_coverage(self):
        item = {"answer": "3", "kind": "minimum", "aliases": [], "tags": ["ordering"]}
        self.assertEqual(dict(modes(item, True))["wrong"], "geography")
        before, after = {0: {"answer": "2"}}, {0: {"answer": "3"}}
        self.assertEqual(paired_delta([item], before, after)["ordering"]["ci95"], [1.0, 1.0])
        for ref, trial in [({}, {}), (before, {}), (before, {1: {"answer": "3"}})]:
            with self.assertRaises(ValueError):
                paired_delta([item], ref, trial)


if __name__ == "__main__":
    unittest.main()
