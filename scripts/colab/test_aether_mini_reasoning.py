import datetime as dt
import json
import re
import unittest

import aether_mini_posttrain as mini
import aether_mini_reasoning as reasoning


class ReasoningCurriculumTests(unittest.TestCase):
    def test_deterministic_jsonl_and_disjoint_transfer(self):
        first, groups = reasoning.splits()
        again, again_groups = reasoning.splits()
        self.assertEqual(first, again)
        self.assertEqual(groups, again_groups)
        records = [json.loads(line) for line in first.splitlines()]
        self.assertTrue(all(set(r) == {"prompt", "completion"} for r in records))
        train = {r["prompt"] for r in records}
        self.assertFalse(train & {r["prompt"] for rows in groups.values() for r in rows})
        self.assertEqual({k: len(v) for k, v in groups.items()},
                         dict(pilot=54, fresh=72, challenge=48, transfer=24))
        self.assertEqual(len(records), 8238)
        self.assertEqual(groups["pilot"], mini.dataset("test"))
        self.assertEqual(len(train), len(records))

    def test_labels_match_generated_calculations(self):
        for held, count in ((False, 600), (True, 4)):
            data = list(reasoning.curriculum(held))
            self.assertEqual(len(data), 6 * count)
            for row in data:
                question = row["messages"][-1]["content"]
                numbers = list(map(int, re.findall(r"\d+", question)))
                match row["task"]:
                    case "arithmetic":
                        a, b, c = numbers
                        value = (a + b) * c
                    case "remaining":
                        a, b, c = numbers
                        value = a * b - c
                        self.assertGreater(value, 0)
                    case "clock":
                        if held:
                            hour, minute, add = numbers
                        else:
                            add, hour, minute = numbers
                        h, m = divmod((hour * 60 + minute + add) % 1440, 60)
                        value = f"{h:02}:{m:02}"
                    case "calendar":
                        day = dt.date.fromisoformat(re.search(r"\d{4}-\d{2}-\d{2}", question)[0])
                        if held:
                            days = int(re.search(r"[+-]\d+ calendar", question)[0].split()[0])
                        else:
                            days = numbers[0] * (-1 if "before" in question else 1)
                        value = day + dt.timedelta(days=days)
                    case "trace":
                        seq = json.loads(re.search(r"\[[0-9, ]+\]", question)[0])
                        value = seq[-1] + seq[int(re.search(r"\[([01])\]", question)[1])]
                    case "modulo":
                        a, b, c = numbers
                        value = (a + b) % c
                    case _:
                        self.fail("unexpected task")
                self.assertEqual(row["answer"], str(value))
                self.assertIn("assistant\n", row["prompt"])

    def test_worked_epoch_preserves_all_existing_evaluations(self):
        data, groups = reasoning.worked_splits()
        self.assertEqual((data, groups), reasoning.worked_splits())
        self.assertEqual(list(groups), ["fresh", "pilot", "challenge", "transfer", "worked"])
        self.assertEqual(len(groups["worked"]), 24)
        self.assertEqual({k: groups[k] for k in list(groups)[:-1]}, reasoning.splits()[1])
        records = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(records), 96)
        train = {r["prompt"]: r["completion"] for r in records}
        self.assertEqual(len(train), len(records))
        self.assertTrue(all(s.endswith(mini.STOP) for s in train.values()))
        self.assertTrue(train.keys().isdisjoint(r["prompt"] for g in groups.values() for r in g))
        for row in reasoning.worked_examples():
            self.assertEqual(train.pop(row["prompt"]), row["answer"] + mini.STOP)
        self.assertEqual(len(train), 24)

    def test_worked_labels_and_answer_turns(self):
        for held in (False, True):
            earlier = {}
            extractions = 0
            for row in reasoning.worked_examples(held):
                turns = row["messages"]
                if row["task"] == "extract_result":
                    extractions += 1
                    self.assertEqual([t["role"] for t in turns], ["user", "assistant", "user"])
                    self.assertEqual((turns[1]["content"], row["answer"]), earlier[turns[0]["content"]])
                    continue
                question = turns[0]["content"]
                a, b, c = map(int, re.findall(r"\d+", question))
                self.assertTrue(all(n in (range(42, 60) if held else range(5, 26)) for n in (a, b, c)))
                if question.startswith("Subtract"):
                    c, a, b = a, b, c
                if row["task"] == "sum_product":
                    answer = (a + b) * c
                    want = f"{a} + {b} = {a+b}, {a+b} * {c} = {answer}"
                else:
                    answer = a * b - c
                    want = f"{a} * {b} = {a*b}, {a*b} - {c} = {answer}"
                self.assertEqual(row["answer"], want)
                earlier[question] = (want, str(answer))
            self.assertEqual((len(earlier), extractions), (24, 0) if held else (48, 24))

    def test_followup_uses_generated_history_and_charges_both_turns(self):
        _, groups = reasoning.worked_splits()
        first = [
            dict(index=i, task=row["task"], output=f"response {i}", finish_reason="stop", seconds=1, tokens=3)
            for i, row in enumerate(r for rows in groups.values() for r in rows)
        ]
        cases, indices = reasoning.followup_cases(groups, first)
        self.assertEqual(len(cases), 50)
        for case, j in zip(cases, indices, strict=True):
            self.assertEqual(case["messages"][-2], dict(role="assistant", content=first[j]["output"]))
        self.assertEqual(cases[-1]["answer"], groups["worked"][-1]["answer"].split()[-1])
        replies = [
            dict(index=i, task=row["task"], output=row["answer"], finish_reason="stop", seconds=2, tokens=4)
            for i, row in enumerate(cases)
        ]
        first[indices[-1]]["finish_reason"] = "length"
        replies[-2]["finish_reason"] = "length"
        replies[-3]["output"] += "."
        scores = reasoning.score_followup(groups, first, replies)
        self.assertEqual({k: v["total"] for k, v in scores.items()},
                         dict(fresh=12, challenge=6, transfer=8, worked=24))
        self.assertEqual(scores["worked"], dict(total=24, correct=21, incomplete=2, tokens=168, seconds=72))
        with self.assertRaises(ValueError):
            reasoning.score_followup(groups, first, replies[:-1])
        with self.assertRaises(ValueError):
            reasoning.followup_cases(groups, first[::-1])


if __name__ == "__main__":
    unittest.main()
