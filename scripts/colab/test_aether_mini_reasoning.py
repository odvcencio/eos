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


if __name__ == "__main__":
    unittest.main()
