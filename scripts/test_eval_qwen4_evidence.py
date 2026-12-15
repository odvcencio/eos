import json
import unittest

from eval_qwen4_evidence import STYLES, make_case, score


class EvidenceTests(unittest.TestCase):
    def test_deterministic_paired_cases(self):
        for seed in (3107, 6043, 7919):
            cases = [make_case(seed, n, style) for n in (8, 900) for style in STYLES]
            oracle = cases[0]
            for case in cases:
                self.assertEqual(case["records"], oracle["records"])
                self.assertEqual(case["quantity"], oracle["quantity"])
                self.assertEqual(case, make_case(seed, case["lines"], case["style"]))
                for record_id in case["records"]:
                    self.assertEqual(case["prompt"].count(f"Record {record_id}:"), 1)
            self.assertNotIn("superseded baseline", oracle["prompt"])
            self.assertIn("superseded baseline", cases[1]["prompt"])
            self.assertEqual(cases[1]["prompt"].split("\n\n")[0],
                             cases[2]["prompt"].split("\n\n")[0])

    def test_arithmetic_and_evidence_are_independent(self):
        case = {"quantity": 80, "records": [1, 2, 3]}
        for qty, ids, correct_qty, correct_ids in [
            (80, [3, 1, 2], True, True),
            (80, [3, 8, 2], True, False),
            (79, [1, 2, 3], False, True),
            (80, [1, 2], True, False),
        ]:
            result = score(json.dumps(dict(quantity=qty, records=ids)), case)
            self.assertTrue(result["valid_json"])
            self.assertEqual(result["quantity_correct"], correct_qty)
            self.assertEqual(result["evidence_correct"], correct_ids)
            self.assertEqual(result["passed"], correct_qty and correct_ids)

    def test_strict_answers(self):
        case = {"quantity": 1, "records": [1, 2, 3]}
        for text in [
            '{"quantity":true,"records":[1,2,3]}',
            '{"quantity":1,"records":[true,2,3]}',
            '{"quantity":1,"records":[1,2,3.0]}',
            '{"quantity":1,"records":[1,2,2]}',
            '{"quantity":NaN,"records":[1,2,3]}',
            '{"quantity":0,"quantity":1,"records":[1,2,3]}',
            '{"quantity":1,"records":[1,2,3],"note":"x"}',
            json.dumps(case) + " trailing", "proof " + json.dumps(case),
        ]:
            self.assertFalse(score(text, case)["passed"], text)


    def test_staged_grounding(self):
        case = dict(style="staged", quantity=107, records=[111111, 222222, 333333],
                    prompt="""Record 111111: project Lark-3001 is assigned inventory code 12345.
Record 222222: inventory code 12345 has approved baseline quantity 100.
Record 333333: inventory code 12345 has approved additive adjustment +7.
Record 444444: inventory code 12346 has approved baseline quantity 100.
Record 555555: inventory code 12345 has rejected additive adjustment +7.
Record 666666: inventory code 12345 has superseded baseline quantity 100.""")
        value = dict(a_assignment_id=111111, b_code=12345, c_baseline_id=222222,
                     d_baseline=100, e_adjustment_id=333333, f_adjustment=7, quantity=107)
        self.assertTrue(score(json.dumps(value), case)["passed"])
        for edit in [dict(b_code=12346), dict(d_baseline=99, f_adjustment=8),
                     dict(c_baseline_id=444444), dict(e_adjustment_id=555555),
                     dict(c_baseline_id=666666), dict(a_assignment_id=222222)]:
            result = score(json.dumps(value | edit), case)
            self.assertTrue(result["quantity_correct"])
            self.assertFalse(result["grounded"])
            self.assertFalse(result["passed"])

    def test_linked_uses_only_keys(self):
        from eval_qwen4_evidence import retrieve_linked
        for seed in range(50):
            case = make_case(seed, 180, "linked-staged")
            rows = case["prompt"].split("\n\n")[0].splitlines()
            self.assertEqual(len(rows), 5)
            self.assertTrue(any("rejected" in row for row in rows))
            self.assertTrue(any("superseded" in row for row in rows))
            self.assertEqual(case["records"], make_case(seed, 180, "direct")["records"])
        line = "Record 1: project Lark is assigned inventory code 123."
        with self.assertRaises(ValueError):
            retrieve_linked([], "Lark")
        with self.assertRaises(ValueError):
            retrieve_linked([line, line], "Lark")


if __name__ == "__main__":
    unittest.main()
