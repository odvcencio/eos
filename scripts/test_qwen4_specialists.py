import json
import unittest

import eval_qwen4_evidence as ev
from qwen4_specialists import checked_sum

STAGED_FIELDS = ev.STAGED_FIELDS


def make_prompt(records, project="Lark-1234"):
    question = (
        f"What is project {project}'s final approved quantity? Add the approved baseline "
        "and approved adjustment for the assigned code. Ignore superseded and rejected records. "
        "First extract the evidence, in order, before adding: a_assignment_id is the project "
        "assignment record, b_code is its exact inventory code, c_baseline_id and d_baseline "
        "are the approved-baseline record and quantity for that code, and e_adjustment_id and "
        "f_adjustment are the approved-adjustment record and quantity for that code. "
        "quantity, emitted last, must equal d_baseline + f_adjustment. "
        "Return only JSON with integer fields a_assignment_id, b_code, c_baseline_id, "
        "d_baseline, e_adjustment_id, f_adjustment, quantity. No prose."
    )
    return "\n".join([*records, question])


BASE_RECORDS = [
    "Record 100001: project Lark-1234 is assigned inventory code 12345.",
    "Record 100002: inventory code 12345 has approved baseline quantity 100.",
    "Record 100003: inventory code 12345 has approved additive adjustment +7.",
    "Record 100004: project Lark-9999 is assigned inventory code 54321.",
    "Record 100005: inventory code 54321 has approved baseline quantity 900.",
    "Record 100006: inventory code 54321 has approved additive adjustment +90.",
    "Record 100007: inventory code 12346 has approved baseline quantity 113.",
    "Record 100008: inventory code 12346 has approved additive adjustment +14.",
    "Record 100009: inventory code 12345 has superseded baseline quantity 132.",
    "Record 100010: inventory code 12345 has rejected additive adjustment +15.",
]

CORRECT = {
    "a_assignment_id": 100001,
    "b_code": 12345,
    "c_baseline_id": 100002,
    "d_baseline": 100,
    "e_adjustment_id": 100003,
    "f_adjustment": 7,
    "quantity": 107,
}

OTHER_PROJECT = {
    "a_assignment_id": 100004,
    "b_code": 54321,
    "c_baseline_id": 100005,
    "d_baseline": 900,
    "e_adjustment_id": 100006,
    "f_adjustment": 90,
    "quantity": 990,
}


def content_for(**overrides):
    return json.dumps({**CORRECT, **overrides})


class CheckedSumTest(unittest.TestCase):
    def setUp(self):
        self.prompt = make_prompt(BASE_RECORDS)

    def test_returns_json_str_and_corrects_arithmetic_from_source(self):
        result = checked_sum(self.prompt, content_for(quantity=999))

        self.assertIsInstance(result, str)
        parsed = json.loads(result)
        self.assertEqual(parsed, CORRECT)
        for field in STAGED_FIELDS:
            self.assertIs(type(parsed[field]), int, field)

    def test_verified_extraction_with_correct_sum_is_unchanged(self):
        parsed = json.loads(checked_sum(self.prompt, content_for()))
        self.assertEqual(parsed, CORRECT)

    def test_wrong_project_extraction_raises(self):
        with self.assertRaises(ValueError):
            checked_sum(self.prompt, json.dumps(OTHER_PROJECT))

    def test_wrong_project_assignment_id_raises(self):
        with self.assertRaises(ValueError):
            checked_sum(self.prompt, content_for(
                a_assignment_id=OTHER_PROJECT["a_assignment_id"],
            ))

    def test_wrong_ids_raise(self):
        wrong_ids = {
            "a_assignment_id": 999999,
            "b_code": 12346,  # nearby inventory code
            "c_baseline_id": 100007,  # baseline record for nearby code
            "e_adjustment_id": 100008,  # adjustment record for nearby code
        }
        for field, bad_value in wrong_ids.items():
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    checked_sum(self.prompt, content_for(**{field: bad_value}))

    def test_swapped_baseline_and_adjustment_ids_raise(self):
        with self.assertRaises(ValueError):
            checked_sum(self.prompt, content_for(
                c_baseline_id=CORRECT["e_adjustment_id"],
                e_adjustment_id=CORRECT["c_baseline_id"],
                d_baseline=CORRECT["f_adjustment"],
                f_adjustment=CORRECT["d_baseline"],
            ))

    def test_values_from_superseded_or_rejected_records_raise(self):
        cases = {
            "superseded_baseline": {"c_baseline_id": 100009, "d_baseline": 132},
            "rejected_adjustment": {"e_adjustment_id": 100010, "f_adjustment": 15},
            "nearby_code_values": {
                "c_baseline_id": 100007,
                "d_baseline": 113,
                "e_adjustment_id": 100008,
                "f_adjustment": 14,
            },
        }
        for name, overrides in cases.items():
            with self.subTest(case=name):
                with self.assertRaises(ValueError):
                    checked_sum(self.prompt, content_for(**overrides))

    def test_duplicate_evidence_ids_in_extraction_raise(self):
        with self.assertRaises(ValueError):
            checked_sum(self.prompt, content_for(
                e_adjustment_id=CORRECT["c_baseline_id"],
            ))

    def test_duplicate_source_record_raises(self):
        duplicated = [*BASE_RECORDS, BASE_RECORDS[1]]
        with self.assertRaises(ValueError):
            checked_sum(make_prompt(duplicated), content_for())

    def test_duplicate_assignment_record_raises(self):
        duplicated = [BASE_RECORDS[0], *BASE_RECORDS]
        with self.assertRaises(ValueError):
            checked_sum(make_prompt(duplicated), content_for())

    def test_bool_values_raise_for_every_field(self):
        for field in STAGED_FIELDS:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    checked_sum(self.prompt, content_for(**{field: True}))

    def test_bool_quantity_is_not_treated_as_integer_one(self):
        with self.assertRaises(ValueError):
            checked_sum(self.prompt, content_for(quantity=False))


if __name__ == "__main__":
    unittest.main()
