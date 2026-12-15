import json
import unittest

import eval_qwen4_evidence as ev
import eval_qwen4_holdout as h
import eval_qwen4_transfer as transfer
import eval_qwen4_shared_archive as shared
import qwen4_specialists as s


class HoldoutTests(unittest.TestCase):
    def test_disjoint_frozen_cases(self):
        rows = list(h.manifest())
        self.assertEqual(len(rows), 280)
        self.assertEqual(len({row["prompt_sha256"] for row in rows}), 280)
        self.assertEqual(len({row["seed"] for row in rows}), 280)
        self.assertEqual(rows, list(h.manifest()))
        self.assertEqual(sum(r["split"] == "test" for r in rows), 200)

    def test_split_substitution_and_truncation(self):
        with self.assertRaises(ValueError):
            list(h.verified_pairs([next(r for r in h.manifest() if r["split"] == "test")]))
        with self.assertRaises(ValueError):
            h.summarize([])
        with self.assertRaises(ValueError):
            list(h.verified_calls([dict(text="unknown", split="test")]))

    def test_missing_or_false_supervision(self):
        rows = [dict(r, passed=True, finish_reason="stop", content="{}")
                for r in h.manifest() if r["split"] == "train"]
        self.assertEqual(list(h.verified_pairs(rows)), [])
        with self.assertRaises(ValueError):
            s.fit_evidence(h.verified_pairs(rows))
        with self.assertRaises(ValueError):
            s.fit_tools([("Track 10001", "track_shipment")])

    def test_archive_no_cross_project_matches(self):
        archive, cases = shared.build_archive(filler_count=10)
        self.assertEqual(len(archive), 1410)
        self.assertEqual(len({line.split()[1] for line in archive}), len(archive))
        self.assertTrue({r["seed"] for r in h.manifest()}.isdisjoint(c["seed"] for c in cases))
        for c in cases:
            linked = ev.retrieve_linked(archive, c["project"])
            self.assertEqual(len(linked), 5)
            self.assertTrue(set(c["records"]) <= {int(line.split()[1][:-1]) for line in linked})

    def test_tools_verify_exact_arguments(self):
        name = "get_weather"
        fn = dict(name=name, arguments='{"id":1}')
        call = dict(type="function", function=fn)
        choice = dict(finish_reason="tool_calls", message=dict(tool_calls=[call]))
        self.assertTrue(h.verified_tool(choice, name, 1))
        for arg in ['{"id":true}', '{"id":1,"id":1}', '{"id":1.0}', '{"id":1,"x":1}', '{}']:
            fn["arguments"] = arg
            self.assertFalse(h.verified_tool(choice, name, 1))
        fn["arguments"] = '{"id":1}'
        self.assertFalse(h.verified_tool(choice, "track_shipment", 1))
        choice["message"]["tool_calls"].append(call)
        self.assertFalse(h.verified_tool(choice, name, 1))

    def test_roundtrip(self):
        lines = ["A hire 341", "A release 342", "B hire 111", "B release 998"]
        weights = s.fit_evidence([(lines, {lines[0], lines[2]})])
        prompt = "project\nC release 839\nC hire 123\nD hire 963\nD release 1\n\nquestion"
        ranked = s.select_evidence(prompt, json.loads(json.dumps(weights)))
        self.assertEqual(ranked, "project\nC hire 123\nD hire 963\n\nquestion")
        tools = s.fit_tools((text, name) for text, name, _ in h.tool_cases("train"))
        for text, name, _ in h.tool_cases("train"):
            self.assertEqual(s.select_tool(text, json.loads(json.dumps(tools))), name)


EXAMPLES = [
    ("Fetch the current weather for a station ID", "get_weather"),
    ("Get weather for station 42", "get_weather"),
    ("What is the weather at this station?", "get_weather"),
    ("Check stock for an inventory item ID", "lookup_inventory"),
    ("Check inventory stock for item 123", "lookup_inventory"),
    ("Is this inventory item in stock?", "lookup_inventory"),
    ("Track a shipment by parcel ID", "track_shipment"),
    ("Track parcel shipment status", "track_shipment"),
    ("Where is my shipment parcel?", "track_shipment"),
]


class SelectToolIfConfidentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = s.fit_tools(EXAMPLES)

    def test_confident_weather_request_selects_get_weather(self):
        self.assertEqual(
            s.select_tool_if_confident(
                "Fetch the current weather for a station ID",
                self.weights,
            ),
            "get_weather",
        )

    def test_confident_inventory_request_selects_lookup_inventory(self):
        self.assertEqual(
            s.select_tool_if_confident(
                "Check stock for an inventory item ID",
                self.weights,
            ),
            "lookup_inventory",
        )

    def test_confident_shipment_request_selects_track_shipment(self):
        self.assertEqual(
            s.select_tool_if_confident(
                "Track a shipment by parcel ID",
                self.weights,
            ),
            "track_shipment",
        )

    def test_low_confidence_request_abstains(self):
        # Semantically/evaluatively ambiguous or out-of-domain text should
        # not reach the 0.9 confidence threshold.
        self.assertIsNone(
            s.select_tool_if_confident(
                "Tell me something interesting",
                self.weights,
            )
        )

    def test_strong_score_requires_lexical_agreement(self):
        unrelated = "blorp zanzibar quux"
        weights = {name: {} for name in s.TOOLS}
        weights["get_weather"] = {str(k): 100 for k in s._features(unrelated)}
        self.assertIsNone(s.select_tool_if_confident(unrelated, weights))

    def test_transfer_templates_are_fresh(self):
        def templates(xs):
            return {text.replace(str(i), "{}") for text, _, i in xs}
        held_out = templates(transfer.transfer_cases())
        self.assertEqual(len(held_out), 30)
        for split in ("train", "test"):
            self.assertTrue(held_out.isdisjoint(templates(h.tool_cases(split))))


if __name__ == "__main__":
    unittest.main()
