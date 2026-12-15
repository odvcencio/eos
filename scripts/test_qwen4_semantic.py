import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import eval_qwen4_semantic as evaluate
import qwen4_semantic_data as data
from calibrate_qwen4_semantic import calibrate
from train_qwen4_semantic import contrastive, load_teacher_traces, validate_row


class SemanticEvaluationTests(unittest.TestCase):
    def test_incomplete_output_is_one_failed_attempt(self):
        headers = {"X-Eos-Prompt-Tokens": "506357", "X-Eos-Cached-Prompt-Tokens": "505856",
                   "X-Eos-Completion-Tokens": "192"}
        message = b'{"error":{"message":"incomplete constrained output, increase max_tokens"}}'
        error = HTTPError("http://localhost", 422, "incomplete", headers, io.BytesIO(message))
        with patch.object(evaluate.OPENER, "open", side_effect=error) as request:
            row = evaluate.trial("http://localhost", "archive", dict(seed="x", question="which?"))
            request.assert_called_once()
        self.assertEqual(row["finish_reason"], "incomplete")
        self.assertEqual(row["usage"]["prompt_tokens"] - row["cached"], 501)
        self.assertEqual(row["content"], "")
        self.assertNotIn("error", row)

    def test_disjoint_splits_and_formats(self):
        used = set()
        styles = set()
        refs = set()
        for split, total in data.COUNTS.items():
            sample = data.build(split, 5)
            self.assertEqual(len(sample["examples"]), total)
            identities = {v for group in data.identities(split) for v in group}
            self.assertTrue(identities.isdisjoint(used))
            used.update(identities)
            layouts = {e["style"] for e in sample["examples"]}
            ids = {r.ref for r in data.make_rows(split)}
            if split == "replication":
                self.assertEqual(layouts, set(data.STYLES["test"]))
                self.assertTrue(ids.isdisjoint(refs))
            else:
                self.assertTrue(layouts.isdisjoint(styles))
            refs.update(ids)
            styles.update(layouts)
            for case in sample["examples"]:
                answer = json.loads(case["answer"])
                for label, line in zip(data.FIELDS, case["sources"], strict=True):
                    self.assertIn(answer[label], sample["archive"].splitlines()[line - 1])

    def test_can_only_use_verified_sources(self):
        sample = data.build("train", 4)
        lines = sample["archive"].splitlines()
        case = sample["examples"][0]
        removed = lines.pop(case["sources"][0] - 1)
        project = data.parse(removed).left
        with self.assertRaisesRegex(ValueError, "missing"):
            data.verified_chain(data.index_archive(lines), project)
        alternate = data.parse(removed)._replace(ref="XY-123", right="other.method")
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            data.index_archive(lines + [removed, data.render(alternate, "reverse")])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            data.index_archive(lines + [removed, removed])

    def test_request_is_full_archive_without_labels(self):
        sample = data.build("dev", 5)
        case = sample["examples"][0]
        prompt = sample["archive"] + "\n\n" + case["question"]
        msg = evaluate.payload(prompt)
        self.assertEqual(msg["messages"], [{"role": "user", "content": prompt}])
        self.assertNotIn("sources", msg)
        self.assertNotIn("answer", msg)
        self.assertEqual(msg["response_format"], data.FORMAT)
        self.assertTrue(all(evaluate.score(case["answer"], case)))
        obj = json.loads(case["answer"])
        for value in [dict(obj, extra="x"), dict(obj, c_ownership=1), dict(obj, f_date="wrong")]:
            self.assertFalse(all(evaluate.score(json.dumps(value), case)))
        duplicate = case["answer"][:-1] + ',"f_date":"wrong"}'
        self.assertFalse(any(evaluate.score(duplicate, case)))

    def test_frozen_inputs_and_rescore(self):
        sample = data.build("dev", 5)
        meta = data.manifest("dev", 5, sample)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"manifest.json"
            path.write_text(json.dumps(meta))
            self.assertEqual(data.frozen(path)[1], sample)
            path.write_text(json.dumps(meta | {"filler_count": 7}))
            with self.assertRaises(ValueError):
                data.frozen(path)
        rows = []
        for case in sample["examples"]:
            prompt = sample["archive"] + "\n\n" + case["question"]
            rows.append(dict(seed=case["seed"], prompt_sha256=data.digest(prompt),
                             request_sha256=data.digest(json.dumps(evaluate.payload(prompt))),
                             content=case["answer"], usage=dict(prompt_tokens=502000),
                             finish_reason="stop", elapsed_s=2))
        score, _ = evaluate.rescore(sample, rows)
        self.assertEqual(score["passed"], len(rows))
        rows[0]["finish_reason"] = "length"
        self.assertEqual(evaluate.rescore(sample, rows)[0]["passed"], len(rows)-1)
        for change in (dict(seed="changed"), dict(request_sha256="hints"),
                       dict(usage=dict(prompt_tokens=2000))):
            with self.assertRaises(ValueError):
                evaluate.rescore(sample, [rows[0] | change] + rows[1:])


class SemanticSupervisionTests(unittest.TestCase):
    def test_calibration_keeps_span_order_and_rejects_ambiguous_controls(self):
        adapter = dict(version=2, revision="abc", hidden=2, query=[],
                       keys=["kind/title", "kind/date", "link/q"], w=[[-4, 2], [-5, 7], [5, 0]])
        row = dict(hidden=[2, 0], revision="abc", positive=0,
                   groups=[dict(keys=["kind/title", "link/q"], count=1),
                           dict(keys=["kind/date"], count=2)])
        updated, report = calibrate(adapter, [row])
        self.assertGreater(report["coefficient"], 0)
        self.assertEqual(updated["w"][2], adapter["w"][2])
        self.assertEqual(updated["w"][0][1], 2)
        self.assertAlmostEqual(updated["w"][0][0] - updated["w"][1][0], 1)
        self.assertEqual(adapter["w"][0][0], -4)
        with self.assertRaisesRegex(ValueError, "cannot separate"):
            calibrate(dict(adapter, w=[[-4, 2], [-5, 7], [0, 0]]), [row])
        for bad in (dict(row, revision="other"), dict(row, hidden=[0, 0]),
                    dict(row, groups=[dict(keys=["kind/unseen"], count=1)])):
            with self.assertRaises(ValueError):
                calibrate(adapter, [bad])

    def test_calibration_rejects_holdout_before_reading_trace(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"meta.json"
            for split in ("test", "replication", "train"):
                path.write_text(json.dumps(data.manifest(split, 1, data.build(split, 1))))
                with self.assertRaisesRegex(ValueError, "expected dev split"):
                    load_teacher_traces(path, Path(d)/"missing.jsonl", calibration=True)

    def test_no_link_counterfactuals_do_not_corrupt_labels(self):
        row = dict(positive=0, hidden=[1.] * 2048, prompt_tokens=503000,
                   groups=[dict(keys=["kind/title", "link/p1", "self/q"], count=1)])
        validate_row(row)
        source, abstain = list(contrastive([row]))
        self.assertEqual(source["positive"], 0)
        self.assertEqual(source["groups"][0]["keys"], ["kind/title", "link/p1", "self/q"])
        self.assertEqual(abstain["positive"], -1)
        self.assertEqual(abstain["groups"][0]["keys"], ["kind/title"])
        for invalid in (abstain, dict(row, groups=[dict(keys=["link/p1"], count=2)]),
                        dict(row, hidden=[float("nan")] * 2048), dict(row, positive=1)):
            with self.assertRaises(ValueError):
                validate_row(invalid)


if __name__ == "__main__":
    unittest.main()
