import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import eval_qwen4_native as native
import eval_qwen4_holdout as holdout
import eval_qwen4_evidence as ev
import prepare_qwen4_trajectories as prep


class NativeEvidenceTests(unittest.TestCase):
    def test_new_robustness_archive(self):
        _, cases, frozen = native.dataset("native-robust-v1")
        _, test, original = native.dataset("native-test-v1")
        self.assertNotEqual(frozen["archive_sha256"], original["archive_sha256"])
        self.assertTrue({c["seed"] for c in cases}.isdisjoint(c["seed"] for c in test))
        self.assertEqual(len(cases), 200)
        for i, case in enumerate(cases):
            suffix = case["question"].partition(" Ignore unrelated support ticket IDs ")[2]
            self.assertEqual(len(suffix.rstrip(".").split(", ")) if suffix else 0, i % 4)

    def test_transfer_only_changes_question(self):
        dev, cases, _ = native.dataset("native-dev-v1")
        a, short, _ = native.dataset("native-rephrase-v1")
        b, extra, _ = native.dataset("native-ticket-v1")
        self.assertEqual(a, dev)
        self.assertEqual(b, dev)
        self.assertEqual(len(short), 24)
        for original, first, second in zip(cases[24:48], short, extra, strict=True):
            self.assertEqual(original["seed"], first["seed"])
            self.assertEqual(original["project"], first["project"])
            self.assertIn(first["project"], first["question"])
            self.assertNotEqual(original["question"], first["question"])
            self.assertTrue(second["question"].startswith(first["question"]))
            self.assertEqual(first, dict(second, question=first["question"]))

    def test_fresh_archive_and_exact_prompt(self):
        archive, cases, manifest = native.dataset("native-test-v1")
        _, dev, _ = native.dataset("native-dev-v1")
        self.assertEqual(len(cases), 200)
        self.assertEqual(manifest, native.dataset("native-test-v1")[2])
        seeds = {r["seed"] for r in cases}
        self.assertTrue(seeds.isdisjoint(r["seed"] for r in dev))
        self.assertTrue(seeds.isdisjoint(r["seed"] for r in holdout.manifest()))
        self.assertEqual(len(archive.splitlines()), 16600)
        case = cases[0]
        prompt = archive + "\n\n" + case["question"]
        self.assertEqual(native.trial_case(archive, case)["prompt"], prompt)
        self.assertNotIn("Retrieved records:", prompt)
        row = dict(case_index=0, seed=case["seed"], constrained=True,
                   prompt_sha256=native.digest(prompt), error="request failed")
        self.assertEqual(native.rescore(archive, [case], [row])["passed"], 0)
        for change in [dict(selected=True), dict(seed=-1),
                       dict(prompt_sha256=native.digest(prompt + "hint"))]:
            with self.assertRaises(ValueError):
                native.rescore(archive, [case], [row | change])
        with self.assertRaises(ValueError):
            native.rescore(archive, [case], [])

    def test_training_rejects_bad_provenance_and_wrong_answers(self):
        case = next(holdout.cases("train"))
        source = case["prompt"].split("\n\n")[0].splitlines()
        facts = {int(line.split()[1][:-1]): int(line.split()[-1][:-1]) for line in source}
        a, b, c = case["records"]
        values = [a, facts[a], b, facts[b], c, facts[c], case["quantity"]]
        row = dict(seed=case["seed"], split="train", passed=True, finish_reason="stop",
                   content=json.dumps(dict(zip(ev.STAGED_FIELDS, values))),
                   prompt_sha256=native.digest(case["prompt"]))
        with tempfile.TemporaryDirectory() as temp, mock.patch.object(
                holdout, "cases", return_value=[case]):
            path = Path(temp) / "train.jsonl"
            path.write_text(json.dumps(row))
            facts, example = next(prep.verified_trajectories(path))
            self.assertEqual(len(facts), 7)
            self.assertEqual(example["sources"], [a, a, b, b, c, c, 0])
            for change in [dict(split="test"), dict(prompt_sha256="forged"), dict(content="{}"),
                           dict(finish_reason="length"), dict(seed=case["seed"] + 1)]:
                path.write_text(json.dumps(row | change))
                with self.assertRaises(ValueError):
                    list(prep.verified_trajectories(path))

    def test_pairing_checks_real_answers_and_cache(self):
        archive, cases, _ = native.dataset("native-dev-v1")
        cases = cases[:3]
        rows = [dict(case_index=i, seed=c["seed"], constrained=True, model="qwen4",
                     prompt_sha256=native.digest(native.trial_case(archive, c)["prompt"]),
                     style="staged", finish_reason="stop", usage=dict(prompt_tokens=507000),
                     cached=506880 if i else 0, elapsed_s=1+i, max_tokens=256,
                     passed=True, content="{}") for i, c in enumerate(cases)]
        report = native.audit_arms(archive, cases, dict(base=rows, same=rows))
        self.assertEqual(report["arms"]["same"]["passed"], 0)
        self.assertEqual(report["paired_vs_baseline"]["same"]["ties"], 3)
        for change in [dict(cached=1024), dict(model="wrong"), dict(style="linked-staged"),
                       dict(usage=dict(prompt_tokens=510000)), dict(error="failed")]:
            bad = rows[:-1] + [rows[-1] | change]
            with self.assertRaises(ValueError):
                native.audit_arms(archive, cases, dict(base=rows, changed=bad))
