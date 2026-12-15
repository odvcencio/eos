"""Offline format and scoring checks. No server, model, network or optimizer."""
import json
import unittest

import aether_max_evidence as run
from qwen4_semantic_data import FIELDS, digest, index_archive, identities, parse, verified_chain
from train_qwen4_semantic import validate_row


class EvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = run.dataset("train")
        cls.test = run.dataset("test")

    def test_disjoint_reproducible_archives(self):
        sets = []
        for split, archive, count in [("train", self.train, 32), ("test", self.test, 24)]:
            self.assertEqual(run.dataset(split), archive)
            lines = archive["archive"].splitlines()
            self.assertEqual(len(lines), count * 6)
            index = index_archive(lines)
            self.assertEqual(len(index), count * 3)
            cases = archive["examples"]
            self.assertEqual(len(cases), count)
            for (project, _, _), case in zip(identities(split)[:count], cases, strict=True):
                self.assertEqual(verified_chain(index, project), (case["answer"], case["sources"]))
                self.assertIn(project, case["question"])
            sets.append(({parse(line).ref for line in lines}, {parse(line).left for line in lines},
                         {c["seed"] for c in cases}, {c["style"] for c in cases}))
        for left, right in zip(*sets):
            self.assertTrue(left.isdisjoint(right))

    def test_challenge_changes_the_chain_without_changing_the_project(self):
        alternate = run.challenge()
        index = index_archive(alternate["archive"].splitlines())
        for (project, _, _), first, changed in zip(identities("test"), self.test["examples"], alternate["examples"]):
            self.assertIn(project, changed["question"])
            self.assertNotEqual(first["question"], changed["question"])
            self.assertEqual(verified_chain(index, project), (changed["answer"], changed["sources"]))
            a, b = json.loads(first["answer"]), json.loads(changed["answer"])
            self.assertEqual(a[FIELDS[0]], b[FIELDS[0]])
            for key in FIELDS[1:]:
                self.assertNotEqual(a[key], b[key])

    def test_trace_rejects_incomplete_or_misaligned_supervision(self):
        case = self.train["examples"][0]
        answer = json.loads(case["answer"])
        rows = [dict(revision=run.REVISION, position=i+1, prompt_tokens=4000, seed=case["seed"],
                     hidden=[0.0]*2048, value=answer[k], source=case["sources"][i], positive=0,
                     groups=[dict(keys=["link/0"], count=1)]) for i, k in enumerate(FIELDS)]
        run.verify_trace(rows, [case])
        with self.assertRaises(ValueError):  # The long-context trainer must still reject these rows.
            validate_row(rows[0])
        with self.assertRaises(ValueError):
            run.verify_trace(rows[:-1], [case])
        for change in [dict(value="wrong"), dict(source=0), dict(position=1), dict(seed="other"),
                       dict(prompt_tokens=0), dict(prompt_tokens=4001), dict(prompt_tokens=490000),
                       dict(revision="stale"), dict(hidden=[]), dict(hidden=[float("nan")]*2048),
                       dict(positive=-1), dict(groups=[dict(keys=["link/0"], count=2)]),
                       dict(groups=[dict(keys=["link/0", "link/0"], count=1)]),
                       dict(groups=[dict(keys=["self/0"], count=1)])]:
            with self.subTest(key=next(iter(change))), self.assertRaises(ValueError):
                run.verify_trace([rows[0], dict(rows[1], **change), *rows[2:]], [case])

    def test_scoring_requires_matching_requests_and_finished_answers(self):
        rows = []
        for case in self.test["examples"]:
            prompt = self.test["archive"] + "\n\n" + case["question"]
            request = json.dumps(run.ev.payload(prompt))
            self.assertNotIn(case["answer"], prompt)
            rows.append(dict(seed=case["seed"], prompt_sha256=digest(prompt), request_sha256=digest(request),
                             usage=dict(prompt_tokens=4500), elapsed_s=1.0, cached=0, content=case["answer"],
                             finish_reason="stop"))
        rows[0]["finish_reason"] = "incomplete"
        rows[1]["content"] = '{"a_binding":"a","a_binding":"b"}'
        report, hits = run.summarize(self.test, rows)
        self.assertEqual(report["passed"], 22)
        self.assertEqual(report["incomplete"], 1)
        self.assertEqual(hits, [False, False] + [True]*22)
        self.assertAlmostEqual(report["correct_per_second"], 22 / 24)
        for change in [dict(error="network"), dict(request_sha256="changed"), dict(prompt_sha256="changed"),
                       dict(usage=dict(prompt_tokens=490000)), dict(elapsed_s=0)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                run.summarize(self.test, [dict(rows[0], **change), *rows[1:]])
        with self.assertRaises(ValueError):
            run.summarize(self.test, rows[:-1])


if __name__ == "__main__":
    unittest.main()
