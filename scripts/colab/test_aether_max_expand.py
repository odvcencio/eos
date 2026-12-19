"""Offline checks of Max curriculum, supervision, adapter and paired evaluation formats."""
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest

import aether_max_expand as run


def observations(suite):
    return [dict(seed=c["seed"], request_sha256=run.digest(run.payload(suite, c)), content=c["answer"],
                 usage=dict(prompt_tokens=3600, completion_tokens=40), cached=3200, finish_reason="stop",
                 elapsed_s=2.) for c in suite["examples"]]


def teacher_rows(suite):
    rows = []
    for case in suite["examples"]:
        for i, (value, source) in enumerate(zip(json.loads(case["answer"]).values(), case["sources"], strict=True)):
            rows.append(dict(seed=case["seed"], revision=run.short.REVISION, prompt_tokens=6000, source=source,
                             position=5 + i, value=value, hidden=[0.1] * 2048, positive=0,
                             groups=[dict(count=1, keys=["link/q", "kind/title"])]))
    return rows


class MaxExpandTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.teachers = {name: run.curriculum(name) for name in run.SCHEMAS}
        cls.tests = run.suites(run.SCHEMAS)

    def test_incident_expansion_is_optional(self):
        original = run.suites()
        self.assertEqual(list(original), ["software", "operations", "retention"])
        self.assertEqual({k: self.tests[k] for k in original}, original)
        self.assertEqual(len(self.tests["incidents"]["examples"]), 24)
        run.verify(teacher_rows(self.teachers["incidents"]), self.teachers["incidents"])

    def test_logistics_expansion_keeps_previous_suites(self):
        flags = SimpleNamespace(logistics=False, incidents=True)
        self.assertEqual(run.schemas(flags), ("software", "operations", "incidents"))
        flags.logistics, flags.incidents = True, False
        self.assertEqual(run.schemas(flags), ("software", "operations", "incidents", "logistics"))
        self.assertEqual(run.SCHEMAS["logistics"][1][0], "date")
        run.verify(teacher_rows(self.teachers["logistics"]), self.teachers["logistics"])

    def test_domains_and_splits_are_disjoint(self):
        seen = set()
        for name, teacher in self.teachers.items():
            self.assertEqual(teacher, run.curriculum(name))
            self.assertEqual(len(teacher["examples"]), 80)
            test = self.tests[name]
            self.assertEqual(len(test["examples"]), 24)
            self.assertNotEqual(test["response_format"], run.short.data.FORMAT)
            for split, n in [("train", 64), ("validation", 16), ("test", 24)]:
                paths = run.entities(name, split)
                unique = {value for path in paths for value in path}
                self.assertEqual(len(unique), n*4)
                self.assertTrue(seen.isdisjoint(unique))
                seen.update(unique)
                suite = test if split == "test" else teacher
                lines = suite["archive"].splitlines()
                cases = [c for c in suite["examples"] if c["split"] == split]
                for domain in run.DOMAINS[name]:
                    self.assertEqual(sum(c["domain"] == domain for c in cases), n//2)
                for path, case in zip(paths, cases, strict=True):
                    self.assertIn(path[0], case["question"])
                    self.assertEqual(tuple(json.loads(case["answer"]).values()), path[1:])
                    for j, source in enumerate(case["sources"]):
                        row = run.parse(lines[source-1])
                        self.assertIn(row["status"], run.ACTIVE)
                        self.assertEqual(row["role"], run.DOMAINS[name][case["domain"]][j])
                        self.assertEqual((row["left"], row["right"]), path[j:j+2])
        self.assertEqual(self.tests["retention"], run.short.challenge())
        for line in self.tests["retention"]["archive"].splitlines():
            record = run.short.data.parse(line)
            self.assertTrue(seen.isdisjoint([record.ref, record.left, record.right]))

    def test_inactive_and_ambiguous_rows(self):
        line = "current patch: ZX-3490 -> app.run"
        self.assertEqual(run.index_archive([line.replace("current", "void")]), {})
        for invalid in ([line, line], [line.replace("current", "new")], ["missing"]):
            with self.assertRaises(ValueError):
                run.index_archive(invalid)

    def test_question_contains_exact_person_span(self):
        # Match the title-case span in runtime/recurrent_moe_semantic.go.
        person = re.compile(r"\b[A-Z][a-z]+(?:[ '-][A-Z][a-z]+){1,3}\b")
        for suite in (self.teachers["operations"], self.tests["operations"]):
            lines = suite["archive"].splitlines()
            for case in suite["examples"]:
                name = run.parse(lines[case["sources"][0]-1])["left"]
                self.assertEqual(person.findall(case["question"]), [name])

    def test_teacher_verification(self):
        teacher = self.teachers["operations"]
        rows = teacher_rows(teacher)
        run.verify(rows, teacher)
        for changes in [dict(revision="other"), dict(seed="other"), dict(value="other"), dict(source=0),
                        dict(position=5), dict(prompt_tokens=490000), dict(prompt_tokens=5999), dict(positive=-1),
                        dict(hidden=[float("nan")]*2048), dict(hidden=[0]*2048),
                        dict(groups=[dict(count=1, keys=["self/q"])]),
                        dict(groups=[dict(count=2, keys=["link/q"])])]:
            with self.subTest(field=next(iter(changes))), self.assertRaises(ValueError):
                run.verify([rows[0], dict(rows[1], **changes), *rows[2:]], teacher)
        with self.assertRaises(ValueError):
            run.verify(rows[:-1], teacher)
        with self.assertRaises(ValueError):
            run.verify(teacher_rows(self.tests["operations"]), self.tests["operations"])

    def test_control_compatibility_and_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "adapter.json"
            adapter = dict(version=2, revision=run.short.REVISION, hidden=2048, query=[],
                           keys=["word/approval"], w=[[.1]*2048])
            path.write_text(json.dumps(adapter))
            initial, sha = run.prior(path)
            self.assertEqual(initial, {"word/approval": [.1]*2048})
            self.assertEqual(sha, run.digest(path.read_text()))
            for changes in [dict(revision="stale"), dict(version=1), dict(hidden=1), dict(w=[[.1]]),
                            dict(w=[[float("inf")]*2048]), dict(query=["a"]), dict(keys=[""])]:
                path.write_text(json.dumps(dict(adapter, **changes)))
                with self.assertRaises(ValueError):
                    run.prior(path)

    def test_paired_cases_exactness_and_throughput(self):
        for suite in self.tests.values():
            case = suite["examples"][0]
            request = json.loads(run.payload(suite, case))
            self.assertEqual(request["response_format"], suite["response_format"])
            self.assertEqual(request["messages"], [dict(role="user", content=suite["archive"]+"\n\n"+case["question"])])
            rows = observations(suite)
            rows[0]["finish_reason"] = "incomplete"
            answer = rows[1]["content"]
            rows[1]["content"] = answer[:-1] + "," + answer[1:]
            rows[2]["content"] = rows[3]["content"]
            metrics, hits = run.score(suite, rows)
            self.assertEqual(hits, [False]*3 + [True]*21)
            self.assertEqual(metrics["passed"], 21)
            self.assertEqual(metrics["end_to_end_tok_s"], 20)
            self.assertEqual(metrics["correct_per_second"], 21/48)
            self.assertEqual(metrics["incomplete"], 1)
            for changes in [dict(seed="other"), dict(request_sha256="other"), dict(cached=99999), dict(elapsed_s=0)]:
                with self.assertRaises(ValueError):
                    run.score(suite, [dict(rows[0], **changes), *rows[1:]])
            with self.assertRaises(ValueError):
                run.score(suite, rows[:-1])


if __name__ == "__main__":
    unittest.main()
