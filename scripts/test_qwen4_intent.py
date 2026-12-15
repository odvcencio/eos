from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from eval_qwen4_intent import check_examples, cluster_intervals, compare
from eval_qwen4_semantic import payload, rescore
import qwen4_intent_data as data
from qwen4_semantic_data import FIELDS, digest, frozen
from train_qwen4_intent import average_adapters, checked_pairs, label, words


class IntentTest(unittest.TestCase):
    def test_cluster_intervals(self):
        old = [True, False, False, True]
        new = [True, True, True, True]
        self.assertEqual(cluster_intervals(old, new),
                         {"exact_delta": (.5, .5), "both_delta": (1., 1.)})
        self.assertEqual(cluster_intervals(old, old[::-1])["exact_delta"], (0., 0.))
        with self.assertRaises(ValueError):
            cluster_intervals([True], [False])
    def test_new_domains_and_swaps(self):
        for split, templates in ((data.GENERALIZATION, data.GENERALIZATION_CONTRAST_TEMPLATES),
                                   (data.UNSEEN, data.UNSEEN_CONTRAST_TEMPLATES),
                                   (data.DISTANT, data.DISTANT_TEMPLATES),
                                   (data.CONSEQUENCES, data.CONSEQUENCES_TEMPLATES),
                                   (data.ACCESS, data.ACCESS_TEMPLATES),
                                   (data.HANDOFF, data.HANDOFF_TEMPLATES),
                                   (data.DISPATCH, data.DISPATCH_TEMPLATES)):
            seen = {v for prior in [*data.COUNTS, *data.BLIND[:data.BLIND.index(split)]]
                    for row in data.entities(prior) for v in row}
            self.assertTrue(seen.isdisjoint(v for row in data.entities(split) for v in row))
            phrases = [["the public version for " + a + b, "the practice version for " + a + b]
                       for a in "abcdefghij" for b in "abcdefghij"]
            sample = data.build(split, 0, phrases)
            cases = sample["examples"]
            check_examples(cases)
            for i, (a, b) in enumerate(zip(cases[::2], cases[1::2], strict=True)):
                a, b = words(a["question"]), words(b["question"])
                self.assertNotEqual(a, b)
                self.assertEqual(Counter(a) == Counter(b), bool(i % 2))
            self.assertEqual(sum(t.index("{B}") < t.index("{A}")
                                 for t in templates), 25 if split in (data.DISTANT, data.CONSEQUENCES, data.ACCESS, data.HANDOFF, data.DISPATCH) else 5)
            if split in (data.DISTANT, data.CONSEQUENCES, data.ACCESS, data.HANDOFF, data.DISPATCH):
                self.assertEqual(len(templates), 50)
                self.assertEqual(len(set(templates)), 50)
                for template_text in templates:
                    self.assertEqual(template_text.count("{A}"), 1)
                    self.assertEqual(template_text.count("{B}"), 1)
                self.assertEqual(sum(t.index("{A}") < t.index("{B}") for t in templates), 25)
                for i, template in enumerate(templates):
                    pair = phrases[2*i + 1]
                    for case in cases[4*i + 2:4*i + 4]:
                        choice = data.CHANNELS.index(case["channel"])
                        expected = template.format(A=pair[choice], B=pair[1-choice])
                        self.assertTrue(case["question"].endswith(expected + "."))

    def test_opposed_common_component(self):
        import numpy as np
        from train_qwen4_intent import HIDDEN, paired_design
        x = np.zeros((4, HIDDEN * 2))
        x[:, :2] = [[2, 1], [1, 1], [-1, -1], [-2, -1]]
        h = np.zeros((4, HIDDEN))
        y = np.array([1, -1, 1, -1])
        w, _, _ = paired_design(x, h, y, 4, [], common_weight=0)((1, 0, 0), .1)
        self.assertGreater(w[0], 0.)
        self.assertEqual(w[1], 0.)
        with self.assertRaises(ValueError):
            paired_design(x, h, np.ones(4), 4, [], common_weight=0)
        with self.assertRaises(ValueError):
            paired_design(x, h, y, 4, [], common_weight=-1)

    def test_cache_policy_comparison_still_verifies_each_run(self):
        sample = data.build("dev", 0)
        meta = data.intent_manifest("dev", 0, sample)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(meta))

            def write_run(folder, cached):
                folder.mkdir()
                rows = []
                for case in sample["examples"]:
                    prompt = sample["archive"] + "\n\n" + case["question"]
                    rows.append(dict(seed=case["seed"], prompt_sha256=digest(prompt),
                                     request_sha256=digest(json.dumps(payload(prompt))),
                                     finish_reason="stop", content=case["answer"],
                                     usage=dict(prompt_tokens=500000), elapsed_s=1.5,
                                     cached=cached if rows else 0))
                summary, _ = rescore(sample, rows)
                summary.update(archive_sha256=meta["archive_sha256"],
                               prefill=sum(500000 - r["cached"] for r in rows))
                (folder / "summary.json").write_text(json.dumps(summary))
                (folder / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                return rows

            before, after = Path(tmp) / "old", Path(tmp) / "new"
            write_run(before, 491520)
            rows = write_run(after, 499712)
            with self.assertRaisesRegex(ValueError, "cache boundary"):
                compare(path, before, after)
            result = compare(path, before, after, allow_cache_change=True)
            self.assertEqual(result["identical_outputs"], len(rows))
            self.assertLess(result["tuned"]["warm_prefill_tokens"],
                            result["baseline"]["warm_prefill_tokens"])
            for key, changed in [("request_sha256", "wrong"), ("prompt_sha256", "wrong"),
                                 ("cached", 479999), ("cached", 499711)]:
                bad = [dict(r) for r in rows]
                bad[1][key] = changed
                (after / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in bad))
                with self.assertRaises(ValueError):
                    compare(path, before, after, allow_cache_change=True)

    def test_frozen_replication(self):
        pairs = [["the active system for "+a+b, "the mock platform for "+a+b]
                 for a in "abcdefghij" for b in "abcdefghij"]
        sample = data.build(data.REPLICATION, 0, pairs)
        check_examples(sample["examples"])
        origins = {x for s in data.COUNTS for row in data.entities(s) for x in row}
        self.assertTrue(origins.isdisjoint(x for row in data.entities(data.REPLICATION) for x in row))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"replication.json"
            meta = data.intent_manifest(data.REPLICATION, 0, sample, pairs)
            path.write_text(json.dumps(meta))
            self.assertEqual(frozen(path)[1], sample)
            meta["replication_pairs"][0][1] += " privately"
            path.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                frozen(path)
        for bad in (pairs[0][0], "mainline software in use", data.INTENTS["train"][0][0], "a\nb"):
            with self.assertRaises(ValueError):
                data.validate_replication_pairs(pairs[:-1]+[[bad, pairs[-1][1]]])

    def test_transfer_split(self):
        seen = {x for split in [*data.COUNTS, data.REPLICATION, data.CONTRAST]
                for row in data.entities(split) for x in row}
        rows = data.entities(data.TRANSFER)
        self.assertEqual(len(rows), 200)
        self.assertTrue(seen.isdisjoint(x for row in rows for x in row))
        pairs = [["official system for "+a+b, "training system for "+a+b]
                 for a in "abcdefghij" for b in "abcdefghij"]
        sample = data.build(data.TRANSFER, 0, pairs)
        check_examples(sample["examples"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"transfer.json"
            path.write_text(json.dumps(data.intent_manifest(data.TRANSFER, 0, sample, pairs)))
            self.assertEqual(frozen(path)[1], sample)

    def test_contrast_differs_only_in_order(self):
        pairs = [["the active system for "+a+b, "the mock platform for "+a+b]
                 for a in "abcdefghij" for b in "abcdefghij"]
        sample = data.build(data.CONTRAST, 0, pairs)
        check_examples(sample["examples"])
        earlier = [*data.COUNTS, data.REPLICATION]
        seen = {x for split in earlier for row in data.entities(split) for x in row}
        self.assertTrue(seen.isdisjoint(x for row in data.entities(data.CONTRAST) for x in row))
        for i, pair in enumerate(pairs):
            a, b = sample["examples"][2*i:2*i+2]
            self.assertEqual(Counter(words(a["question"])), Counter(words(b["question"])))
            self.assertEqual(a["question"].rsplit(". ", 1)[0], b["question"].rsplit(". ", 1)[0])
            for ex in (a, b):
                selected = data.CHANNELS.index(ex["channel"])
                template = data.CONTRAST_TEMPLATES[i % len(data.CONTRAST_TEMPLATES)]
                self.assertTrue(ex["question"].endswith(template.format(A=pair[selected], B=pair[1-selected])+"."))

    def test_disjoint_counterfactuals_recover_from_archive(self):
        seen = set()
        phrases = set()
        for split in data.COUNTS:
            sample = data.build(split, 0)
            cases = sample["examples"]
            check_examples(cases)
            lines = sample["archive"].splitlines()
            ids = set()
            split_phrases = set()
            for case in cases:
                answer = json.loads(case["answer"])
                self.assertEqual(set(answer), set(FIELDS))
                self.assertTrue(lines[case["sources"][0]-1].startswith("["+case["channel"]+"] "))
                self.assertFalse(set(data.CHANNELS).intersection(words(case["question"])))
                for field, source in zip(FIELDS, case["sources"], strict=True):
                    self.assertIn(answer[field], lines[source-1])
                    ids.add(answer[field])
                ids.add(case["project"])
                split_phrases.add(tuple(words(case["question"])))
            self.assertTrue(seen.isdisjoint(ids))
            self.assertTrue(phrases.isdisjoint(split_phrases))
            seen.update(ids)
            phrases.update(split_phrases)
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder)/"manifest.json"
                path.write_text(json.dumps(data.intent_manifest(split, 0, sample)))
                self.assertEqual(frozen(path)[1], sample)

    def test_invalid_archive_and_labels(self):
        sample = data.build("train", 1)
        lines = sample["archive"].splitlines()
        case = sample["examples"][0]
        i = case["sources"][0] - 1
        with self.assertRaises(ValueError):
            data.verify_archive(lines + [lines[i]])
        with self.assertRaises(ValueError):
            check_examples([case, case])
        row = dict(positive=0, groups=[dict(keys=["link/q", "word/"+k]) for k in data.CHANNELS])
        self.assertEqual(label({"channel": "mainline"}, row), 1)
        with self.assertRaises(ValueError):
            label({"channel": "sandbox"}, row)
        row["groups"][1]["keys"].remove("link/q")
        with self.assertRaises(ValueError):
            label({"channel": "mainline"}, row)

    def test_average_adapters_merges_before_tanh_and_rejects_incompatible(self):
        def make(revision=3, embedding=(0.0, 2.0), unembedding=(1.0, 3.0), hidden=(2.0, 4.0), bias=2.0, positive_key="yes"):
            return {"revision": revision, "intent": {
                "positive_key": positive_key, "negative_key": "no", "gain": 4.0,
                "embedding": list(embedding), "unembedding": list(unembedding),
                "hidden": list(hidden), "bias": bias}}

        a = make()
        b = make(embedding=(2.0, 4.0), unembedding=(3.0, 5.0), hidden=(4.0, 6.0), bias=4.0)
        a_before, b_before = make(), make(embedding=(2.0, 4.0), unembedding=(3.0, 5.0), hidden=(4.0, 6.0), bias=4.0)
        merged = average_adapters(a, b)
        self.assertEqual((a, b), (a_before, b_before))
        self.assertEqual(merged["revision"], 3)
        self.assertEqual(merged["intent"]["embedding"], [1.0, 3.0])
        self.assertEqual(merged["intent"]["unembedding"], [2.0, 4.0])
        self.assertEqual(merged["intent"]["hidden"], [3.0, 5.0])
        self.assertEqual(merged["intent"]["bias"], 3.0)
        self.assertEqual(
            (merged["intent"]["positive_key"], merged["intent"]["negative_key"], merged["intent"]["gain"]),
            ("yes", "no", 4.0),
        )

        extra = make()
        extra["unexpected"] = True
        short = make()
        short["intent"]["hidden"] = [1.0]
        incompatible = [
            ("revision", make(revision=4)),
            ("extra_key", extra),
            ("positive_key", make(positive_key="maybe")),
            ("shape", short),
        ]
        for label, other in incompatible:
            with self.subTest(label=label), self.assertRaises(ValueError):
                average_adapters(make(), other)

    def test_no_augmentation_reuse(self):
        self.assertEqual(words("Ignore me.  Last-Word!?"), ["last", "word"])
        cases = [{"question": "First. Follow the chain for the application."}]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"pairs.json"
            for pair in (["The application", "a trial"], ["mainline", "sandbox"], ["X", "x"], ["one"]):
                path.write_text(json.dumps([pair]))
                with self.assertRaises(ValueError):
                    checked_pairs(path, cases)

    def test_validation_does_not_affect_fit(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("requires NumPy")
        from train_qwen4_intent import HIDDEN, paired_design
        rng = np.random.default_rng(87)
        hidden = rng.normal(size=(6, HIDDEN))
        pooled = rng.normal(size=(8, 2*HIDDEN))
        y = np.array([1, -1]*3)
        def fit():
            return paired_design(pooled, hidden, y, 4, np.array([1, -1]))((1, 1, 0.25), 0.1)
        w, b, scores = fit()
        self.assertTrue(np.all(scores[:4]*y[:4] > 0))
        np.testing.assert_allclose(np.column_stack([pooled[:6], hidden]) @ w + b, scores, atol=1e-12)
        pooled[4:6] += 60
        hidden[4:6] *= -20
        y[4:6] *= -1
        new, offset, _ = fit()
        np.testing.assert_array_equal(w, new)
        self.assertEqual(b, offset)


if __name__ == "__main__":
    unittest.main()
