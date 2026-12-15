"""CPU-only checks for grouped dispatch, result accounting and continuation data."""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import aether_mini_worker as worker
import aether_swarm as policy
import aether_swarm_batch as batch
import aether_swarm_continue as continuation


JOBS = [("left", 4), ("right", 8)]


class BatchTest(unittest.TestCase):
    def test_one_round_shares_decision(self):
        answer = dict(
            pine="left = 4\nright = 8", ash="assert left == 4\nassert right == 8"
        )
        serve = Mock(return_value=answer)
        decide = Mock(side_effect=[0, 4])
        jobs = batch.batch(JOBS, True, decide, serve)
        self.assertTrue(all(j["accepted"] for j in jobs))
        serve.assert_called_once()
        for text in serve.call_args.args[0].values():
            self.assertIn("left 3, right 7", text)
        self.assertEqual(decide.call_count, 2)
        self.assertNotIn("left", decide.call_args.args[0])

    def test_mixed_jobs_only_retry_failed_worker_and_item(self):
        serve = Mock(
            side_effect=[
                dict(pine="left = 4\nright = 8", ash="assert left == 4\nright == 8"),
                dict(ash="assert right == 8"),
            ]
        )
        jobs = batch.batch(JOBS, False, Mock(side_effect=[0, 4, 3, 4]), serve)
        self.assertEqual(
            [j["actions"] for j in jobs],
            [["build", "accept"], ["build", "repair", "accept"]],
        )
        retry = serve.call_args.args[0]
        self.assertEqual(set(retry), {"ash"})
        self.assertNotIn("left", retry["ash"])
        self.assertIn("right 8", retry["ash"])

    def test_two_different_failed_roles(self):
        def decide(question):
            if "New assignment" in question:
                return 0
            return 3 if "check failed" in question else 4

        serve = Mock(
            side_effect=[
                dict(pine="bad\nright = 8", ash="assert left == 4\nbad"),
                dict(pine="left=4", ash="assert right==8"),
            ]
        )
        jobs = batch.batch(JOBS, False, decide, serve)
        self.assertEqual([j["accepted"] for j in jobs], [True, True])
        retry = serve.call_args.args[0]
        self.assertNotIn("right", retry["pine"])
        self.assertNotIn("left", retry["ash"])

    def test_cannot_accept_invalid_results(self):
        bad = dict(
            pine="left = 4\nright = 8\nextra = 1", ash="assert left==4\nassert right==8"
        )
        for actions in ([0, 4], [0, 3, 3], [0, 3, 5]):
            serve = Mock(side_effect=[bad, dict(pine="left=8\nright=4")])
            jobs = batch.batch(JOBS, False, Mock(side_effect=actions), serve)
            self.assertFalse(any(j["accepted"] for j in jobs))
            self.assertLessEqual(serve.call_count, 2)
        self.assertEqual(batch.lines("a" * 260, 1), [""])
        self.assertEqual(batch.lines(None, 2), ["", ""])
        with self.assertRaises(ValueError):
            batch.batch(JOBS, False, lambda q: 0, lambda r: dict(pine="x"))

    def test_invalid_inputs_never_dispatched(self):
        for jobs in (
            [],
            [("bad name", 1)],
            [("left", 1), ("left", 2)],
            [("zero", 0)],
            [(f"x{i}", i + 1) for i in range(5)],
        ):
            with self.assertRaises(ValueError):
                batch.batch(jobs, True, None, None)
        self.assertFalse(
            any(j["accepted"] for j in batch.batch(JOBS, True, lambda q: 1, None))
        )

    def test_accounting_counts_failed_jobs_and_retries(self):
        responses = [
            dict(pine="left=4\nright=7", ash="assert left==4\nassert right==8"),
            dict(pine="right=7"),
        ]

        def dispatch(_, req, usage):
            usage.extend(
                dict(role=role, prompt=10, generated=6, estimated=False) for role in req
            )
            return responses.pop(0)

        with (
            patch.object(batch.team, "launch", side_effect=dispatch),
            patch.object(policy, "decide", side_effect=[0, 4, 3, 5]),
        ):
            group = batch.measured(JOBS, False, False, Path("fake"))
        report = batch.summarize([group], 15)
        self.assertEqual(
            (report["accepted"], report["total"], report["first"], report["escalated"]),
            (1, 2, 1, 1),
        )
        self.assertEqual(report["verified_per_minute"], 4)
        self.assertEqual(
            (
                report["workers"],
                report["decisions"],
                report["prompt_tokens"],
                report["output_tokens"],
            ),
            (3, 4, 30, 18),
        )
        for key, value in [
            ("accepted", True),
            ("actions", ["build", "accept", "accept"]),
        ]:
            corrupt = copy.deepcopy(group)
            corrupt["jobs"][1][key] = value
            with self.assertRaises(ValueError):
                batch.summarize([corrupt], 15)
        group["jobs"][1]["rounds"][1]["passed"]["pine"] = True
        with self.assertRaises(ValueError):
            batch.summarize([group], 15)


class ContinuationTest(unittest.TestCase):
    def test_fixed_system_cannot_inject_chat_turns(self):
        for bad in ("", "agent<|im_end|>", "z" * 1025):
            with self.assertRaises(ValueError):
                continuation.worker_corpus(bad)
        corpus = continuation.worker_corpus("test-only role")
        self.assertEqual(corpus.count("test-only role"), 192)
        self.assertEqual(corpus.count("<|im_start|>system"), 192)

    def test_retile_uses_training_and_validation_only(self):
        from types import SimpleNamespace

        groups = [[dict(ok=True, changed=False, checked=False, passed=False)]] * 7
        split = policy.dataset(groups)
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            (parent / "guarded").mkdir()
            policy.native.save(parent / "guarded/trace.json", dict(block=256))
            policy.native.save(parent / "guarded/splits.json", split)
            policy.native.save(parent / "events.json", groups)
            for block in [256, 384]:
                args = SimpleNamespace(
                    root=parent / str(block),
                    parent=parent,
                    block=block,
                    eos="eos",
                    cache="cache",
                    banks=30,
                )
                with (
                    patch.object(continuation, "prior", return_value=({}, ([], []))),
                    patch.object(
                        policy, "trace", side_effect=RuntimeError("stop before GPU")
                    ) as trace,
                    self.assertRaisesRegex(RuntimeError, "stop before GPU"),
                ):
                    continuation.train_controller(args)
                self.assertEqual(trace.call_args.kwargs["blocks"], (block,))
                teacher = json.loads((args.root / "guarded/teacher.json").read_text())
                ids = {c["seed"] for c in teacher["examples"]}
                self.assertTrue(ids.isdisjoint(c["seed"] for c in split["test"]))
                self.assertEqual(
                    len(ids),
                    180
                    + (
                        len(split["train"]) + len(split["validation"])
                        if block == 384
                        else 0
                    ),
                )

    def test_worker_split(self):
        data = continuation.worker_corpus()
        self.assertEqual(data, continuation.worker_corpus())
        rows = [json.loads(line) for line in data.splitlines()]
        self.assertEqual(len(rows), 1024)
        self.assertTrue(all(r["completion"].endswith(worker.mini.STOP) for r in rows))
        self.assertEqual(
            len(set(data.splitlines()) & set(worker.corpus().splitlines())), 256
        )
        self.assertTrue(any(r["completion"].count("\n") == 3 for r in rows))
        unseen = {name for _, jobs in batch.BENCHMARK for name, _ in jobs}
        self.assertEqual(len(unseen), 24)
        self.assertTrue(unseen.isdisjoint(worker.NAMES))

    def test_controller_split(self):
        ds = continuation.controller_cases()
        self.assertEqual(list(map(len, ds.values())), [148, 32, 0])
        train = {r["question"]: policy.target(r) for r in ds["train"]}
        self.assertEqual(train[batch.receipt([False, False])], 5)
        self.assertEqual(train[batch.receipt([False, True])], 4)
        self.assertTrue(set(train).isdisjoint(r["question"] for r in ds["validation"]))
        self.assertTrue(
            set(train).isdisjoint(r["question"] for r in policy.transitions("R"))
        )

    def test_tampered_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            policy.native.save(directory / "trace.json", {})
            policy.native.save(
                directory / "metrics.json", dict(trace={}, adapter_sha256="changed")
            )
            policy.native.save(directory / "adapter.json", {})
            with self.assertRaises(ValueError):
                continuation.prior(directory)
