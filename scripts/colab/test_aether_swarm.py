"""Offline tests for Max training, Mini supervision, and bounded Buckley dispatch."""

from contextlib import ExitStack
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import aether_mini_worker as worker
import aether_swarm as policy
import aether_swarm_run as team


def step(ok=True, changed=False, checked=False, passed=False):
    return dict(ok=ok, changed=changed, checked=checked, passed=passed)


class TrainingTest(unittest.TestCase):
    def test_split_by_swarm_and_no_test_trace(self):
        groups = [
            [
                step(),
                step(changed=True),
                step(False),
                step(False),
                step(True, True, True, True),
            ]
            for _ in range(12)
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            events = path / "events.json"
            events.write_text(json.dumps(groups))
            out = path / "fit"
            with patch("builtins.print"):
                policy.prepare(events, out)
            splits = json.loads((out / "splits.json").read_text())
            self.assertEqual(splits, policy.dataset(groups))
            identities = []
            for cases in splits.values():
                identities.extend(
                    {
                        c["seed"].split("-")[0]
                        for c in cases
                        if c["seed"].startswith("S")
                    }
                )
            self.assertEqual(len(identities), len(groups))
            self.assertEqual(len(set(identities)), len(groups))
            teacher = json.loads((out / "teacher.json").read_text())
            self.assertEqual(
                teacher["examples"], splits["train"] + splits["validation"]
            )
            original = policy.dataset(groups, augment=False)
            self.assertEqual(original["test"], splits["test"])
            self.assertEqual(
                original["train"] + policy.transitions("guard-"), splits["train"]
            )
            self.assertFalse(
                {c["question"] for c in teacher["examples"]}
                & {c["question"] for c in splits["test"]}
            )

    def test_rejects_unknown_data(self):
        for bad in [
            step(passed=True),
            step(1),
            dict(step(), secret="do not export"),
            None,
        ]:
            with self.assertRaises(ValueError):
                policy.dataset([[bad]] * 6)

    def test_action_priority_and_transition_coverage(self):
        failure = step(True, True, True, False)
        for history, label in [
            ([step()], 1),
            ([step(changed=True)], 2),
            ([failure], 3),
            ([failure, step(True, False, True, True)], 4),
            ([failure, failure], 5),
            ([step(False), failure], 5),
            ([step(False), step()], 1),
        ]:
            self.assertEqual(policy.action(history), label)
        suite = policy.transitions("R")
        self.assertEqual(len(suite), 56)
        self.assertEqual({policy.target(r) for r in suite}, set(range(1, 6)))
        self.assertEqual(sum(policy.target(r) == 5 for r in suite), 9)

    def test_trace_and_score_alignment(self):
        cases = policy.transitions("R")[:2]
        rows = [
            dict(
                seed=c["seed"],
                target=policy.target(c),
                positive=-1,
                position=10,
                revision=policy.native.REVISION,
                hidden=[0.0] * 2048,
                logits=[0.0] * 10,
            )
            for c in cases
        ]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            (out / "splits.json").write_text(
                json.dumps(dict(train=cases[:1], validation=cases[1:]))
            )

            def read(records):
                (out / "t").write_text("".join(json.dumps(r) + "\n" for r in records))
                return policy.verified_rows(out, "t")

            self.assertEqual(read(rows), (rows[:1], rows[1:]))
            for invalid in [
                rows[:1],
                rows[::-1],
                rows + [rows[-1]],
                [dict(rows[0], target=True), rows[1]],
                [rows[0], dict(rows[1], logits=[float("nan")] * 10)],
            ]:
                with self.assertRaises(ValueError):
                    read(invalid)
        scores = [dict(r, prediction=r["target"], seconds=0.01) for r in rows]
        self.assertEqual(policy.scoreboard(cases, scores)["transition_correct"], 2)
        with self.assertRaises(ValueError):
            policy.scoreboard(cases, scores[::-1])

    def test_checked_reply(self):
        def query(content, finish="stop"):
            message = dict(
                choices=[dict(finish_reason=finish, message=dict(content=content))]
            )
            with patch.object(
                policy.native.ev.OPENER,
                "open",
                return_value=io.BytesIO(json.dumps(message).encode()),
            ):
                return policy.decide(team.MAX, "test")

        self.assertEqual(query('{"action":"4"}'), 4)
        for bad in [
            '{"action":4}',
            '{"action":"6"}',
            '{"action":"0","action":"4"}',
            '{"action":"1","extra":0}',
        ]:
            with self.assertRaises(ValueError):
                query(bad)
        with self.assertRaises(ValueError):
            query('{"action":"4"}', "length")

    def test_worker_corpus(self):
        records = [json.loads(r) for r in worker.corpus().splitlines()]
        self.assertEqual(len(records), 1024)
        self.assertEqual(len(set(r["prompt"] for r in records)), len(records))
        self.assertTrue(
            all(r["completion"].endswith(worker.mini.STOP) for r in records)
        )
        jobs = [r for r in records if any(name in r["prompt"] for name in worker.NAMES)]
        self.assertEqual(len(jobs), 768)
        self.assertEqual(sum(r["completion"].startswith("assert ") for r in jobs), 384)


class SwarmTest(unittest.TestCase):
    def test_selective_repair(self):
        dispatch = Mock(
            side_effect=[
                dict(pine="limit = 4", ash="limit == 4"),
                dict(ash="assert limit == 4"),
            ]
        )
        actions = Mock(side_effect=[0, 3, 4])
        result = team.coordinate("limit", 4, actions, dispatch, count=True)
        self.assertTrue(result["accepted"])
        self.assertIn(
            "0 through 3 inclusive", dispatch.call_args_list[0].args[0]["pine"]
        )
        self.assertEqual(set(dispatch.call_args.args[0]), {"ash"})
        self.assertIn("check fail", actions.call_args.args[0])
        self.assertIn("check pass", actions.call_args.args[0])

    def test_no_approval_bypass(self):
        for choices, expected in [
            ([4], 0),
            ([0, 4], 1),
            ([0, 3, 3], 2),
            ([0, 3, 5], 2),
        ]:
            dispatch = Mock(return_value=dict(pine="invalid", ash="invalid"))
            result = team.coordinate("limit", 4, Mock(side_effect=choices), dispatch)
            self.assertFalse(result["accepted"])
            self.assertEqual(dispatch.call_count, expected)
        good = Mock(return_value=dict(pine="limit = 4", ash="assert limit == 4"))
        self.assertFalse(
            team.coordinate("limit", 4, Mock(side_effect=[0, 3]), good)["accepted"]
        )

    def test_rejects_bad_inputs_before_launch(self):
        for name, value in [
            ('a"{}', 3),
            ("limit", True),
            ("with", 3),
            ("__debug__", 1),
            ("x", 1001),
        ]:
            with self.assertRaises(ValueError):
                team.coordinate(name, value, None, None)
        with self.assertRaises(ValueError):
            team.definition(["arbitrary"])
        with self.assertRaises(ValueError):
            team.coordinate("limit", 4, lambda q: 0, lambda r: dict(pine="limit=4"))

    def test_plan_must_match(self):
        pine = dict(
            id="pine",
            model=team.MODEL,
            execution_mode="inproc",
            allowed_tools=[],
            verification_command="",
        )
        data = dict(
            dry_run=True,
            worker_count=1,
            workers=[pine],
            execution_mode="inproc",
            auto_context=False,
            scratch_enabled=False,
            overlay_enabled=False,
        )

        def response(w):
            return dict(success=True, data=dict(data, workers=[w]))

        team.check_result(response(pine), ["pine"], True)
        live = dict(
            pine,
            state="completed",
            usage=dict(tool_calls=0, model_requests=1, missing=False),
        )
        team.check_result(response(live), ["pine"], False)
        with self.assertRaises(RuntimeError):
            team.check_result(
                response(dict(live, usage=dict(live["usage"], tool_calls=1))),
                ["pine"],
                False,
            )
        for change in [
            dict(id="ash"),
            dict(model="other"),
            dict(allowed_tools=["read_file"]),
            dict(verification_command="run"),
        ]:
            bad = json.dumps(response(dict(pine, **change)))
            with patch.object(
                team.subprocess, "run", return_value=SimpleNamespace(stdout=bad)
            ) as run:
                with self.assertRaises(ValueError):
                    team.launch(Path(__file__), {"pine": "one task"})
                run.assert_called_once()
                self.assertIn("--dry-run", run.call_args.args[0])
                self.assertNotIn("OPENROUTER_API_KEY", run.call_args.kwargs["env"])

    def test_server_cleanup_on_wrong_port(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "mini-q4.eosn").write_bytes(b"sample")
            (p / "mini-q4.json").write_text(
                json.dumps(
                    dict(
                        geometry_hash=worker.mini.GEOMETRY,
                        revision=worker.mini.BASE.split("@")[1],
                        file_sha256=policy.file_hash(p / "mini-q4.eosn"),
                    )
                )
            )
            args = SimpleNamespace(
                worker=p, eos="eos", cache=p, banks=30, policy=p, out=p / "demo"
            )
            with (
                patch.object(
                    policy, "server_command", return_value=["eos", "--listen", "0"]
                ),
                patch.object(policy, "server") as start,
            ):
                start.return_value.__enter__.side_effect = [team.MAX, "wrong"]
                with self.assertRaises(RuntimeError), ExitStack() as stack:
                    team.start_servers(stack, args)
                self.assertEqual(start.return_value.__exit__.call_count, 2)
