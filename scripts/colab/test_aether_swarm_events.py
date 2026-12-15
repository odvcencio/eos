import contextlib
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import aether_swarm_events as export


def payload(**overrides):
    return dict(
        {
            "success": True,
            "state_changed": False,
            "state_observed": False,
            "verification_observed": False,
            "verification_passed": False,
            "effect_class": "readonly",
            "error": "private",
            "tool": "private",
        },
        **overrides,
    )


class SwarmExportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name).resolve()
        self.workspace = Path(export.__file__).resolve().parents[2]
        key = hashlib.sha256(str(self.workspace).encode()).hexdigest()[:16]
        self.scope = self.home / ".cache/buckley/swarms" / key
        self.scope.mkdir(parents=True)
        self.db = self.home / ".buckley/ledger.db"
        self.db.parent.mkdir()
        self.con = sqlite3.connect(self.db)
        self.addCleanup(self.con.close)
        self.con.execute(
            "CREATE TABLE run_events(run_id, timestamp, sequence, event_type, payload_json)"
        )

    def snapshot(self, swarm, run, **overrides):
        path = self.scope / swarm
        path.mkdir()
        data = {
            "work_dir": str(self.workspace),
            "control_dir": str(path),
            "swarm_id": swarm,
            "state": "failed",
            "workers": [
                {
                    "id": "worker",
                    "state": "cancelled",
                    "run_id": run,
                    "answer": "private",
                }
            ],
        }
        (path / "state.json").write_text(json.dumps(dict(data, **overrides)))
        return path

    def add(self, run, seq, stamp="00Z", **attrs):
        d = payload(step_id=str(seq), **attrs)
        kind = "tool.completed" if d["success"] else "tool.failed"
        self.con.execute(
            "INSERT INTO run_events VALUES (?,?,?,?,?)",
            (run, "2026-12-14T00:00:" + stamp, seq, kind, json.dumps(d)),
        )
        self.con.commit()

    def test_scope_and_sanitized_output(self):
        self.snapshot("A", "good")
        self.snapshot("B", "wrong", work_dir="/other")
        self.snapshot("C", "running", state="running")
        self.snapshot("D", "different", swarm_id="B")
        self.snapshot("E", "old", control_dir="/old")
        for run in ("wrong", "running", "different", "old", "unclaimed", "good"):
            self.add(run, 1, success=False, verification_observed=True)
        out = self.home / "private/events.json"
        args = ["--workspace", str(self.workspace), "--out", str(out)]
        with (
            patch.object(Path, "home", return_value=self.home),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            export.main(args)
            self.assertEqual(
                json.loads(out.read_text()),
                [[dict(ok=False, changed=False, checked=True, passed=False)]],
            )
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            with self.assertRaises(FileExistsError):
                export.main(args)
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                export.main(["--workspace", str(self.home), "--out", str(out)])

    def test_group_resumed_attempts_in_timestamp_order(self):
        path = self.snapshot("A", "new")

        def event(kind, run, worker="worker"):
            return json.dumps(
                dict(type="worker." + kind, worker_id=worker, run_id=run, swarm_id="A")
            )

        (path / "events.jsonl").write_text(
            "\n".join(
                [
                    event("launched", "old"),
                    event("failed", "old"),
                    event("launched", "incomplete"),
                    event("launched", "other", "foreign"),
                    event("completed", "other", "foreign"),
                    "{",
                ]
            )
        )
        self.add(
            "new", 1, "00.09Z", verification_observed=True, verification_passed=True
        )
        self.add("old", 3, "00Z", success=False)
        self.add(
            "old",
            4,
            "00.080001Z",
            state_observed=True,
            state_changed=True,
            effect_class="modifying",
        )
        self.add("other", 1)
        self.add("incomplete", 1)
        self.snapshot("B", "second", state="completed")
        self.add("second", 1)
        self.assertEqual(
            export.collect(self.workspace, self.home),
            [
                [
                    dict(ok=False, changed=False, checked=False, passed=False),
                    dict(ok=True, changed=True, checked=False, passed=False),
                    dict(ok=True, changed=False, checked=True, passed=True),
                ],
                [dict(ok=True, changed=False, checked=False, passed=False)],
            ],
        )

    def test_skip_collisions_and_malformed_steps(self):
        self.snapshot("A", "duplicated")
        self.snapshot("B", "duplicated")
        self.snapshot("C", "events")
        self.add("duplicated", 1)
        self.add("events", 1)
        self.add("events", 1)
        self.add("events", 2, "99Z")
        self.add("events", 3, state_changed=True)
        self.add("events", 4, verification_passed=True)
        self.add("events", 5, success="false")
        self.add("events", 6, verification_observed=1)
        self.add("events", 7, effect_class="modifying")
        self.add("events", 8, verification_unavailable=True)
        self.add("events", 9, state_observation_failed=True)
        self.assertEqual(export.collect(self.workspace, self.home), [])

    def test_reject_missing_or_conflicting_evidence(self):
        self.assertIsNone(export.outcome("tool.failed", payload()))
        self.assertIsNone(export.outcome("tool.completed", {}))
        self.assertIsNone(export.outcome("tool.started", payload()))
        self.assertIsNone(
            export.outcome("tool.completed", payload(verification_passed=None))
        )
        self.assertEqual(
            export.outcome("tool.completed", payload()),
            {"ok": True, "changed": False, "checked": False, "passed": False},
        )

    def test_live_wal_without_uncommitted_records(self):
        self.snapshot("A", "live")
        self.con.execute("PRAGMA journal_mode=WAL")
        self.add("live", 1)
        self.con.execute("DELETE FROM run_events")
        try:
            self.assertEqual(
                export.collect(self.workspace, self.home),
                [[dict(ok=True, changed=False, checked=False, passed=False)]],
            )
        finally:
            self.con.rollback()


if __name__ == "__main__":
    unittest.main()
