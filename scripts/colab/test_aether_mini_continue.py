"""Offline checks for Mini continuation, including identity and held-out controls."""

import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import aether_mini_continue as daily
import aether_mini_posttrain as mini


class ContinueTest(unittest.TestCase):
    def test_disjoint_and_deterministic(self):
        data, suites = daily.splits()
        self.assertEqual((data, suites), daily.splits())
        train = [json.loads(line) for line in data.splitlines()]
        prompts = {r["prompt"] for r in train}
        self.assertEqual(len(prompts), len(train))
        self.assertGreater(len(prompts), 4500)
        self.assertTrue(all(r["completion"].endswith(mini.STOP) for r in train))
        self.assertTrue({r["prompt"] for r in mini.dataset("train")} <= prompts)
        self.assertEqual(list(map(len, suites.values())), [72, 54, 48])
        for rs in suites.values():
            self.assertTrue(prompts.isdisjoint(r["prompt"] for r in rs))
        self.assertEqual(suites["pilot"], mini.dataset("test"))
        self.assertCountEqual(suites["challenge"], mini.challenge_examples())

    def test_score_order_and_gains(self):
        _, suites = daily.splits()
        arms = [
            dict(
                task=r["task"],
                index=i,
                correct=True,
                output=r["answer"],
                finish_reason="stop",
            )
            for i, r in enumerate(r for group in suites.values() for r in group)
        ]
        other = arms.copy()
        other[0] = dict(arms[0], correct=False, finish_reason="length")
        arms[72] = dict(arms[72], output="bad", correct=False)
        result = daily.summarize(suites, arms, other)
        self.assertEqual(result["fresh"]["lost"], 1)
        self.assertEqual(result["pilot"]["gained"], 1)
        with self.assertRaises(ValueError):
            daily.summarize(suites, arms, list(reversed(other)))
        with self.assertRaises(ValueError):
            daily.summarize(suites, arms, other[:-1])

    def test_continue_never_writes_parent_and_rejects_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent, child = Path(tmp) / "prior", Path(tmp) / "new"
            parent.mkdir()
            (child / "base").mkdir(parents=True)
            model, revision = mini.BASE.split("@")
            (child / "base/source.json").write_text(
                json.dumps(dict(model=model, revision=revision))
            )
            (parent / "recipe.json").write_text(json.dumps(dict(base=mini.BASE)))
            ckpt = parent / "mini.eosckpt"
            snapshot = struct.pack("<8sIQ", b"EOSCKPT1", 1, 32)
            ckpt.write_bytes(snapshot)
            with self.assertRaisesRegex(ValueError, "larger"):
                mini.train("unused", child, 32, continuation=(parent, "data"))
            with patch.object(
                mini.subprocess, "Popen", side_effect=OSError("fake")
            ) as launch:
                with self.assertRaisesRegex(OSError, "fake"):
                    mini.train("unused", child, 96, continuation=(parent, "data"))
                args = launch.call_args.args[0]
                self.assertEqual(args[args.index("--resume") + 1], str(ckpt))
                self.assertEqual(
                    args[args.index("--ckpt") + 1], str(child / "mini.eosckpt")
                )
                self.assertEqual(ckpt.read_bytes(), snapshot)
                recipe = json.loads((child / "recipe.json").read_text())
                self.assertEqual(
                    recipe["parent_sha256"], hashlib.sha256(snapshot).hexdigest()
                )
                (child / "mini.eosckpt").write_bytes(snapshot)
                with self.assertRaisesRegex(ValueError, "recipe"):
                    mini.train("unused", child, 96, continuation=(parent, "changed"))
                ckpt.write_bytes(snapshot + b"other")
                with self.assertRaisesRegex(ValueError, "recipe"):
                    mini.train("unused", child, 96, continuation=(parent, "data"))
                launch.assert_called_once()


if __name__ == "__main__":
    unittest.main()
