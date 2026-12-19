"""Offline Mini data, checkpoint and scoring tests. No model or optimizer."""

import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import aether_mini_posttrain as mini


class MiniTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "base").mkdir()
        model, rev = mini.BASE.split("@")
        (self.root / "base/source.json").write_text(
            json.dumps(dict(model=model, revision=rev))
        )

    def test_prompt_mask_boundary_and_split(self):
        train = mini.dataset("train")
        holdout = mini.dataset("test")
        self.assertEqual((len(train), len(holdout)), (1173, 54))
        self.assertEqual(
            len({r["prompt"] for r in train + holdout}), len(train) + len(holdout)
        )
        self.assertEqual({r["task"] for r in train}, {r["task"] for r in holdout})
        corpus = mini.training_data()
        self.assertEqual(
            hashlib.sha256(corpus.encode()).hexdigest(),
            "0fd9b2d00ccc4eec79d8af6839dd466c595fe9c85c3ad3cca538701f01b9c5c0",
        )
        for row, line in zip(train, corpus.splitlines(), strict=True):
            # Eos masks prompt tokens and supervises completion, including the stop.
            turns = "".join(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
                for m in row["messages"]
            )
            self.assertEqual(
                json.loads(line),
                dict(
                    prompt=turns + "<|im_start|>assistant\n",
                    completion=row["answer"] + "<|im_end|>",
                ),
            )

    def test_challenge_independent_of_train_and_first_holdout(self):
        seen = {r["prompt"] for r in mini.dataset("train") + mini.dataset("test")}
        cases = list(mini.challenge_examples())
        self.assertEqual(len(cases), 48)
        for row in cases:
            self.assertTrue(row["prompt"] not in seen, row["task"])
            seen.add(row["prompt"])
            self.assertTrue(mini.score(row, row["answer"]))
        self.assertEqual(sum(r["answer"] == "UNKNOWN" for r in cases), 3)

    def test_structured_and_literal_scoring(self):
        row = dict(task="json", answer='{"name":"Ada","team":"red"}')
        self.assertTrue(mini.score(row, ' { "team": "red", "name": "Ada" } '))
        for text in (
            '{"team":"blue","name":"Ada","team":"red"}',
            row["answer"] + " trailing",
            "bad",
        ):
            self.assertFalse(mini.score(row, text))
        self.assertFalse(mini.score(dict(task="sort", answer="[1,2]"), "[true,2]"))
        self.assertFalse(mini.score(dict(task="format", answer="RORY"), "Rory"))

    def test_header_and_recipe_guard(self):
        ckpt = self.root / "mini.eosckpt"
        for content in (b"", b"EOSCKPT1", b"EOSCKPT1" + struct.pack("<IQ", 2, 7)):
            ckpt.write_bytes(content)
            with self.assertRaises(ValueError):
                mini.checkpoint_step(ckpt)
        ckpt.write_bytes(b"EOSCKPT1" + struct.pack("<IQ", 1, 2**33))
        self.assertEqual(mini.checkpoint_step(ckpt), 2**33)
        (self.root / "recipe.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "recipe"):
            mini.train("unused", self.root, 32)
        self.assertFalse((self.root / "train.jsonl").exists())
        (self.root / "base/source.json").write_text(
            '{"model":"other","revision":"stale"}'
        )
        with self.assertRaisesRegex(ValueError, "base"):
            mini.train("unused", self.root, 32)

    def test_shuffle_migration_pins_parent_and_corpus(self):
        parent = self.root / "parent"
        parent.mkdir()
        old = b"EOSCKPT1" + struct.pack("<IQ", 1, 32)
        (parent / "mini.eosckpt").write_bytes(old)
        (parent / "recipe.json").write_text(json.dumps(dict(base=mini.BASE)))
        with patch.object(mini.subprocess, "Popen", side_effect=RuntimeError("stop")) as run:
            with self.assertRaisesRegex(RuntimeError, "stop"):
                mini.train("unused", self.root, 36, continuation=(parent, "rows"), shuffle_epochs=True)
            cmd = run.call_args.args[0]
            self.assertIn("--shuffle-epochs", cmd)
            self.assertEqual(cmd[cmd.index("--shuffle-parent-sha256") + 1],
                             hashlib.sha256(old).hexdigest())
        ckpt = self.root / "mini.eosckpt"
        ckpt.write_bytes(b"EOSCKPT1" + struct.pack("<IQQQQ32sI", 2, 36, 1, 32, 35, b"f", 1))
        self.assertEqual(mini.checkpoint_step(ckpt), 36)
        child = self.root / "child"
        (child / "base").mkdir(parents=True)
        (child / "base/source.json").write_bytes((self.root / "base/source.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "shuffled parent"):
            mini.train("unused", child, 38, continuation=(self.root, "different"), shuffle_epochs=True)

    def test_resume_uses_total_steps_and_export_only(self):
        ckpt = self.root / "mini.eosckpt"
        calls = []

        def fake(cmd, **kwargs):
            fmt = cmd[cmd.index("--quant-out") + 1]
            steps = int(cmd[cmd.index("--steps") + 1])
            calls.append((fmt, steps, "--resume" in cmd))
            if steps:
                ckpt.write_bytes(b"EOSCKPT1" + struct.pack("<IQ", 1, steps))
            Path(cmd[cmd.index("--out") + 1]).write_bytes(fmt.encode())
            report = dict(
                geometry_hash=mini.GEOMETRY,
                revision=mini.BASE.split("@")[1],
                backend="cuda",
                grad_norm=0.5,
                sha256="simulated",
                tokens_per_sec=1,
            )
            proc = mock.return_value.__enter__.return_value
            proc.stdout = [json.dumps(report)]
            proc.wait.return_value = 0
            return mock.return_value

        with (
            patch.object(mini.subprocess, "Popen", side_effect=fake) as mock,
            patch("builtins.print"),
        ):
            for steps in (4, 4, 8):
                mini.train("unused", self.root, steps)
            with self.assertRaisesRegex(ValueError, "already at"):
                mini.train("unused", self.root, 4)
        self.assertEqual(
            calls,
            [
                ("bf16", 4, False),
                ("q4", 0, True),
                ("bf16", 0, True),
                ("q4", 0, True),
                ("bf16", 8, True),
                ("q4", 0, True),
            ],
        )
        (self.root / "mini-bf16.eosn").write_bytes(b"changed")
        with patch.object(
            mini,
            "evaluate",
            return_value=[dict(correct=True, seconds=1, finish_reason="stop")],
        ):
            with self.assertRaisesRegex(ValueError, "stale or changed"):
                mini.compare("unused", self.root)


if __name__ == "__main__":
    unittest.main()
