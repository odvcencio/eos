"""Offline checks for the standalone 563k notebook, data path and reports."""

import base64
import importlib.util
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import zipfile

import numpy as np

from compare_retrieval import compare
from make_word import (
    BUNDLED,
    CHECKPOINTS,
    FILES,
    PINNED,
    bundled_weights,
    notebook,
    package,
)
from word_report import balanced, binary_delta, inspect_rows
from word_run import PRESETS, commands

SOURCE = Path(__file__).resolve().parent


class ReportTests(unittest.TestCase):
    def test_paired_statistics(self):
        a = {"a": {"x": 0.4, "y": 1.0, "z": 0.6}, "b": {"one": 0.5}}
        b = {"a": {"x": 0.0, "y": 0.2, "z": 0.5}, "b": {"one": 1.0}}
        out = balanced({"original": b, "focus": a}, replicates=333)
        old = compare(a, b, n_boot=333)
        self.assertEqual(out["n"], 4)
        self.assertAlmostEqual(out["macro"]["focus"], old["macro"])
        pair = out["comparisons"]["focus-original"]
        self.assertAlmostEqual(pair["delta"], old["delta"])
        np.testing.assert_allclose(pair["ci95"], old["ci95"], atol=1e-12)
        self.assertEqual(pair["wins"], 1)
        result = binary_delta([0, 1, 1, 0], [1, 0, 0, 0])
        self.assertEqual(
            (result["gained"], result["lost"], result["delta"]), (2, 1, 0.25)
        )

    def test_bad_evidence(self):
        baseline = {"a": {"x": 0.0}}
        for bad in (
            {"a": {"y": 0.0}},
            {"b": {"x": 1.0}},
            {"a": {"x": math.nan}},
            {"a": {"x": 1.1}},
        ):
            with self.assertRaises(ValueError):
                balanced({"original": baseline, "other": bad}, replicates=2)
        with self.assertRaises(ValueError):
            inspect_rows({"t": {"per_query": {"x": 1.0}, "ndcg@10": 0.0, "queries": 1}})
        with self.assertRaises(ValueError):
            binary_delta([1, 1], [2, 0])


class WordRecipe(unittest.TestCase):
    def test_self_contained_notebook(self):
        shipped = SOURCE.parent / BUNDLED
        self.assertEqual(set(PINNED), set(CHECKPOINTS))
        self.assertEqual(notebook(package(SOURCE)), json.loads(shipped.read_bytes()))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.ipynb"
            marker = Path(tmp) / "executed"
            source = json.loads(shipped.read_bytes())
            cell = next(c for c in source["cells"] if c["id"] == "sources")
            cell["source"].insert(0, f"open({str(marker)!r}, 'w').close()\n")
            p.write_text(json.dumps(source))
            self.assertEqual(set(bundled_weights(p)), set(PINNED))
            self.assertFalse(marker.exists())

    def test_bundle_rejects_modified_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for file in CHECKPOINTS.values():
                p = root / file
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"unexpected")
            path = root / "fake.ipynb"
            path.write_text(json.dumps(notebook(package(SOURCE, root))))
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                bundled_weights(path)

    def test_only_public_files_and_reachable_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "private").write_text("must stay here")
            for name in CHECKPOINTS.values():
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"public checkpoint stand-in")
            data = package(SOURCE, root)
            self.assertEqual(package(SOURCE, root), data)
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                self.assertEqual(sorted(z.namelist()), sorted([*CHECKPOINTS, *FILES]))
                for name in FILES:
                    self.assertEqual(z.read(name), (SOURCE / name).read_bytes())
                    self.assertTrue(name.endswith((".py", ".json")))
            for preset in PRESETS:
                plan = list(commands(preset))
                self.assertTrue(all(c[0] in FILES or c[0] == "-c" for c in plan))
                if preset == "repack":
                    self.assertEqual(len(plan), 1)
                    self.assertEqual(plan[0][0], "word_export.py")
                else:
                    self.assertEqual(plan[-1][0], "check_word.py")
            cells = {
                c["id"]: "".join(c["source"])
                for c in notebook(data)["cells"]
                if c["cell_type"] == "code"
            }
            for i, s in cells.items():
                compile(s, i, "exec")
            setup = cells["sources"].replace('dir="/content"', f'dir="{root}"')
            # Test rejection before extraction or invoking a command.
            needle = base64.b64encode(data).decode("ascii")
            with self.assertRaisesRegex(ValueError, "payload changed"):
                exec(setup.replace(needle, "eA=="), {})
            with self.assertRaises(ValueError):
                list(commands("private"))


@unittest.skipUnless(importlib.util.find_spec("tokenizers"), "requires tokenizers")
class PortableTests(unittest.TestCase):
    def test_prefix_preserves_unicode_ids(self):
        from word_portable import expand_vocabulary, VERSION
        from word_export import prefix_code

        words = ["東", "東京", "東北", "a", "##ing", "!", "東京駅"] + [
            f"z{i}" for i in range(8185)
        ]
        src = {"model": {"vocab": words}}
        data = json.loads(prefix_code(json.dumps(src).encode()))
        self.assertEqual(expand_vocabulary(data["model"], VERSION), words)
        for raw in ["Z" + "A" * 8191, "A" * 8191, "a" * 8192]:
            with self.assertRaises(ValueError):
                expand_vocabulary({"vocab": words[:], "prefixes": raw}, VERSION)

    def test_rotation_table(self):
        from word_portable import read_cues

        def data(angle, *ids):
            return struct.pack("<f" + "I" * len(ids), angle, *ids)

        self.assertEqual(
            read_cues(data(0.75, 5, 5 * 8192 + 6)), (0.75, {5, 5 * 8192 + 6})
        )
        for bad in (
            b"",
            data(0.6),
            data(0, 7),
            data(math.nan, 7),
            data(0.5, 0),
            data(0.5, 7, 6),
            data(0.5, 8, 8),
            data(0.5, 2 * 8192 + 7),
            data(0.5, 6 * 8192 + 1),
            data(0.5, 1 << 26),
        ):
            with self.assertRaises(ValueError):
                read_cues(bad)
