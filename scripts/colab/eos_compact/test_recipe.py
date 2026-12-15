"""Small, offline checks for the public recipe and notebook boundary."""

from contextlib import chdir
import ast
import shlex
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bundle import build, embedder
from export import archive, checked, files
from make_notebook import notebook, source_zip
from run import FILES, Step, execute, plan, select_steps
from unpack import unpack


class RecipeTests(unittest.TestCase):
    def test_isolation(self):
        for research in [False, True]:
            emb = list(plan("embedder", research))
            lm = list(plan("language", research))
            self.assertEqual(emb + lm, list(plan("both", research)))
            self.assertFalse(any("needle" in s.command or "pretrain.py" in s.command for s in emb))
            self.assertFalse(any("retrieval" in s.command or "vectors.py" in s.command for s in lm))
            self.assertEqual(len({s.name for s in emb + lm}), len(emb + lm))
            for step in emb + lm:
                self.assertIn(step.command.split()[0], FILES)
            self.assertFalse(any("adapter" in name for name in files("embedder", research)))
            self.assertFalse(any("retrieval" in name for name in files("language", research)))

    def test_recipe_graph(self):
        # Parse definitions on the CPU without importing any training module.
        root = Path(__file__).resolve().parent
        sources = {p.stem: p.name for p in root.glob("*.py")}
        self.assertEqual(len(FILES), len(set(FILES)))
        options = {}
        for file in FILES:
            if not file.endswith(".py"):
                continue
            tree = ast.parse((root / file).read_bytes(), filename=file)
            flags = set()
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "add_argument"
                ):
                    flags.update(
                        a.value
                        for a in node.args
                        if isinstance(a, ast.Constant) and isinstance(a.value, str)
                    )
                if isinstance(node, ast.ImportFrom) and node.module in sources:
                    self.assertIn(sources[node.module], FILES)
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in sources:
                            self.assertIn(sources[alias.name], FILES)
            options[file] = flags
        for mode in [(False, False), (True, False), (False, True)]:
            written = set()
            for step in plan("both", *mode):
                argv = shlex.split(step.command)
                self.assertIn(argv[0], options)
                self.assertTrue(
                    {v.split("=")[0] for v in argv if v.startswith("--")} <= options[argv[0]], step.name
                )
                self.assertFalse(written.intersection(step.outputs), step.name)
                self.assertEqual(len(step.outputs), len(set(step.outputs)))
                for item in step.outputs:
                    self.assertFalse(Path(item).is_absolute() or ".." in Path(item).parts)
                written.update(step.outputs)
            names = list(files("both", *mode))
            self.assertEqual(len(names), len(set(names)))

    def test_compact_plan(self):
        stages = list(plan("both", compact_only=True))
        names = [x.name for x in stages]
        self.assertEqual(len(names), len(set(names)))
        self.assertLess(names.index("small-calendar"), names.index("calibration"))
        self.assertLess(names.index("calibration"), names.index("calibrate-small"))
        self.assertLess(names.index("train-news"), names.index("train-review"))
        self.assertNotIn("extended", names)
        self.assertNotIn("embed-initialize", names)
        for group in ("language", "embedder", "both"):
            outputs = {p for step in plan(group, compact_only=True) for p in step.outputs}
            exported = set(files(group, False, True))
            for path in exported:
                if not (path in FILES or path.startswith(("progress/", "examples/"))):
                    self.assertIn(path, outputs)
            if group != "embedder":
                self.assertIn("updated/adapters/elements/adapter_model.safetensors", exported)
                self.assertIn("plain_review/adapters/review/needle_spec.json", exported)
                self.assertIn("reports/plain/plain_fresh.json", exported)
            if group != "language":
                self.assertIn("wide_planes/32768/full-vectors-512-q1.pyz", exported)
        for wanted in ("pretrain pretrain", "unknown"):
            with self.assertRaises(ValueError):
                list(select_steps(stages, wanted))

    def test_failed_and_changed_runs(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            state = Path("progress")
            state.mkdir()
            step = Step("learn", "fake.py", ("params",), "last.pt")
            command = Path("fake.py")
            command.write_text("raise SystemExit(1)")
            with self.assertRaises(subprocess.CalledProcessError):
                execute(step, state, "v1")
            self.assertFalse((state / "learn.json").exists())
            Path("last.pt").write_text("prior")
            with self.assertRaises(ValueError):
                execute(step, state, "v2")
            command.write_text(
                "import sys, pathlib; assert '--resume' in sys.argv; "
                "pathlib.Path('params').write_text('complete')"
            )
            execute(step, state, "v1")
            command.write_text("raise AssertionError('should not rerun')")
            execute(step, state, "v1")
            with self.assertRaises(ValueError):
                execute(step, state, "v2")
            Path("params").write_text("changed")
            with self.assertRaises(ValueError):
                execute(step, state, "v1")

    def test_unfinished_bank(self):
        with tempfile.TemporaryDirectory() as folder, chdir(folder):
            stage = Step("addon", "train_addon.py --out bank", ("bank/value",))
            script = Path("train_addon.py")
            setup = "import sys, pathlib; p=pathlib.Path(sys.argv[-1]); p.mkdir(); "
            script.write_text(setup + "raise SystemExit(1)")
            with self.assertRaises(subprocess.CalledProcessError):
                execute(stage, Path("."), "a")
            self.assertFalse(Path("bank").exists())
            script.write_text(setup + "(p/'value').write_text('done')")
            execute(stage, Path("."), "a")
            self.assertTrue(Path("bank/value").exists())

    def test_notebook(self):
        root = Path(__file__).resolve().parent
        payload = source_zip(root)
        self.assertEqual(payload, source_zip(root))
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(sorted(FILES), archive.namelist())
            self.assertNotIn("verify_retrieval.py", archive.namelist())
            self.assertNotIn("time_cpu.py", archive.namelist())
        book = notebook(payload)
        with tempfile.TemporaryDirectory() as folder:
            scope = {}
            for cell in book["cells"]:
                if cell["cell_type"] != "code":
                    continue
                code = "".join(cell["source"])
                compile(code, cell["id"], "exec")
                if cell["id"] == "sources":
                    code = code.replace('Path("/content")', f"Path({folder!r})")
                    exec(code, scope)
                    exec(code, scope)
                    self.assertEqual(source_zip(scope["root"]), payload)
                    (scope["root"] / "lm.py").write_text("edited")
                    with self.assertRaises(FileExistsError):
                        exec(code, scope)

    def test_local_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "models"
            model.mkdir()
            for path in [
                model / "base.mll",
                model / "x.needle",
                model / "extra",
                root / "cli",
                root / "readme",
            ]:
                path.write_text(path.name)

            def create(name):
                return build(root / "cli", model, root / "readme", root / name)

            first = create("a.zip")
            self.assertEqual(first, create("b.zip"))
            self.assertEqual(
                set(first["files"]), {"eos-needle-lm", "bundle/base.mll", "bundle/x.needle", "README.md"}
            )
            with self.assertRaises(FileExistsError):
                create("a.zip")
            extra = root / "dates.needle"
            extra.write_bytes(b"new")

            def with_extra(*paths):
                return build(root / "cli", model, root / "readme", root / "plus.zip", extras=paths)

            link = root / "link.needle"
            link.symlink_to(extra)
            for paths in [(link,), (extra, extra), (model / "x.needle",), (root / "cli",)]:
                with self.assertRaises(ValueError):
                    with_extra(*paths)
            self.assertEqual(set(with_extra(extra)["files"]) - set(first["files"]), {"extras/dates.needle"})
            notes = root / "notes"
            notes.mkdir()
            for name in ("facts.needle", "choose.needle", "notes.jsonl.gz", "extra.needle"):
                (notes / name).write_text(name)
            with_notes = build(root / "cli", model, root / "readme", root / "notes.zip", notes)
            self.assertEqual(
                set(with_notes["files"]) - set(first["files"]),
                {"notes/facts.needle", "notes/choose.needle", "notes/notes.jsonl.gz"},
            )
            (notes / "verify.needle").write_bytes(b"selective")
            readers = build(root / "cli", model, root / "readme", root / "three.zip", notes)
            self.assertEqual(set(readers["files"]) - set(with_notes["files"]), {"notes/verify.needle"})
            (notes / "facts.needle").unlink()
            (notes / "facts.needle").symlink_to("choose.needle")
            with self.assertRaises(ValueError):
                build(root / "cli", model, root / "readme", root / "invalid.zip", notes)
            (model / "y.needle").symlink_to("x.needle")
            with self.assertRaises(ValueError):
                create("c.zip")
            self.assertFalse((root / "c.zip").exists())

    def test_embedder_bundle(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            for f in ("cli", "readme", "small.pyz", "large.pyz"):
                (p / f).write_bytes(f.encode())

            def create(name, packs):
                return embedder(p / "cli", [p / x for x in packs], p / "readme", p / name)

            names = ["small.pyz", "large.pyz"]
            a = create("a.zip", names)
            self.assertEqual(a, create("b.zip", reversed(names)))
            self.assertEqual(set(a["files"]), {"eos-omni", "README.md", *names})
            with self.assertRaises(ValueError):
                create("c.zip", names * 2)
            with self.assertRaises(ValueError):
                create("c.zip", [])
            with self.assertRaises(FileExistsError):
                create("a.zip", names)
            self.assertFalse((p / "c.zip").exists())

    def test_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "report").write_text("ok")
            (root / "alias").symlink_to("report")
            for name in ["../test", "/etc/hosts", "alias"]:
                with self.assertRaises(ValueError):
                    checked(root, name)
            archive(root, root / "x.zip", ["report"])
            self.assertEqual(unpack(root / "x.zip", root / "restored"), 1)
            self.assertEqual((root / "restored" / "report").read_text(), "ok")
            with self.assertRaises(FileExistsError):
                unpack(root / "x.zip", root / "restored")
            for name in ["../out", "/absolute", "wrong-hash", "a\\b", "C:secret"]:
                with zipfile.ZipFile(root / "invalid.zip", "w") as bad:
                    bad.writestr(name, "contents")
                    bad.writestr("manifest.json", json.dumps({name: "0" * 64}))
                with self.assertRaises(ValueError):
                    unpack(root / "invalid.zip", root / "bad")
                self.assertFalse((root / "bad").exists())
            with zipfile.ZipFile(root / "x.zip") as z:
                self.assertEqual(set(z.namelist()), {"report", "manifest.json"})
                self.assertEqual(len(json.loads(z.read("manifest.json"))["report"]), 64)


if __name__ == "__main__":
    unittest.main()
