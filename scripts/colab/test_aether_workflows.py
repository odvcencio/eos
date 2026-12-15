"""Run the actual Eusocia graphs with recording drivers and no GPU."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


RUNNER = (
    ["buckley", "eusocia"]
    if shutil.which("buckley")
    else ["eusocia"]
    if shutil.which("eusocia")
    else []
)
RECORDER = """import json, sys
from pathlib import Path
argv = sys.argv[1:]
if Path(sys.argv[0]).stem == "aether_swarm_run":
    assert argv.pop(0) == "--start"
    assert argv[-6:] == ["--job", "queue_depth", "8", "--job", "retry_limit", "3"]
    del argv[-6:]
if Path(sys.argv[0]).stem == "aether_swarm_batch":
    assert argv[:2] == ["--start", "--benchmark"]
    baseline = argv[argv.index("--pair")+1] == "/content/parent"
    assert argv[-6:-2] == (["--size","1","--size","4"] if baseline else ["--size","4","--size","1"])
    argv[:2] = ["--stage","baseline" if baseline else "candidate"]
args = dict(zip(argv[::2], argv[1::2], strict=True))
args.setdefault("--stage", Path(sys.argv[0]).stem)
with open("calls.jsonl", "a") as out:
    print(json.dumps(args), file=out)
if args["--stage"] == Path("fail").read_text():
    sys.exit(19)
"""


@unittest.skipUnless(RUNNER, "requires Buckley or standalone Eusocia")
class AetherWorkflowTest(unittest.TestCase):
    def exercise(self, model, driver, stages, values):
        source = Path(__file__).resolve().with_name(f"aether_{model}.eus")
        params = [arg for k, v in values.items() for arg in ("--param", f"{k}={v}")]
        check = subprocess.run(
            [*RUNNER, "check", "--format", "json", *params, str(source)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        diagnostics = json.loads(check.stdout)
        self.assertTrue(diagnostics["valid"])
        self.assertFalse(diagnostics["diagnostics"])
        for failure in ["", *stages]:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                folder = root / "scripts/colab"
                folder.mkdir(parents=True)
                for filename in [driver] if isinstance(driver, str) else driver:
                    (folder / filename).write_text(RECORDER)
                (root / "fail").write_text(failure)
                proc = subprocess.run(
                    [
                        *RUNNER,
                        "run",
                        "--dir",
                        str(root),
                        "--backend",
                        "json",
                        "--no-cache",
                        "--format",
                        "json",
                        *params,
                        str(source),
                    ],
                    text=True,
                    capture_output=True,
                    timeout=30,
                )
                self.assertEqual(proc.returncode == 0, not failure, proc.stderr)
                result = json.loads(proc.stdout)
                self.assertEqual(result["succeeded"], not failure)
                calls = [
                    json.loads(row)
                    for row in (root / "calls.jsonl").read_text().splitlines()
                ]
                expected = stages[: stages.index(failure) + 1] if failure else stages
                self.assertEqual([c["--stage"] for c in calls], expected)
                for call in calls:
                    for key, value in values.items():
                        self.assertEqual(call["--" + key], str(value))
                if model == "speed":
                    self.assertEqual(
                        calls[0]["--arms"], "base,batch2,batch4,batch8,batch16"
                    )
                    if not failure:
                        self.assertEqual(
                            calls[1]["--adapter"], "/content/aether-mini/mini-q4.eosn"
                        )

    def test_speed(self):
        stages = ["aether_max_speed", "aether_mini_speed"]
        self.exercise(
            "speed", [s + ".py" for s in stages], stages, dict(eos="/bin/eos")
        )

    def test_swarm(self):
        stages = ["aether_swarm", "aether_mini_worker", "aether_swarm_run"]
        self.exercise(
            "swarm", [s + ".py" for s in stages], stages, dict(eos="/bin/eos test")
        )

    def test_continue_swarm(self):
        self.exercise(
            "swarm_continue",
            ["aether_swarm_continue.py", "aether_swarm_batch.py"],
            ["controller", "worker", "evaluate", "baseline", "candidate"],
            dict(eos="/bin/eos test"),
        )

    def test_mini(self):
        self.exercise(
            "mini",
            "aether_mini_continue.py",
            ["train", "evaluate"],
            dict(
                eos="/bin/eos",
                parent="/content/pilot 32",
                root="/content/next",
                steps=448,
            ),
        )

    def test_max(self):
        self.exercise(
            "max",
            "aether_max_expand.py",
            ["prepare", "trace", "fit", "evaluate"],
            dict(
                eos="/bin/eos",
                control="/content/control/adapter.json",
                cache="/content/max",
                out="/content/test ; echo ignored",
            ),
        )
