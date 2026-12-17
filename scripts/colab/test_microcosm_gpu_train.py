"""Tests for scripts/colab/microcosm_gpu_train.eus and scripts/colab/microcosm_gpu_train.py."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
WORKFLOW_PATH = HERE / "microcosm_gpu_train.eus"
DRIVER_PATH = HERE / "microcosm_gpu_train.py"

_SPEC = importlib.util.spec_from_file_location("microcosm_gpu_train", DRIVER_PATH)
assert _SPEC and _SPEC.loader
driver = importlib.util.module_from_spec(_SPEC)
sys.modules["microcosm_gpu_train"] = driver
_SPEC.loader.exec_module(driver)

STAGES = ["acquire", "launch", "wait", "collect", "seal"]

RECORDING_STUB = """import json, sys
from pathlib import Path

argv = sys.argv[1:]
args = {}
i = 0
while i < len(argv):
    key = argv[i]
    val = argv[i + 1]
    args[key] = val
    i += 2

with open("calls.jsonl", "a", encoding="utf-8") as out:
    out.write(json.dumps(args) + "\\n")

fail_stage = Path("fail").read_text(encoding="utf-8").strip()
if args.get("--stage") == fail_stage:
    sys.exit(17)
"""


def _cp(argv: list[str], returncode: int = 0, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=argv, returncode=returncode, stdout=stdout, stderr=stderr)


class MicrocosmEusociaWorkflowTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which("eusocia"), "requires eusocia CLI")
    def test_fmt_check_and_explain(self) -> None:
        fmt = subprocess.run(
            ["eusocia", "fmt", "--check", str(WORKFLOW_PATH)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(fmt.returncode, 0, fmt.stderr)

        chk = subprocess.run(
            ["eusocia", "check", "--format", "json", str(WORKFLOW_PATH)],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        parsed = json.loads(chk.stdout)
        if isinstance(parsed, list):
            self.assertEqual(parsed, [])
        else:
            self.assertTrue(parsed.get("valid"), parsed)
            self.assertFalse(parsed.get("diagnostics"), parsed)

        exp = subprocess.run(
            ["eusocia", "explain", "--format", "json", str(WORKFLOW_PATH)],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        plan = json.loads(exp.stdout)
        self.assertEqual(plan["pipeline"], "microcosm_gpu_train")
        self.assertEqual(plan["node_count"], 5)
        wave_nodes = [w["nodes"][0] for w in plan["waves"]]
        self.assertEqual(
            wave_nodes,
            [
                "root.microcosm_gpu_train.acquire_gpu",
                "root.microcosm_gpu_train.stage_and_launch",
                "root.microcosm_gpu_train.wait_training",
                "root.microcosm_gpu_train.collect_and_release",
                "root.microcosm_gpu_train.seal_and_verify",
            ],
        )

    @unittest.skipUnless(shutil.which("eusocia"), "requires eusocia CLI")
    def test_graph_order_retries_and_fail_stop_gating(self) -> None:
        fast_eus_src = re.sub(
            r"retry \d+ backoff \d+[smh]",
            "retry 1 backoff 10ms",
            WORKFLOW_PATH.read_text(encoding="utf-8"),
        )
        params = [
            "--param", "session=test-sess",
            "--param", "gpus=H100,G4,A100",
            "--param", "min_vram_gib=38.0",
            "--param", "model_name=eos-microcosm-v6-xl",
            "--param", "poll_interval=7",
        ]
        for failure in ["", *STAGES]:
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                colab_dir = root / "scripts/colab"
                colab_dir.mkdir(parents=True)
                (colab_dir / "microcosm_gpu_train.py").write_text(RECORDING_STUB, encoding="utf-8")
                recipe = colab_dir / "microcosm_gpu_train.eus"
                recipe.write_text(fast_eus_src, encoding="utf-8")
                (root / "fail").write_text(failure, encoding="utf-8")

                proc = subprocess.run(
                    [
                        "eusocia",
                        "run",
                        "--dir",
                        str(root),
                        "--backend",
                        "json",
                        "--no-cache",
                        "--format",
                        "json",
                        *params,
                        str(recipe),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                self.assertEqual(proc.returncode == 0, not failure, proc.stderr)
                result = json.loads(proc.stdout)
                self.assertEqual(result["succeeded"], not failure)

                calls = [json.loads(line) for line in (root / "calls.jsonl").read_text(encoding="utf-8").splitlines()]
                called_stages = [c["--stage"] for c in calls]

                if not failure:
                    self.assertEqual(called_stages, STAGES)
                    for call in calls:
                        if "--session" in call:
                            self.assertEqual(call["--session"], "test-sess")
                    self.assertEqual(calls[0]["--gpus"], "H100,G4,A100")
                    self.assertEqual(calls[2]["--poll-interval"], "7")
                    self.assertEqual(calls[4]["--model-name"], "eos-microcosm-v6-xl")
                else:
                    idx = STAGES.index(failure)
                    expected_prefix = STAGES[:idx]
                    retries = 2 if failure in {"launch", "collect"} else 1
                    self.assertEqual(called_stages, expected_prefix + [failure] * retries)


class MicrocosmDriverUnitTest(unittest.TestCase):
    def _base_args(self, stage: str, root: Path, **overrides: object) -> argparse.Namespace:
        defaults: dict[str, object] = {
            "stage": stage,
            "session": "microcosm-a100-h100",
            "gpus": "H100,G4,A100",
            "min_vram_gib": 38.0,
            "auth": "adc",
            "high_mem": True,
            "trainer": str(root / "trainer.py"),
            "out_dir": str(root / "out"),
            "model_name": "eos-microcosm-v6-xl",
            "eos_repo": str(root / "eos"),
            "poll_interval": 0,
            "colab_bin": "colab",
            "cron_job": "",
            "eusocia_bin": "eusocia",
        }
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_parser_eos_repo_default_is_portable(self) -> None:
        args = driver.build_parser().parse_args(["--stage", "seal"])
        self.assertEqual(args.eos_repo, ".")

    def test_custom_v7_artifact_names_for_collect(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requested: list[str] = []
            def fake(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                if args[0] == "download":
                    requested.append(args[3])
                    Path(args[4]).write_bytes(b"ok")
                elif args[0] == "stop":
                    return _cp(args)
                elif args[0] == "sessions":
                    return _cp(args, stdout="[colab] No active sessions found")
                return _cp(args)
            with mock.patch.object(driver, "run_colab", side_effect=fake):
                self.assertEqual(driver.stage_collect(self._base_args("collect", root, raw_name="microcosm_v7_patch4_raw.bin", metrics_name="train_v7_patch4_metrics.json", grid_name="eval_v7_patch4_grid.png")), 0)
            self.assertEqual(requested[:3], ["/content/microcosm_v7_patch4_raw.bin", "/content/train_v7_patch4_metrics.json", "/content/eval_v7_patch4_grid.png"])

    def test_seal_accepts_custom_v7_artifact_names(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            (out / "microcosm_v7_patch4_raw.bin").write_bytes(b"raw")
            (out / "train_v7_patch4_metrics.json").write_text(json.dumps({"vram_gb": 40, "heldout_mean_psnr_db": 20}), encoding="utf-8")
            (out / "eval_v7_patch4_grid.png").write_bytes(b"png")
            repo = root / "eos"
            (repo / "cmd/eos").mkdir(parents=True)
            (repo / "cmd/eos/microcosm_cli.go").write_text("package main\n", encoding="utf-8")
            def fake_cmd(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                return _cp(argv, stdout=json.dumps({"ParityVerified": True}) + "\n")
            with mock.patch.object(driver, "run_cmd", side_effect=fake_cmd):
                self.assertEqual(driver.stage_seal(self._base_args("seal", root, eos_repo=str(repo), out_dir=str(out), raw_name="microcosm_v7_patch4_raw.bin", metrics_name="train_v7_patch4_metrics.json", grid_name="eval_v7_patch4_grid.png")), 0)

    def test_acquire_falls_back_from_h100_to_a100(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls: list[list[str]] = []

            def fake_run_colab(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                calls.append(args)
                if args[0] == "sessions":
                    return _cp(args, 0, "[colab] No active sessions found on server.\n")
                if args[0] == "new" and "H100" in args:
                    return _cp(args, 1, stderr="Quota exhausted for H100")
                if args[0] == "new" and "A100" in args:
                    return _cp(args, 0, "[colab] Session created")
                if args[0] == "exec":
                    return _cp(args, 0, 'GPU_PROBE_JSON:{"actual_gpu": "NVIDIA A100-SXM4-40GB", "vram_mib": 40960.0}\n')
                if args[0] == "stop":
                    return _cp(args, 0, "stopped")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_run_colab):
                rc = driver.stage_acquire(self._base_args("acquire", root, gpus="H100,A100"))

            self.assertEqual(rc, 0)
            lease = json.loads((root / "out/gpu_lease.json").read_text(encoding="utf-8"))
            self.assertEqual(lease["requested_gpu"], "A100")
            self.assertEqual(lease["actual_gpu"], "NVIDIA A100-SXM4-40GB")
            self.assertGreaterEqual(lease["vram_mib"], 38.0 * 1024)
            self.assertIn(["new", "-s", "microcosm-a100-h100", "--gpu", "A100"], calls)

    def test_acquire_rejects_downgrade_to_t4_and_stops_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stopped: list[str] = []

            def fake_run_colab(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                if args[0] == "sessions":
                    return _cp(args, 0, "[colab] No active sessions found on server.\n")
                if args[0] == "new":
                    return _cp(args, 0, "Session created")
                if args[0] == "exec":
                    return _cp(args, 0, 'GPU_PROBE_JSON:{"actual_gpu": "Tesla T4", "vram_mib": 15360.0}\n')
                if args[0] == "stop":
                    stopped.append(args[2])
                    return _cp(args, 0, "stopped")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_run_colab):
                rc = driver.stage_acquire(self._base_args("acquire", root))

            self.assertEqual(rc, 1)
            self.assertEqual(stopped, ["microcosm-a100-h100"] * 4)
            self.assertFalse((root / "out/gpu_lease.json").exists())

    def test_acquire_accepts_g4_blackwell_pro_6000(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls: list[list[str]] = []

            def fake_run_colab(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                calls.append(args)
                if args[0] == "sessions":
                    return _cp(args, 0, "[colab] No active sessions found on server.\n")
                if args[0] == "new" and "H100" in args:
                    return _cp(args, 124, stderr="command timed out after 45.0s")
                if args[0] == "new" and "G4" in args:
                    return _cp(args, 0, "Session created")
                if args[0] == "exec":
                    return _cp(
                        args,
                        0,
                        'GPU_PROBE_JSON:{"actual_gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition", "vram_mib": 97887.0}\n',
                    )
                if args[0] == "stop":
                    return _cp(args, 0, "stopped")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_run_colab):
                rc = driver.stage_acquire(self._base_args("acquire", root))

            self.assertEqual(rc, 0)
            lease = json.loads((root / "out/gpu_lease.json").read_text(encoding="utf-8"))
            self.assertEqual(lease["requested_gpu"], "G4")
            self.assertIn("PRO 6000", lease["actual_gpu"].upper())
            self.assertGreaterEqual(lease["vram_mib"], 90000.0)

    def test_acquire_tries_standard_a100_before_high_mem_and_sets_retry_env(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            new_calls: list[tuple[list[str], dict[str, str] | None]] = []

            def fake_run_colab(args: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
                if args[0] == "sessions":
                    return _cp(args, 0, "[colab] No active sessions found on server.\n")
                if args[0] == "new":
                    new_calls.append((args, kw.get("extra_env")))  # type: ignore[arg-type]
                    if "A100" in args and "--high-mem" in args:
                        return _cp(args, 0, "Session created")
                    return _cp(args, 124, stderr="command timed out after 75.0s")
                if args[0] == "exec":
                    return _cp(args, 0, 'GPU_PROBE_JSON:{"actual_gpu": "NVIDIA A100-SXM4-80GB", "vram_mib": 81920.0}\n')
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_run_colab):
                rc = driver.stage_acquire(self._base_args("acquire", root))

            self.assertEqual(rc, 0)
            self.assertEqual(
                [c[0] for c in new_calls],
                [
                    ["new", "-s", "microcosm-a100-h100", "--gpu", "H100"],
                    ["new", "-s", "microcosm-a100-h100", "--gpu", "G4"],
                    ["new", "-s", "microcosm-a100-h100", "--gpu", "A100"],
                    ["new", "-s", "microcosm-a100-h100", "--gpu", "A100", "--high-mem"],
                ],
            )
            self.assertTrue(all(env == {"COLAB_CLI_ASSIGN_RETRIES": "1", "COLAB_CLI_RETRY_BACKOFF": "3"} for _, env in new_calls))
            lease = json.loads((root / "out/gpu_lease.json").read_text(encoding="utf-8"))
            self.assertEqual(lease["requested_gpu"], "A100")
            self.assertTrue(lease["high_mem"])

    def test_session_in_output_matches_colab_brackets(self) -> None:
        sample = "[microcosm-a100-h100] gpu-a100-s-usc1c0-ltr1pa3ye5a9 | Hardware: A100 | Shape: Standard | Variant: GPU\n"
        self.assertTrue(driver.session_in_output("microcosm-a100-h100", sample))
        self.assertFalse(driver.session_in_output("microcosm-a100", sample))
        self.assertFalse(driver.session_in_output("microcosm-a100-h100", "[?] gpu-a100-s | Hardware: A100\n"))

    def test_acquire_adopts_orphan_browser_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sessions_calls = [0]

            def fake_run_colab(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                if args[0] == "sessions":
                    sessions_calls[0] += 1
                    if sessions_calls[0] == 1:
                        return _cp(args, 0, "[?] gpu-a100-s-123 | Hardware: A100 | Shape: Standard | Variant: GPU\n")
                    return _cp(args, 0, "[microcosm-a100-h100] gpu-a100-s-123 | Hardware: A100 | Shape: Standard | Variant: GPU\n")
                if args[0] == "exec":
                    return _cp(args, 0, 'GPU_PROBE_JSON:{"actual_gpu": "NVIDIA A100-SXM4-40GB", "vram_mib": 40960.0}\n')
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_run_colab), mock.patch.object(
                driver, "adopt_orphan_gpu_session", return_value=(True, "ADOPTED gpu-a100-s-123 -> microcosm-a100-h100")
            ) as mock_adopt:
                rc = driver.stage_acquire(self._base_args("acquire", root))

            self.assertEqual(rc, 0)
            mock_adopt.assert_called_once()
            lease = json.loads((root / "out/gpu_lease.json").read_text(encoding="utf-8"))
            self.assertTrue(lease["reused"])
            self.assertEqual(lease["actual_gpu"], "NVIDIA A100-SXM4-40GB")

    def test_acquire_reuses_existing_h100_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls: list[list[str]] = []

            def fake_run_colab(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                calls.append(args)
                if args[0] == "sessions":
                    return _cp(args, 0, "[microcosm-a100-h100] gpu-h100-s-xyz | Hardware: H100 | Shape: Standard | Variant: GPU\n")
                if args[0] == "exec":
                    return _cp(args, 0, 'GPU_PROBE_JSON:{"actual_gpu": "NVIDIA H100 80GB HBM3", "vram_mib": 81559.0}\n')
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_run_colab):
                rc = driver.stage_acquire(self._base_args("acquire", root, gpus="H100,A100"))

            self.assertEqual(rc, 0)
            self.assertFalse(any(c[0] == "new" for c in calls))
            lease = json.loads((root / "out/gpu_lease.json").read_text(encoding="utf-8"))
            self.assertTrue(lease["reused"])
            self.assertEqual(lease["actual_gpu"], "NVIDIA H100 80GB HBM3")

    def test_launch_uploads_and_spawns_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            trainer = root / "trainer.py"
            trainer.write_text("print('hi')\n", encoding="utf-8")

            calls: list[list[str]] = []

            def fake_launch_run(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                calls.append(args)
                if args[0] == "exec" and len(calls) == 1:
                    return _cp(args, 0, json.dumps({"running": False, "pids": [], "done": False, "error": "", "log_lines": 0, "tail": ""}))
                if args[0] == "upload":
                    return _cp(args, 0, "uploaded")
                if args[0] == "exec":
                    return _cp(args, 0, "LAUNCHED_PID=4242\n")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_launch_run):
                rc = driver.stage_launch(self._base_args("launch", root, trainer=str(trainer)))

            self.assertEqual(rc, 0)
            self.assertTrue(any(c[0] == "upload" and c[4] == "/content/train_microcosm.py" for c in calls))
            launch_info = json.loads((root / "out/launch.json").read_text(encoding="utf-8"))
            self.assertEqual(launch_info["pid"], 4242)

            calls_idemp: list[list[str]] = []

            def fake_running_run(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                calls_idemp.append(args)
                return _cp(args, 0, json.dumps({"running": True, "pids": ["4242 python3 -u /content/train_microcosm.py"], "done": False, "error": "", "log_lines": 5, "tail": "step 0"}))

            with mock.patch.object(driver, "run_colab", side_effect=fake_running_run):
                rc2 = driver.stage_launch(self._base_args("launch", root, trainer=str(trainer)))

            self.assertEqual(rc2, 0)
            self.assertEqual(len(calls_idemp), 1)
            self.assertFalse(any(c[0] == "upload" for c in calls_idemp))

    def test_wait_done_and_error_stops_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            polls = [
                json.dumps({"running": True, "pids": ["4242"], "done": False, "error": "", "log_lines": 10, "tail": "step 500"}),
                json.dumps({"running": False, "pids": [], "done": True, "error": "", "log_lines": 30, "tail": "TRAINING_V6_COMPLETE"}),
            ]

            def fake_done(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                if args[0] == "exec":
                    return _cp(args, 0, polls.pop(0) + "\n")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "_probe_remote_training_state", wraps=driver._probe_remote_training_state) as probe, mock.patch.object(driver, "run_colab", side_effect=fake_done):
                rc = driver.stage_wait(self._base_args("wait", root, done_name="DONE_V7", error_name="ERROR_V7"), sleep_fn=lambda _s: None)
            self.assertEqual(rc, 0)
            self.assertEqual(probe.call_args_list[0].kwargs["done_name"], "DONE_V7")
            self.assertEqual(probe.call_args_list[0].kwargs["error_name"], "ERROR_V7")

            stopped: list[str] = []

            def fake_err(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                if args[0] == "exec":
                    return _cp(args, 0, json.dumps({"running": False, "pids": [], "done": False, "error": "CUDA OOM", "log_lines": 20, "tail": "RuntimeError"}))
                if args[0] == "stop":
                    stopped.append(args[2])
                    return _cp(args, 0, "stopped")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_err):
                rc2 = driver.stage_wait(self._base_args("wait", root), sleep_fn=lambda _s: None)
            self.assertEqual(rc2, 1)
            self.assertEqual(stopped, ["microcosm-a100-h100"])

    def test_collect_downloads_and_always_stops_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls: list[list[str]] = []

            def fake_ok(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                calls.append(args)
                if args[0] == "download":
                    Path(args[4]).write_bytes(b"artifact")
                    return _cp(args, 0, "downloaded")
                if args[0] == "stop":
                    return _cp(args, 0, "stopped")
                if args[0] == "sessions":
                    return _cp(args, 0, "[colab] No active sessions found on server.\n")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_ok):
                rc = driver.stage_collect(self._base_args("collect", root))

            self.assertEqual(rc, 0)
            self.assertTrue((root / "out/microcosm_v6_raw.bin").is_file())
            self.assertTrue((root / "out/train_v6_metrics.json").is_file())
            self.assertTrue((root / "out/eval_v6_grid.png").is_file())
            self.assertIn(["stop", "-s", "microcosm-a100-h100"], calls)

            stop_on_exc: list[list[str]] = []

            def fake_raise(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                stop_on_exc.append(args)
                if args[0] == "download":
                    raise RuntimeError("network reset")
                if args[0] == "stop":
                    return _cp(args, 0, "stopped")
                if args[0] == "sessions":
                    return _cp(args, 0, "[colab] No active sessions found on server.\n")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_raise):
                with self.assertRaises(RuntimeError):
                    driver.stage_collect(self._base_args("collect", root))
            self.assertIn(["stop", "-s", "microcosm-a100-h100"], stop_on_exc)

    def test_collect_keep_session_preserves_vm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            calls: list[list[str]] = []

            def fake_ok(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                calls.append(args)
                if args[0] == "download":
                    Path(args[4]).write_bytes(b"artifact")
                    return _cp(args, 0, "downloaded")
                if args[0] == "stop":
                    raise AssertionError("stop must not be called when keep_session=True")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_ok):
                rc = driver.stage_collect(self._base_args("collect", root, keep_session=True))

            self.assertEqual(rc, 0)
            self.assertTrue((root / "out/microcosm_v6_raw.bin").is_file())
            self.assertTrue((root / "out/train_v6_metrics.json").is_file())
            self.assertTrue((root / "out/eval_v6_grid.png").is_file())
            self.assertFalse(any(c[0] == "stop" for c in calls))

    def test_seal_validates_metrics_seals_quants_and_checks_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir(parents=True)
            (out_dir / "microcosm_v6_raw.bin").write_bytes(b"RAW")
            (out_dir / "eval_v6_grid.png").write_bytes(b"PNG")
            (out_dir / "train_v6_metrics.json").write_text(
                json.dumps({"vram_gb": 40.0, "heldout_mean_psnr_db": 18.5}),
                encoding="utf-8",
            )
            eos_repo = root / "eos"
            (eos_repo / "cmd/eos").mkdir(parents=True)
            (eos_repo / "cmd/eos/microcosm_cli.go").write_text("package main\n", encoding="utf-8")

            seen_cmds: list[list[str]] = []

            def fake_seal_cmd(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(argv)
                quant = argv[argv.index("--quant") + 1]
                out_mll = argv[argv.index("--out") + 1]
                return _cp(argv, 0, json.dumps({"OutPath": out_mll, "QuantDType": quant, "ParityVerified": True}))

            with mock.patch.object(driver, "run_cmd", side_effect=fake_seal_cmd):
                rc = driver.stage_seal(self._base_args("seal", root, eos_repo=str(eos_repo)))

            self.assertEqual(rc, 0)
            self.assertEqual([c[c.index("--quant") + 1] for c in seen_cmds], ["f32", "q8", "q4"])
            self.assertNotIn("--name", seen_cmds[0])
            manifest = json.loads((out_dir / "seal_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(set(manifest["artifacts"].keys()), {"f32", "q8", "q4"})

            def fake_bad_parity(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                return _cp(argv, 0, json.dumps({"QuantDType": "f32", "ParityVerified": False}))

            with mock.patch.object(driver, "run_cmd", side_effect=fake_bad_parity):
                rc_bad = driver.stage_seal(self._base_args("seal", root, eos_repo=str(eos_repo)))
            self.assertEqual(rc_bad, 1)

    def test_seal_pauses_cron_only_on_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir(parents=True)
            (out_dir / "microcosm_v6_raw.bin").write_bytes(b"RAW")
            (out_dir / "eval_v6_grid.png").write_bytes(b"PNG")
            (out_dir / "train_v6_metrics.json").write_text(
                json.dumps({"vram_gb": 80.0, "heldout_mean_psnr_db": 20.1}),
                encoding="utf-8",
            )
            eos_repo = root / "eos"
            (eos_repo / "cmd/eos").mkdir(parents=True)
            (eos_repo / "cmd/eos/microcosm_cli.go").write_text("package main\n", encoding="utf-8")

            seen_bad: list[list[str]] = []

            def fake_bad(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                seen_bad.append(argv)
                return _cp(argv, 0, json.dumps({"QuantDType": "f32", "ParityVerified": False}))

            with mock.patch.object(driver, "run_cmd", side_effect=fake_bad):
                rc_bad = driver.stage_seal(
                    self._base_args("seal", root, eos_repo=str(eos_repo), cron_job="microcosm-gpu")
                )
            self.assertEqual(rc_bad, 1)
            self.assertFalse(any(c[:3] == ["eusocia", "cron", "pause"] for c in seen_bad))

            seen_ok: list[list[str]] = []

            def fake_ok(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                seen_ok.append(argv)
                if argv[:3] == ["eusocia", "cron", "pause"]:
                    return _cp(argv, 0, "paused")
                quant = argv[argv.index("--quant") + 1]
                out_mll = argv[argv.index("--out") + 1]
                return _cp(argv, 0, json.dumps({"OutPath": out_mll, "QuantDType": quant, "ParityVerified": True}))

            with mock.patch.object(driver, "run_cmd", side_effect=fake_ok):
                rc_ok = driver.stage_seal(
                    self._base_args("seal", root, eos_repo=str(eos_repo), cron_job="microcosm-gpu")
                )
            self.assertEqual(rc_ok, 0)
            self.assertIn(["eusocia", "cron", "pause", "microcosm-gpu"], seen_ok)

    def test_acquire_refuses_and_pauses_cron_if_already_sealed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_dir = root / "out"
            out_dir.mkdir(parents=True)
            (out_dir / "seal_manifest.json").write_text(
                json.dumps(
                    {
                        "artifacts": {
                            "f32": {"ParityVerified": True},
                            "q8": {"ParityVerified": True},
                            "q4": {"ParityVerified": True},
                        }
                    }
                ),
                encoding="utf-8",
            )
            seen_cmds: list[list[str]] = []

            def fake_cmd(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(argv)
                return _cp(argv, 0, "paused")

            with mock.patch.object(driver, "run_cmd", side_effect=fake_cmd), mock.patch.object(
                driver, "run_colab", side_effect=AssertionError("colab must not be called when already sealed")
            ):
                rc = driver.stage_acquire(self._base_args("acquire", root, cron_job="microcosm-gpu"))

            self.assertEqual(rc, 1)
            self.assertEqual(seen_cmds, [["eusocia", "cron", "pause", "microcosm-gpu"]])

    def test_acquire_preserves_existing_session_on_transient_probe_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stopped: list[str] = []
            probes = [0]

            def fake_retry_recovers(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                if args[0] == "sessions":
                    return _cp(args, 0, "[microcosm-v7-patch4] gpu-a100-s-123 | Hardware: A100 | Shape: Standard | Variant: GPU\n")
                if args[0] == "exec":
                    probes[0] += 1
                    if probes[0] == 1:
                        return _cp(args, 1, stderr="transient kernel timeout")
                    return _cp(args, 0, 'GPU_PROBE_JSON:{"actual_gpu": "NVIDIA A100-SXM4-40GB", "vram_mib": 40960.0}\n')
                if args[0] == "stop":
                    stopped.append(args[2])
                    return _cp(args, 0, "stopped")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_retry_recovers):
                rc_ok = driver.stage_acquire(
                    self._base_args("acquire", root, session="microcosm-v7-patch4", gpus="H100,G4,A100"),
                    sleep_fn=lambda _s: None,
                )

            self.assertEqual(rc_ok, 0)
            self.assertEqual(probes[0], 2)
            self.assertEqual(stopped, [])
            lease = json.loads((root / "out/gpu_lease.json").read_text(encoding="utf-8"))
            self.assertTrue(lease["reused"])
            self.assertEqual(lease["actual_gpu"], "NVIDIA A100-SXM4-40GB")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            stopped_fail: list[str] = []
            new_calls: list[list[str]] = []

            def fake_both_fail(args: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                if args[0] == "sessions":
                    return _cp(args, 0, "[microcosm-v7-patch4] gpu-a100-s-123 | Hardware: A100 | Shape: Standard | Variant: GPU\n")
                if args[0] == "exec":
                    return _cp(args, 1, stderr="kernel busy")
                if args[0] == "stop":
                    stopped_fail.append(args[2])
                    return _cp(args, 0, "stopped")
                if args[0] == "new":
                    new_calls.append(args)
                    return _cp(args, 1, stderr="should not allocate")
                raise AssertionError(f"unexpected colab call: {args}")

            with mock.patch.object(driver, "run_colab", side_effect=fake_both_fail):
                rc_fail = driver.stage_acquire(
                    self._base_args("acquire", root, session="microcosm-v7-patch4", gpus="H100,G4,A100"),
                    sleep_fn=lambda _s: None,
                )

            self.assertEqual(rc_fail, 1)
            self.assertEqual(stopped_fail, [])
            self.assertEqual(new_calls, [])
            self.assertFalse((root / "out/gpu_lease.json").exists())

    def test_acquire_falls_back_on_timeout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            seen_cmds: list[list[str]] = []

            def fake_subprocess_run(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
                seen_cmds.append(argv)
                sub = argv[3:]
                if sub[0] == "sessions":
                    return _cp(argv, 0, "[colab] No active sessions found on server.\n")
                if sub[0] == "new" and "H100" in sub:
                    raise subprocess.TimeoutExpired(cmd=argv, timeout=90.0, output=b"", stderr=b"connect wait")
                if sub[0] == "new" and "A100" in sub:
                    return _cp(argv, 0, "Session created")
                if sub[0] == "exec":
                    return _cp(argv, 0, 'GPU_PROBE_JSON:{"actual_gpu": "NVIDIA A100-SXM4-40GB", "vram_mib": 40960.0}\n')
                raise AssertionError(f"unexpected subprocess call: {argv}")

            with mock.patch.object(driver.subprocess, "run", side_effect=fake_subprocess_run):
                rc = driver.stage_acquire(self._base_args("acquire", root, gpus="H100,A100"))

            self.assertEqual(rc, 0)
            self.assertFalse(any(len(c) > 3 and c[3] == "stop" for c in seen_cmds))
            lease = json.loads((root / "out/gpu_lease.json").read_text(encoding="utf-8"))
            self.assertEqual(lease["requested_gpu"], "A100")
            self.assertEqual(lease["actual_gpu"], "NVIDIA A100-SXM4-40GB")


if __name__ == "__main__":
    unittest.main()
