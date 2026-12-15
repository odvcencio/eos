import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import aether_max_speed as speed


def response():
    return [
        b'data: {"choices":[{"text":"hello"}]}',
        b'',
        b'data: {"choices":[{"text":" there"}]}',
        b'data: {"choices":[{"text":"","finish_reason":"length"}],'
        b'"usage":{"prompt_tokens":7,"completion_tokens":5}}',
        b'data: [DONE]',
    ]


class SpeedTest(unittest.TestCase):
    def test_flags(self):
        args = argparse.Namespace(eos="/content/eos", cache="/content/max", dflash="/content/draft")
        for arm in speed.ARMS:
            cmd = speed.command(args, arm)
            def flag(key):
                return cmd[cmd.index("--qwen4-" + key) + 1]
            self.assertEqual(flag("expert-format"), "tq3")
            self.assertEqual(flag("expert-storage"), "gpu")
            self.assertEqual(flag("expert-uva-banks"), "0")
            self.assertEqual(flag("expert-uva-layers"), "0")
            self.assertEqual(flag("kv-format"), "fp16" if arm == "fp16" else "q4")
            self.assertEqual(flag("max-batch"), arm.removeprefix("batch") if arm.startswith("batch") else "1")
            self.assertEqual("--qwen4-dflash-dir" in cmd, arm == "dflash")
            if arm == "dflash":
                self.assertEqual(flag("dflash-format"), "bf16")
                self.assertEqual(flag("dflash-block"), "8")
                self.assertEqual(flag("dflash-tree"), "off")
        args.dflash = None
        with self.assertRaises(ValueError):
            speed.command(args, "dflash")
        with self.assertRaises(ValueError):
            speed.command(args, "unknown")

    def test_stream_timing(self):
        row = speed.read_stream(response(), 0, iter([1, 3, 4]).__next__)
        self.assertEqual(row["ttft_ms"], 1000)
        self.assertEqual(row["text"], "hello there")
        self.assertEqual(row["e2e_tps"], 1.25)
        self.assertEqual(row["decode_tps"], 2)
        self.assertEqual(row["visible_chunks"], 2)
        self.assertEqual(row["finish"], "length")
        short = speed.read_stream(response()[2:], 0, iter([1, 4]).__next__)
        self.assertIsNone(short["decode_tps"])

    def test_incomplete_or_failed_stream(self):
        for lines in (response()[:-1], response()[-1:], [b'data: {"error":"bad"}']):
            with self.assertRaises((ValueError, RuntimeError)):
                speed.read_stream(lines, 0)

    def test_concurrent_waves(self):
        rows = []
        for wave in (0, 100):
            row = speed.read_stream(response(), wave, iter([wave+1, wave+3, wave+4]).__next__)
            rows.extend(dict(row, wave=wave) for _ in range(4))
        stats = speed.summarize(rows)
        self.assertEqual(stats["wall_s"], 8)
        self.assertEqual(stats["e2e_tps"], 5)
        self.assertEqual(stats["decode_tps"], 8)
        self.assertEqual(stats["median_client_decode_tps"], 2)
        self.assertEqual(stats["chunk_count_differs"], 8)

    @patch.object(speed, "gpu_mib", return_value=None)
    @patch.object(speed, "urlopen")
    @patch.object(speed.subprocess, "Popen")
    def test_mocked_batch_server(self, popen, urlopen, _gpu):
        proc = Mock()
        proc.poll.return_value = None

        def start(cmd, **kwargs):
            print("HTTP listening on http://127.0.0.1:4567", file=kwargs["stdout"], flush=True)
            self.assertEqual(kwargs["env"][speed.FORK], "1")
            return proc

        def http(request, timeout):
            if isinstance(request, str):
                self.assertTrue(request.endswith("/v1/info"))
                info = {"default_model": "max", "lms": [
                    {"alias": "max", "active_backend": "cuda_resident", "weight_format": "tq3"}]}
                return io.BytesIO(json.dumps(info).encode())
            payload = json.loads(request.data)
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["model"], "max")
            self.assertTrue(payload["stream"])
            self.assertIn(payload["prompt"], speed.PROMPTS.values())
            result = io.BytesIO(b"\n".join(response()))
            result.headers = {"X-Eos-Max-Batch": str(width)}
            return result

        popen.side_effect = start
        urlopen.side_effect = http
        for width in (2, 4, 8, 16):
            with self.subTest(width=width), tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
                status = speed.main(["--eos", "eos", "--cache", "max", "--out", folder,
                                     "--arms", f"batch{width}", "--rounds", "1"])
                report = json.loads((Path(folder) / f"batch{width}.json").read_text())
                self.assertEqual(status, 0, report.get("error"))
                count = max(4, width)
                self.assertEqual(len(report["warmup"]), count)
                self.assertEqual(report["summary"]["requests"], count)
                self.assertEqual({r["task"] for r in report["rows"]}, set(list(speed.PROMPTS)[:count]))
                self.assertEqual(len({r["wave"] for r in report["rows"]}), count // width)
                proc.terminate.assert_called_once()
                proc.reset_mock()

    def test_reports_survive_failure(self):
        def run(args, name, report):
            if name == "dflash":
                raise RuntimeError("missing draft")
            report.update(rows=[dict(round=1, task="go", text=name, prompt_tokens=7,
                                     completion_tokens=5, finish="length")], summary={})
        with tempfile.TemporaryDirectory() as folder, patch.object(speed, "run_arm", run), redirect_stdout(io.StringIO()):
            status = speed.main(["--eos", "eos", "--cache", "max", "--out", folder,
                                 "--arms", "base,dflash,fork"])
            self.assertEqual(status, 1)
            reports = json.loads((Path(folder) / "report.json").read_text())["arms"]
            self.assertFalse(reports["dflash"]["ok"])
            self.assertTrue(reports["fork"]["ok"])
            pair = reports["fork"]["vs_base"][0]
            self.assertFalse(pair["text_equal"])
            self.assertTrue(pair["usage_equal"])
            for arm, report in reports.items():
                self.assertEqual(json.loads((Path(folder) / (arm + ".json")).read_text()), report)


if __name__ == "__main__":
    unittest.main()
