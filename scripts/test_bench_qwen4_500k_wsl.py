import copy
import hashlib
import io
import json
import unittest
from types import SimpleNamespace
from unittest import mock

import bench_qwen4_500k_wsl as bench


def stamp(qpc, utc, raw, mono, epoch, freq=10_000_000, rtt_s=0.001):
    return {
        "qpc": qpc,
        "utc": utc,
        "raw": raw,
        "mono": mono,
        "epoch": epoch,
        "freq": freq,
        "rtt_s": rtt_s,
    }


class BenchTests(unittest.TestCase):
    def run_chat(self, stamps):
        clock = object.__new__(bench.HostClock)
        clock.stamp = mock.Mock(side_effect=copy.deepcopy(stamps))
        events = [
            {"choices": [{"delta": {}}]},
            {"choices": [{"delta": {"reasoning_content": "think"}}]},
            {"choices": [{"delta": {"content": "answer"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}]},
            {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 2}},
        ]
        body = "".join(f"data: {json.dumps(event)}\n" for event in events) + "data: [DONE]\n"
        response = io.BytesIO(body.encode())
        response.headers = {"X-Eos-Cached-Prompt-Tokens": "2"}
        with mock.patch.object(bench.OPENER, "open", return_value=response):
            return bench.chat("http://127.0.0.1:1", {}, clock)

    def valid_stamps(self):
        return [
            stamp(0, 0, 10.0, 20.0, 1_700_000_000.0),
            stamp(1_000_000, 1_000_000, 10.1, 20.1, 1_700_000_000.1),
            stamp(2_000_000, 2_000_000, 10.2, 20.2, 1_700_000_000.2),
        ]

    def test_fixture_sha256(self):
        payload = bench.benchmark_fixture()
        digest = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
        self.assertEqual(
            digest,
            "b3a99134f435f543c4e6fd8be38aa913e6856eefdf8df5a5a3c0cf5875c9ee78",
        )

    def test_server_command_exact_no_dflash_or_prefix(self):
        args = SimpleNamespace(binary="eos", model_cache="/cache")
        command = bench._server_command(8765, args)
        self.assertEqual(
            command,
            [
                "eos",
                "serve",
                "--listen",
                "127.0.0.1:8765",
                "--qwen4-cache",
                "/cache",
                "--qwen4-expert-format",
                "tq3",
                "--qwen4-expert-storage",
                "gpu",
                "--qwen4-tq3-norm-bytes",
                "1",
                "--qwen4-profile",
                "resident",
                "--qwen4-prefill-block",
                "1024",
                "--qwen4-prefill-expert-tile",
                "40",
                "--qwen4-expert-uva-banks",
                "30",
                "--qwen4-fp16-state",
                "all",
                "--qwen4-kv-format",
                "q4",
                "--qwen4-shared-format",
                "nvfp4",
                "--max-length",
                "524288",
            ],
        )
        joined = " ".join(command).lower()
        self.assertNotIn("dflash", joined)
        self.assertNotIn("prefix", joined)

    def test_chat_qpc_ignores_mono_and_epoch_jumps(self):
        stamps = self.valid_stamps()
        stamps[1]["mono"] = 25.1
        stamps[1]["epoch"] = 1_700_000_000.1 - 3600.0
        result = self.run_chat(stamps)
        check = result["clock_check"]
        self.assertTrue(result["timing_valid"])
        self.assertAlmostEqual(result["ttft_s"], 0.1, places=9)
        self.assertAlmostEqual(check["raw_s"], 0.1, places=9)
        self.assertAlmostEqual(check["utc_s"], 0.1, places=9)
        self.assertAlmostEqual(check["monotonic_s"], 5.1, places=9)
        self.assertLess(check["epoch_s"], 0)
        self.assertAlmostEqual(result["ttft_upper_s"], 0.102, places=9)
        self.assertEqual(result["reasoning"], "think")
        self.assertEqual(result["content"], "answer")
        self.assertEqual(result["cached"], 2)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["prompt_tokens"], 3)
        self.assertEqual(result["completion_tokens"], 2)

    def test_chat_invalid_clock_cases(self):
        cases = {}

        stamps = self.valid_stamps()
        stamps[1]["raw"] += 0.030
        cases["raw drift over 25ms"] = stamps

        stamps = self.valid_stamps()
        stamps[1]["utc"] += 1_000_000
        cases["host UTC off by 100ms"] = stamps

        stamps = self.valid_stamps()
        stamps[0]["rtt_s"] = bench._TIMEOUT + 1.0
        cases["long RTT"] = stamps

        stamps = self.valid_stamps()
        stamps[1]["freq"] = 20_000_000
        stamps[1]["qpc"] = 2_000_000
        cases["changed frequency"] = stamps

        for name, case_stamps in cases.items():
            with self.subTest(name=name):
                result = self.run_chat(case_stamps)
                self.assertFalse(result["clock_check"]["valid"])
                self.assertFalse(result["timing_valid"])


if __name__ == "__main__":
    unittest.main()
