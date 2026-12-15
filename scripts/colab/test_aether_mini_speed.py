import math
import unittest

from aether_mini_speed import summarize

ADAPTER = "/synthetic/adapters/candidate"
DEVICE = "Synthetic GPU 0"
GENERATED = (11, 22, 33, 44)
PROMPT = (101, 202, 303)


def _run(cold, decode_tok_s, prefill_tok_s, generated=GENERATED):
    return {
        "cold": cold,
        "decode_tok_s": decode_tok_s,
        "prefill_tok_s": prefill_tok_s,
        "generated_token_ids": list(generated),
    }


def _report():
    return {
        "backend": "cuda",
        "expert_format": "tq3",
        "dense_format": "q4",
        "kv_format": "q4",
        "speculative": "off",
        "needle": ADAPTER,
        "model": "synthetic-model",
        "revision": "synthetic-revision",
        "prompt_token_ids": list(PROMPT),
        "vram_stats": {
            "device_name": DEVICE,
            "total_device_buffer_bytes": 3 * 2**20,
        },
        "per_run": [
            _run(True, 999.0, 8888.0),
            _run(False, 20.0, 100.0),
            _run(False, 40.0, 300.0),
        ],
    }


class SummarizeTest(unittest.TestCase):
    def assert_invalid(self, report, reference, adapter=ADAPTER):
        with self.assertRaises(ValueError):
            summarize("candidate", report, reference, adapter)

    def test_success_excludes_cold_and_uses_report_buffer(self):
        report = _report()
        reference = _report()
        reference["per_run"][1]["decode_tok_s"] = 1.0
        reference["per_run"][2]["prefill_tok_s"] = 1.0
        reference["vram_stats"]["total_device_buffer_bytes"] = 9 * 2**20

        result = summarize("candidate", report, reference, ADAPTER)

        self.assertEqual(
            result,
            {
                "name": "candidate",
                "tok_s": 30.0,
                "prefill_tps": 200.0,
                "generated": 4,
                "prompt_tokens": 3,
                "equal": True,
                "buffer_mib": 3.0,
            },
        )
        self.assertIs(result["equal"], True)

    def test_mismatched_settings_and_inputs(self):
        for key, value in (
            ("backend", "cpu"),
            ("expert_format", "q4"),
            ("dense_format", "q8"),
            ("kv_format", "fp32"),
            ("speculative", "auto"),
            ("needle", "other"),
            ("revision", "other"),
            ("model", ""),
            ("prompt_token_ids", [7]),
        ):
            with self.subTest(key=key):
                bad = dict(_report(), **{key: value})
                self.assert_invalid(bad, _report())
                self.assert_invalid(_report(), bad)
        bad = _report()
        bad["vram_stats"]["device_name"] = "other"
        self.assert_invalid(bad, _report())

    def test_token_parity_and_warm_runs(self):
        for bad_run in (
            {"cold": True},
            {"generated_token_ids": [1]},
            {"generated_token_ids": [11, 22, 33, 45]},
        ):
            bad = _report()
            bad["per_run"][2].update(bad_run)
            self.assert_invalid(_report(), bad)
            self.assert_invalid(bad, _report())
        bad = _report()
        bad["per_run"].pop()
        self.assert_invalid(bad, _report())

    def test_all_rates_must_be_finite_positive_numbers(self):
        values = (0, -1.0, math.nan, math.inf, -math.inf, "fast", None, True)
        for field in ("decode_tok_s", "prefill_tok_s"):
            for value in values:
                for side, index in (("report", 0), ("report", 1), ("reference", 2)):
                    with self.subTest(field=field, value=value, side=side, index=index):
                        report, reference = _report(), _report()
                        target = report if side == "report" else reference
                        target["per_run"][index][field] = value
                        self.assert_invalid(report, reference)

    def test_malformed_memory_counter(self):
        for value in (0, -1024, math.nan, math.inf, "big", None, True):
            with self.subTest(buffer_bytes=value):
                report = _report()
                report["vram_stats"]["total_device_buffer_bytes"] = value
                self.assert_invalid(report, _report())
