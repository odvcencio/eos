import json
import math
import unittest
from unittest.mock import patch

import bench_qwen4_500k_linux as target


def valid_result():
    return {
        "prompt_tokens": 496832,
        "completion_tokens": 7,
        "content": f"key is {target.NEEDLE}",
        "reasoning": "",
        "cached": 0,
        "finish_reason": "stop",
        "ttft_s": 1.0,
        "total_request_s": 2.0,
        "perf_s": 1.001,
        "utc_s": 0.999,
        "timing_valid": True,
    }


def before_stats():
    return {
        "resident_prefill_tokens": 1000,
        "prefill_uva_staged_down_banks": 2000,
        "resident_expert_uva_banks": 30,
    }


def after_stats():
    return {
        "resident_prefill_tokens": 1000 + 496832,
        "prefill_uva_staged_down_banks": 2000 + 14550,
        "resident_expert_uva_banks": 30,
    }


class ValidateTests(unittest.TestCase):
    def test_positive(self):
        self.assertTrue(target.validate(valid_result(), before_stats(), after_stats()))

    def test_tail_staging(self):
        after = after_stats()
        self.assertFalse(
            target.validate(valid_result(), before_stats(), after, stage_turns=True)
        )
        after["prefill_uva_staged_down_banks"] += 30
        self.assertTrue(
            target.validate(valid_result(), before_stats(), after, stage_turns=True)
        )
        self.assertFalse(target.validate(valid_result(), before_stats(), after))

    def test_same_fixture_and_server_settings(self):
        from types import SimpleNamespace
        import hashlib

        payload = target.base.benchmark_fixture()
        self.assertEqual(
            hashlib.sha256(json.dumps(payload).encode()).hexdigest(),
            target.EXPECTED_PAYLOAD_SHA256,
        )
        args = SimpleNamespace(
            binary="bin/eos", model_cache="cache", adapter="mtp-folder/model.json"
        )
        cmd = target._server_command(8080, args)
        self.assertEqual(cmd[cmd.index("--qwen4-expert-uva-banks") + 1], "30")
        self.assertEqual(cmd[cmd.index("--qwen4-shared-format") + 1], "bf16")
        self.assertEqual(cmd[cmd.index("--qwen4-max-batch") + 1], "1")
        self.assertEqual(cmd[-2:], ["--qwen4-semantic-adapter", args.adapter])
        self.assertFalse(
            any(
                x.startswith(("--qwen4-dflash", "--qwen4-mtp", "--qwen4-prefix"))
                for x in cmd
            )
        )

    def test_needle_only_in_reasoning(self):
        result = valid_result()
        result["content"] = "nothing useful"
        result["reasoning"] = target.NEEDLE
        self.assertFalse(target.validate(result, before_stats(), after_stats()))

    def test_rejections(self):
        cases = [
            ("cached", lambda r, b, a: r.update(cached=1)),
            ("prompt_tokens", lambda r, b, a: r.update(prompt_tokens=496831)),
            ("completion_zero", lambda r, b, a: r.update(completion_tokens=0)),
            ("completion_over", lambda r, b, a: r.update(completion_tokens=201)),
            ("timing_flag", lambda r, b, a: r.update(timing_valid=False)),
            ("drift", lambda r, b, a: r.update(perf_s=1.1)),
            ("infinite", lambda r, b, a: r.update(utc_s=math.inf)),
            ("nan", lambda r, b, a: r.update(ttft_s=math.nan)),
            ("total_before_ttft", lambda r, b, a: r.update(total_request_s=0.5)),
            ("banks", lambda r, b, a: a.update(resident_expert_uva_banks=29)),
            (
                "prefill_delta",
                lambda r, b, a: a.update(
                    resident_prefill_tokens=a["resident_prefill_tokens"] + 1
                ),
            ),
            (
                "staged_delta",
                lambda r, b, a: a.update(
                    prefill_uva_staged_down_banks=a["prefill_uva_staged_down_banks"] - 1
                ),
            ),
            ("missing_needle", lambda r, b, a: r.update(content="x")),
        ]
        for name, mutate in cases:
            with self.subTest(name=name):
                result, before, after = valid_result(), before_stats(), after_stats()
                mutate(result, before, after)
                self.assertFalse(target.validate(result, before, after))


class FakeResponse:
    def __init__(self, lines):
        self.lines = lines
        self.headers = {"X-Eos-Cached-Prompt-Tokens": "0"}

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def __iter__(self):
        return iter(self.lines)


def sse_lines(done=True, usage=True):
    lines = [
        b'data: {"choices":[{"delta":{"reasoning_content":"thinking"},"finish_reason":null}]}\n',
        b'data: {"choices":[{"delta":{"content":"answer"},"finish_reason":"stop"}]}\n',
    ]
    if usage:
        lines.append(
            b'data: {"usage":{"prompt_tokens":496832,"completion_tokens":3},"choices":[]}\n'
        )
    if done:
        lines.append(b"data: [DONE]\n")
    return lines


class ChatTests(unittest.TestCase):
    def run_chat(self, lines):
        payload = target.base.request_payload("hello", 16)
        with patch.object(
            target.base.OPENER, "open", return_value=FakeResponse(lines)
        ) as mocked:
            result = target.chat("http://127.0.0.1:1234", payload)
        mocked.assert_called_once()
        return result

    def test_chat_reasoning_content_usage_and_timing(self):
        result = self.run_chat(sse_lines())
        self.assertEqual(result["prompt_tokens"], 496832)
        self.assertEqual(result["completion_tokens"], 3)
        self.assertEqual(result["reasoning"], "thinking")
        self.assertEqual(result["content"], "answer")
        self.assertEqual(result["cached"], 0)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertTrue(result["timing_valid"])
        for key in ("ttft_s", "perf_s", "utc_s", "total_request_s"):
            self.assertGreater(result[key], 0)
        clocks = (result["ttft_s"], result["perf_s"], result["utc_s"])
        self.assertLessEqual(max(clocks) - min(clocks), 0.025)
        self.assertGreaterEqual(result["total_request_s"], result["ttft_s"])
        self.assertAlmostEqual(
            result["end_raw_s"] - result["first_raw_s"],
            result["total_request_s"] - result["ttft_s"],
        )

    def test_chat_missing_done_rejected(self):
        with self.assertRaises(RuntimeError):
            self.run_chat(sse_lines(done=False))

    def test_chat_missing_usage_rejected(self):
        with self.assertRaises(RuntimeError):
            self.run_chat(sse_lines(usage=False))


class BenchmarkFlagsTests(unittest.TestCase):
    OPTIONAL = (
        "EOS_QWEN4_STAGE_UVA_TURNS",
        "EOS_QWEN4_SM89_PACKED_B",
        "EOS_QWEN4_SM89_SHARED_FORK",
        "EOS_QWEN4_SM89_BOUNDS",
        "EOS_QWEN4_SM89_GQA8",
        "EOS_QWEN4_SM89_ROWS128",
        "EOS_QWEN4_SM89_WARP4",
    )
    FIXED = {
        "EOS_QWEN4_GRAPH_FORK": "1",
        "EOS_QWEN4_STAGE_UVA_DOWN": "1",
    }

    def expected(self, **overrides):
        flags = {**self.FIXED, **{key: "0" for key in self.OPTIONAL}}
        flags.update(overrides)
        return flags

    def test_default(self):
        self.assertEqual(target.benchmark_flags({}), self.expected())

    def test_independence(self):
        for key in self.OPTIONAL:
            with self.subTest(key=key):
                env = {
                    key: "1",
                    "EOS_QWEN4_GRAPH_FORK": "0",
                    "EOS_QWEN4_STAGE_UVA_DOWN": "0",
                }
                self.assertEqual(
                    target.benchmark_flags(env), self.expected(**{key: "1"})
                )

    def test_projection_switches_are_independent(self):
        for rows, warp in (("1", "1"), ("1", "0"), ("0", "1"), ("0", "0")):
            with self.subTest(rows=rows, warp=warp):
                env = {"EOS_QWEN4_SM89_ROWS128": rows, "EOS_QWEN4_SM89_WARP4": warp}
                self.assertEqual(target.benchmark_flags(env), self.expected(**env))

    def test_rejects_non_literal_values(self):
        for key in self.OPTIONAL:
            for value in ("2", "01", "true", "True", "", " 1", "1 ", "-1"):
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        target.benchmark_flags({key: value})

    def test_no_other_env_recorded(self):
        env = {
            "SAMPLE_SECRET": "sample-secret",
            "EOS_QWEN4_SM89_GQA8": "1",
            "UNRELATED": "x",
        }
        flags = target.benchmark_flags(env)
        self.assertEqual(flags, self.expected(EOS_QWEN4_SM89_GQA8="1"))
        self.assertNotIn("sample-secret", json.dumps(flags))
        self.assertNotIn("SAMPLE_SECRET", flags)
        self.assertNotIn("UNRELATED", flags)

    def test_rejected_before_launch(self):
        import hashlib
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            binary = root / "eos"
            binary.write_text("x", encoding="utf-8")
            cache = root / "cache"
            cache.mkdir()
            output = root / "out"
            payload = {}
            digest = hashlib.sha256(json.dumps(payload).encode()).hexdigest()
            with (
                patch.object(target, "EXPECTED_PAYLOAD_SHA256", digest),
                patch.object(target.base, "benchmark_fixture", return_value=payload),
                patch.object(target.base, "_free_port", return_value=12345),
                patch.object(target, "_server_command", return_value=["fake-server"]),
                patch.object(target.subprocess, "Popen") as popen,
                patch.dict(
                    target.os.environ,
                    {"EOS_QWEN4_SM89_BOUNDS": "2", "SAMPLE_SECRET": "sample-secret"},
                ),
            ):
                with self.assertRaises(ValueError):
                    target.main(
                        [
                            "--binary",
                            str(binary),
                            "--model-cache",
                            str(cache),
                            "--output",
                            str(output),
                        ]
                    )
            popen.assert_not_called()
            self.assertFalse((output / "server.log").exists())
            self.assertFalse((output / "cmd.json").exists())


def _sample(raw_s, perf_s, utc_ns, jitter_s=0.0):
    return {"raw_s": raw_s, "perf_s": perf_s, "utc_ns": utc_ns, "jitter_s": jitter_s}


def _window(
    raw0=1.0,
    perf0=1.0,
    utc0_ns=1_700_000_000_000_000_000,
    delta_raw=5.0,
    delta_perf=5.00049,
    jitter_s=0.0,
):
    return [
        _sample(raw0, perf0, utc0_ns, jitter_s),
        _sample(
            raw0 + delta_raw,
            perf0 + delta_perf,
            utc0_ns + round(delta_perf * 1e9),
            jitter_s,
        ),
    ]


class TestClockRateAndSample(unittest.TestCase):
    def test_clock_rate_valid_nominal(self):
        w = _window(delta_raw=5.0, delta_perf=5.00049)
        self.assertAlmostEqual(target.clock_rate(w), 5.00049 / 5.0, places=12)

    def test_clock_rate_valid_at_500ppm_boundary(self):
        w = _window(delta_raw=5.0, delta_perf=5.0025)
        self.assertAlmostEqual(target.clock_rate(w), 1.0005, places=12)
        w_low = _window(delta_raw=5.0, delta_perf=4.9975)
        self.assertAlmostEqual(target.clock_rate(w_low), 0.9995, places=12)

    def test_clock_rate_rejects_just_over_500ppm(self):
        with self.assertRaises(ValueError):
            target.clock_rate(_window(delta_raw=5.0, delta_perf=5.0026))
        with self.assertRaises(ValueError):
            target.clock_rate(_window(delta_raw=5.0, delta_perf=4.9974))

    def test_clock_rate_baseline_boundaries(self):
        for delta in (4.9, 10.0):
            w = _window(delta_raw=delta, delta_perf=delta * 1.000098)
            self.assertAlmostEqual(target.clock_rate(w), 1.000098, places=12)
        for delta in (4.899, 10.001):
            with self.assertRaises(ValueError):
                target.clock_rate(_window(delta_raw=delta, delta_perf=delta * 1.000098))

    def test_clock_rate_jitter_boundaries(self):
        self.assertAlmostEqual(target.clock_rate(_window(jitter_s=0.0)), 1.000098)
        self.assertAlmostEqual(target.clock_rate(_window(jitter_s=0.0001)), 1.000098)
        for bad in (-1e-9, 0.0001001, 0.001):
            with self.assertRaises(ValueError):
                target.clock_rate(_window(jitter_s=bad))

    def test_clock_rate_perf_utc_mismatch_boundary(self):
        base = _window(delta_raw=5.0, delta_perf=5.00049)
        ok = [dict(base[0]), dict(base[1])]
        ok[1]["utc_ns"] = ok[0]["utc_ns"] + round((5.00049 + 0.0001) * 1e9)
        self.assertAlmostEqual(target.clock_rate(ok), 1.000098, places=12)
        bad = [dict(base[0]), dict(base[1])]
        bad[1]["utc_ns"] = bad[0]["utc_ns"] + round(5.00049 * 1e9) + 101_000
        with self.assertRaises(ValueError):
            target.clock_rate(bad)

    def test_clock_rate_corrupt_inputs(self):
        good = _window()
        cases = [
            None,
            True,
            False,
            5.0,
            "window",
            {},
            [],
            [good[0]],
            [good[0], good[1], good[0]],
            (good[0],),
            [None, good[1]],
            [good[0], None],
            [5.0, good[1]],
            [["raw"], good[1]],
            [{"raw_s": 1.0}, good[1]],
        ]
        for case in cases:
            with self.assertRaises(ValueError, msg=repr(case)):
                target.clock_rate(case)

    def test_clock_rate_nonfinite_and_bool_fields(self):
        for bad_value in (
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            False,
            "5.0",
            None,
        ):
            for key in ("raw_s", "perf_s", "utc_ns", "jitter_s"):
                w = _window()
                w[1][key] = bad_value
                with self.assertRaises(ValueError, msg=f"{key}={bad_value!r}"):
                    target.clock_rate(w)
                w2 = _window()
                w2[0][key] = bad_value
                with self.assertRaises(ValueError, msg=f"{key}={bad_value!r}"):
                    target.clock_rate(w2)

    def test_clock_rate_nonpositive_and_reversed(self):
        reversed_w = [_window()[1], _window()[0]]
        with self.assertRaises(ValueError):
            target.clock_rate(reversed_w)
        w = _window()
        w[1]["utc_ns"] = w[0]["utc_ns"]
        with self.assertRaises(ValueError):
            target.clock_rate(w)
        w = _window()
        w[1]["utc_ns"] = -1
        with self.assertRaises(ValueError):
            target.clock_rate(w)
        w = _window()
        w[1]["utc_ns"] = w[0]["utc_ns"] + 1
        with self.assertRaises(ValueError):
            target.clock_rate(w)

    def test_clock_rate_zero_baseline(self):
        w = [
            _sample(1000.0, 2000.0, 1_700_000_000_000_000_000),
            _sample(1000.0, 2000.0, 1_700_000_000_000_000_000),
        ]
        with self.assertRaises(ValueError):
            target.clock_rate(w)

    def test_clock_sample_min_jitter_over_12(self):
        # Interleaved decreasing/increasing jitter; best is a zero-jitter read.
        raw_pairs = [(100.0, 100.001), (100.0, 100.0005), (100.0, 100.0)] + [
            (100.0, 100.0002)
        ] * 9
        raw_iter = iter([v for pair in raw_pairs for v in pair])
        perf_iter = iter([200.0, 200.0] * 12)
        utc_iter = iter(range(1_700_000_000_000_000_000, 1_700_000_000_000_000_012))
        with (
            patch.object(
                target.time, "clock_gettime", side_effect=lambda clk: next(raw_iter)
            ),
            patch.object(
                target.time, "perf_counter", side_effect=lambda: next(perf_iter)
            ),
            patch.object(target.time, "time_ns", side_effect=lambda: next(utc_iter)),
        ):
            sample = target.clock_sample()
        self.assertEqual(sample["jitter_s"], 0.0)
        self.assertEqual(sample["raw_s"], 100.0)
        self.assertEqual(sample["perf_s"], 200.0)

    def calibrated(self, after=1.000098):
        rate = 1.000098
        pre = _window(delta_perf=5 * rate)
        post = _window(
            raw0=411.0,
            perf0=1 + 410 * rate,
            utc0_ns=pre[0]["utc_ns"] + round(410 * rate * 1e9),
            delta_perf=5 * after,
        )
        raw = dict(
            valid_result(),
            first_raw_s=407.0,
            end_raw_s=410.0,
            ttft_s=400.0,
            total_request_s=403.0,
            perf_s=400 * rate,
            utc_s=400 * rate,
            timing_valid=False,
        )
        with (
            patch.object(target, "clock_window", side_effect=[pre, post]),
            patch.object(target, "chat", return_value=raw),
        ):
            return target.cold_chat("unused", {})

    def test_independent_calibration_and_stability(self):
        row = self.calibrated(1.000104)
        self.assertTrue(row["timing_valid"])
        self.assertAlmostEqual(row["ttft_s"], 400.0392)
        self.assertEqual(row["raw_ttft_s"], 400.0)
        self.assertTrue(target.validate(row, before_stats(), after_stats()))
        self.assertFalse(self.calibrated(1.000150)["timing_valid"])
        self.assertFalse(target.valid_calibration(valid_result()))

    def test_calibration_rejects_tampering(self):
        for key in (
            "raw_ttft_s",
            "raw_total_s",
            "first_raw_s",
            "end_raw_s",
            "ttft_s",
            "total_request_s",
            "utc_s",
            "perf_s",
        ):
            row = self.calibrated()
            for val in (row[key] + 0.026, True, None, float("inf"), float("nan"), -1):
                self.assertFalse(
                    target.validate(
                        dict(row, **{key: val}), before_stats(), after_stats()
                    ),
                    key,
                )
        row = self.calibrated()
        for sample in row["clock_windows"][1]:
            sample["utc_ns"] += 40_000_000
        self.assertFalse(target.valid_calibration(row))
        del row["clock_windows"]
        self.assertFalse(target.validate(row, before_stats(), after_stats()))


if __name__ == "__main__":
    unittest.main()
