import unittest
from unittest.mock import patch

from bench_qwen4_agents_linux import agent_fixture, evaluate
import bench_qwen4_500k_wsl as b

NEEDLE = b.NEEDLE
PREFIX = 496640


def row(ticket, first, end, **over):
    r = {
        "prompt_tokens": 496832,
        "completion_tokens": 17,
        "cached": PREFIX,
        "content": f"{NEEDLE} ticket {ticket}",
        "reasoning": f"reason-{ticket}",
        "finish_reason": "stop",
        "timing_valid": True,
        "ttft_s": 1.0,
        "first_raw_s": first,
        "end_raw_s": end,
        "total_request_s": 1.0 + end - first,
        "perf_s": 1.0,
        "utc_s": 1.0,
    }
    r.update(over)
    return r


class EvaluateTests(unittest.TestCase):
    def setUp(self):
        self.cold = {
            "passed": True,
            "prefill": 496832,
            "prompt_tokens": 496832,
            "cached": 0,
            "finish_reason": "stop",
            "content": NEEDLE,
            "timing_valid": True,
            "first_raw_s": 1.0,
            "end_raw_s": 9.0,
            "ttft_s": 1.0,
            "perf_s": 1.0,
            "utc_s": 1.0,
            "total_request_s": 9.0,
        }
        self.parallel = [row(7429, 10.0, 20.0), row(3581, 15.0, 25.0)]
        self.serial = [row(7429, 30.0, 40.0), row(3581, 40.0, 50.0)]

    def ev(self, **kw):
        args = {
            "cold": self.cold,
            "parallel": self.parallel,
            "serial": self.serial,
            "prefix": PREFIX,
            "prefill": 384,
        }
        args.update(kw)
        return evaluate(**args)

    def both(self, index, **over):
        self.parallel[index].update(over)
        self.serial[index].update(over)

    def test_successful_overlap_and_serial_replay(self):
        result = self.ev()
        self.assertTrue(result["passed"])
        self.assertTrue(result["identical_to_serial"])
        self.assertEqual(
            (result["prefix"], result["prefill"], result["overlap_s"]),
            (PREFIX, 384, 5.0),
        )

    def test_cross_ticket_contamination(self):
        self.both(0, content=f"{NEEDLE} ticket 7429 3581")
        self.assertFalse(self.ev()["passed"])

    def test_agent_fixture_preserves_base_payload(self):
        base = b.benchmark_fixture()
        expected = dict(base, max_tokens=768)
        with patch.object(b, "benchmark_fixture", return_value=base) as fixture:
            result = agent_fixture()
        fixture.assert_called_once_with()
        self.assertIsNot(result, base)
        self.assertEqual(result, expected)
        self.assertEqual(base["max_tokens"], 200)

    def test_truncated_cold_answer_fails_even_with_needle(self):
        self.cold.update(finish_reason="length", completion_tokens=200)
        self.assertFalse(self.ev()["passed"])

    def test_cold_and_branch_needles(self):
        self.cold["content"] = "missing"
        self.assertFalse(self.ev()["passed"])
        self.setUp()
        self.both(1, content="ticket 3581")
        self.assertFalse(self.ev()["passed"])

    def test_zero_overlap(self):
        self.parallel[1].update(first_raw_s=20.0, end_raw_s=30.0)
        self.assertFalse(self.ev()["passed"])

    def test_inconsistent_clocks(self):
        for bad in ({"utc_s": 1.2}, {"perf_s": 1.1}, {"end_raw_s": 21.0}):
            with self.subTest(bad=bad):
                rows = [dict(self.parallel[0], **bad), self.parallel[1]]
                self.assertFalse(self.ev(parallel=rows)["passed"])

    def test_stale_prefix_and_wrong_prefill(self):
        for kw in (
            {"prefix": PREFIX - 192},
            {"prefix": str(PREFIX)},
            {"prefill": 192},
            {"prefill": "384"},
        ):
            with self.subTest(kw=kw):
                self.assertFalse(self.ev(**kw)["passed"])

    def test_wrong_counters(self):
        for over in ({"cached": 0}, {"prompt_tokens": PREFIX}):
            with self.subTest(counter=over):
                p = [row(7429, 10.0, 20.0, **over), self.parallel[1]]
                s = [row(7429, 30.0, 40.0, **over), self.serial[1]]
                self.assertFalse(self.ev(parallel=p, serial=s)["passed"])
        for over in (
            {"passed": False},
            {"prefill": 0},
            {"timing_valid": False},
            {"prefill": 496640, "prompt_tokens": 496640},
            {"cached": PREFIX},
            {"finish_reason": "length"},
        ):
            with self.subTest(cold=over):
                self.assertFalse(self.ev(cold=dict(self.cold, **over))["passed"])

    def test_missing_rows(self):
        cases = [
            (self.parallel[:1], self.serial),
            (self.parallel, self.serial[:1]),
            ([], self.serial),
            (self.parallel, []),
            (None, self.serial),
            (self.parallel, None),
        ]
        for p, s in cases:
            self.assertFalse(self.ev(parallel=p, serial=s)["passed"])

    def test_stop_and_timing(self):
        self.both(0, finish_reason="length")
        self.assertFalse(self.ev()["passed"])
        self.setUp()
        self.both(1, timing_valid=False)
        self.assertFalse(self.ev()["passed"])

    def test_malformed_clocks(self):
        for over in (
            {"first_raw_s": float("nan")},
            {"end_raw_s": float("inf")},
            {"first_raw_s": "10.0"},
            {"end_raw_s": 0.0},
            {"first_raw_s": 25.0, "end_raw_s": 20.0},
        ):
            with self.subTest(clock=over):
                p = [row(7429, 10.0, 20.0, **over), self.parallel[1]]
                s = [row(7429, 30.0, 40.0, **over), self.serial[1]]
                self.assertFalse(self.ev(parallel=p, serial=s)["passed"])

    def test_serial_mismatches(self):
        for over in (
            {"prompt_tokens": 496833},
            {"completion_tokens": 18},
            {"reasoning": "other"},
            {"content": f"{NEEDLE} ticket 7429 changed"},
        ):
            with self.subTest(serial=over):
                s = [row(7429, 30.0, 40.0, **over), self.serial[1]]
                self.assertFalse(self.ev(serial=s)["passed"])

    def test_missing_keys(self):
        keys = (
            "prompt_tokens",
            "completion_tokens",
            "content",
            "reasoning",
            "cached",
            "finish_reason",
            "ttft_s",
            "first_raw_s",
            "end_raw_s",
            "total_request_s",
            "perf_s",
            "utc_s",
            "timing_valid",
        )
        for key in keys:
            with self.subTest(missing=key):
                p = [row(7429, 10.0, 20.0), self.parallel[1]]
                del p[0][key]
                self.assertFalse(self.ev(parallel=p)["passed"])
        for key in ("passed", "content", "finish_reason", "prompt_tokens", "cached"):
            with self.subTest(missing_cold=key):
                cold = dict(self.cold)
                del cold[key]
                self.assertFalse(self.ev(cold=cold)["passed"])


if __name__ == "__main__":
    unittest.main()
