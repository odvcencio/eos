"""Check prompt reuse on a dedicated, already running EOS server under WSL."""
import argparse
import json

from bench_qwen4_500k_wsl import (
    HostClock, NEEDLE, PROMPT_TOKENS, benchmark_fixture, chat, request_payload, stats,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--turns", type=int, default=5, help="number of follow-ups")
    parser.add_argument("--block", type=int, default=1024, help="server prefill block size")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.block < 1:
        parser.error("positive block size required")
    if args.turns < 1:
        parser.error("at least one follow-up is required")
    clock = HostClock()
    payload = benchmark_fixture()
    previous = 0
    with open(args.output, "x", encoding="utf-8") as out:
        chat(args.url, request_payload("Reply OK.", 16), clock)
        for turn in range(args.turns + 1):
            before = stats(args.url)["resident_prefill_tokens"]
            result = chat(args.url, payload, clock)
            new = stats(args.url)["resident_prefill_tokens"] - before
            total = result["prompt_tokens"]
            reused = total - new
            ok = result["timing_valid"] and NEEDLE in result["content"]
            if turn:
                ok &= reused == previous // args.block * args.block > 0 and result["ttft_upper_s"] < 2
            else:
                ok &= total == new == PROMPT_TOKENS
            result.update(turn=turn, prefill=new, reused=reused, passed=ok)
            print(json.dumps(result), file=out, flush=True)
            print(f"turn={turn} new={new} reused={reused} "
                  f"ttft={result['ttft_s']:.3f}s passed={ok}", flush=True)
            if not ok:
                return 1
            previous = total
            supplement = (
                f"Supplement {turn+1}:" + " log" * 987 +
                "\nRepeat the exact value of RECORD_KEY_PRIMARY from the original archive. "
                "State the key directly."
            )
            payload["messages"].extend([
                {"role": "assistant", "content": result["content"]},
                {"role": "user", "content": supplement},
            ])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
