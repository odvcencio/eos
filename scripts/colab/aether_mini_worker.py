"""Continue a Mini adapter with short tasks matching both Buckley worker roles."""

import argparse
import json
from pathlib import Path
import random

import aether_mini_continue as daily
import aether_mini_posttrain as mini
from aether_swarm_run import tasks
from aether_worker_check import valid

# Disjoint from the demonstration and evaluation identifiers.
NAMES = (
    "lane_total",
    "sample_count",
    "entries",
    "queue_size",
    "item_count",
    "page_capacity",
    "row_limit",
    "image_count",
    "segment_count",
    "block_total",
    "retries",
    "batch_rows",
    "window_size",
    "chunk_count",
    "tree_size",
    "max_users",
)


def corpus():
    rng = random.Random(71337)
    records = []
    for index, name in enumerate(NAMES):
        for i, value in enumerate(rng.sample(range(2, 601), 24)):
            # Teach more inclusive bounds than direct copying. Include repair turns.
            count, retry = i % 3 != 0, (i + index) % 4 == 0
            requests = tasks(name, value, retry, count=count)
            for role, request in requests.items():
                answer = (
                    f"{name} = {value}"
                    if role == "pine"
                    else f"assert {name} == {value}"
                )
                if not valid(role, answer, name, value):
                    raise ValueError("invalid worker target")
                records.append(
                    json.dumps(
                        dict(
                            prompt=mini.chat([("user", request)]),
                            completion=answer + mini.STOP,
                        )
                    )
                )
    replay, _ = daily.splits()
    records.extend(rng.sample(replay.splitlines(), len(records) // 3))
    if len({json.loads(s)["prompt"] for s in records}) != len(records):
        raise ValueError("duplicate Mini training prompt")
    rng.shuffle(records)
    return "\n".join(records) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, default=Path("/content/aether-mini"))
    parser.add_argument("--root", type=Path, default=Path("/content/worker-mini"))
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument(
        "--steps",
        type=int,
        default=400,
        help="Total steps including the parent checkpoint",
    )
    args = parser.parse_args()
    mini.train(
        args.eos.resolve(),
        args.root.resolve(),
        args.steps,
        continuation=(args.parent.resolve(), corpus()),
    )


if __name__ == "__main__":
    main()
