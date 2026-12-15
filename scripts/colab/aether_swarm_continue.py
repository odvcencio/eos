"""Continue the Aether Max and Mini swarm adapters for grouped worker requests."""

import argparse
import json
from pathlib import Path
import random

import aether_mini_posttrain as mini
import aether_mini_worker as worker
import aether_swarm as policy
import aether_swarm_batch as batch
import aether_swarm_run as team
from aether_worker_check import valid


def worker_corpus(system=None):
    if system is not None and (
        not system.strip() or len(system.encode()) > 1024 or "<|" in system
    ):
        raise ValueError("expected one short plain worker instruction")
    rng = random.Random(22715)
    records = []
    for i in range(384):
        count = i % 2 == 0
        size = (1, 2, 3, 4, 4, 3, 2, 1)[i % 8]
        jobs = [(name, rng.randint(2, 999)) for name in rng.sample(worker.NAMES, size)]
        for role in team.ROLES:
            prompt = batch.prompt(role, jobs, count, retry=i % 5 == 0)
            answers = [
                f"{name} = {value}" if role == "pine" else f"assert {name} == {value}"
                for name, value in jobs
            ]
            if not all(
                valid(role, text, *job) for text, job in zip(answers, jobs, strict=True)
            ):
                raise ValueError("invalid worker target")
            turns = [("user", prompt)]
            if system and (i // 8) % 4 == 0:
                turns.insert(0, ("system", system))
            records.append(
                json.dumps(
                    dict(
                        prompt=mini.chat(turns),
                        completion="\n".join(answers) + mini.STOP,
                    )
                )
            )
    records.extend(rng.sample(worker.corpus().splitlines(), len(records) // 3))
    if len(set(json.loads(r)["prompt"] for r in records)) != len(records):
        raise ValueError("duplicate worker prompt")
    rng.shuffle(records)
    return "\n".join(records) + "\n"


def train_worker(args):
    parent = args.parent / "worker-mini"
    root = args.root / "worker-mini"
    root.mkdir(parents=True, exist_ok=True)
    if not (root / "base").is_symlink() and not (root / "base").exists():
        (root / "base").symlink_to(args.base.resolve(strict=True))
    if not (root / "base").samefile(args.base):
        raise ValueError("different Mini base")
    system = args.worker_system.read_text() if args.worker_system else None
    mini.train(
        args.eos.resolve(),
        root.resolve(),
        args.steps,
        continuation=(parent.resolve(), worker_corpus(system)),
        seq_len=384 if system else 256,
    )


def controller_cases():
    # Remove event IDs from the new transition prompts. Reserve different
    # verbs and wordings for model selection. The original test stays intact.
    train = [
        dict(c, question=c["question"].split(". ", 1)[1])
        for c in policy.transitions("plain-")
    ]
    for checks, action in [
        ([True], 4),
        ([False], 3),
        ([False, True], 4),
        ([False, False], 5),
    ]:
        train.append(policy.case(f"batch-{len(train)}", batch.receipt(checks), action))
    rng = random.Random(923)
    for size in range(1, batch.WIDTH + 1):
        for i in range(8):
            jobs = [(n, 1) for n in rng.sample(worker.NAMES, size)]
            question = batch.opening(jobs, i % 2 == 0)
            if i >= 6:
                question = question.replace("Implement", "Diagnose a mismatch in")
            train.append(policy.case(f"bundle-{size}-{i}", question, int(i >= 6)))
    for c in policy.transitions("mix-"):
        train.append(
            dict(c, question=c["question"].replace("Receipt mix-", "Receipt run "))
        )
    valid = []
    for i, c in enumerate(policy.transitions("check-")):
        if i % 2 == 0:
            valid.append(
                dict(c, question=c["question"].replace("Receipt check-", "Report "))
            )
    for i, verb in enumerate(("Add", "Create", "Investigate", "Reproduce")):
        valid.append(
            policy.case(
                f"dev-{i}",
                policy.opening(f"{verb} settings for file_count and disk_size."),
                int(i >= 2),
            )
        )
    if len({c["question"] for c in train + valid}) != len(train) + len(valid):
        raise ValueError("duplicate continuation example")
    return dict(train=train, validation=valid, test=[])


def prior(parent):
    meta = json.loads((parent / "trace.json").read_text())
    report = json.loads((parent / "metrics.json").read_text())
    head = json.loads((parent / "adapter.json").read_text())
    if (
        report["trace"] != meta
        or report["adapter_sha256"] != policy.file_hash(parent / "adapter.json")
        or head["revision"] != policy.native.REVISION
        or head["version"] != 1
        or head["hidden"] != 2048
        or meta["name"] != f"trace-{meta['block']}.jsonl"
        or policy.file_hash(parent / meta["name"]) != meta["sha256"]
    ):
        raise ValueError("parent trace or Max adapter changed")
    return head, policy.verified_rows(parent, meta["name"])


def train_controller(args):
    from types import SimpleNamespace

    parent = args.parent / "guarded"
    out = args.root / "guarded"
    head, (replay, keep) = prior(parent)
    original = json.loads((parent / "splits.json").read_text())
    if original != policy.dataset(
        json.loads((args.parent / "events.json").read_text())
    ):
        raise ValueError("parent does not match the frozen swarm split")
    ds = controller_cases()
    # Changing the CUDA prefill block can change the quantized reductions.
    # Collect new states for all examples when changing this serving setting.
    retile = json.loads((parent / "trace.json").read_text())["block"] != args.block
    if retile:
        for key in ("train", "validation"):
            ds[key] = original[key] + ds[key]
        replay, keep = [], []
    out.mkdir(parents=True, exist_ok=False)
    policy.native.save(out / "splits.json", ds)
    policy.native.save(
        out / "teacher.json",
        dict(
            archive=policy.ARCHIVE,
            response_format=policy.FORMAT,
            examples=ds["train"] + ds["validation"],
        ),
    )
    policy.trace(
        SimpleNamespace(out=out, eos=args.eos, cache=args.cache, banks=args.banks),
        blocks=(args.block,),
    )
    meta = json.loads((out / "trace.json").read_text())
    extra, valid = policy.verified_rows(out, meta["name"])
    import torch
    from train_qwen4_native import fit_lora

    torch.set_num_threads(2)
    torch.manual_seed(0)
    weights, metrics = fit_lora(
        replay + extra, keep + valid, "cuda", initial=head, max_steps=300, lr=0.0006
    )
    adapter = dict(version=1, revision=policy.native.REVISION, hidden=2048, **weights)
    policy.native.save(out / "adapter.json", adapter)
    report = dict(
        metrics,
        trace=meta,
        replayed=len(replay),
        retraced=retile,
        parent_sha256=policy.file_hash(parent / "adapter.json"),
        parent_trace_sha256=policy.file_hash(parent / "trace.json"),
        adapter_sha256=policy.file_hash(out / "adapter.json"),
    )
    policy.native.save(out / "metrics.json", report)
    print(json.dumps(report), flush=True)


def review_cases(parent):
    frozen = json.loads((parent / "guarded/splits.json").read_text())
    if policy.dataset(json.loads((parent / "events.json").read_text())) != frozen:
        raise ValueError("parent does not match the frozen swarm split")
    other = [
        dict(c, question=c["question"].replace("Receipt log-", "Receipt Build #"))
        for c in policy.transitions("log-")
    ]
    launches = []
    for verb, goal in [
        ("Create", 0),
        ("Implement", 0),
        ("Find the cause of", 1),
        ("Debug", 1),
    ]:
        for field in (
            "log retention and skip limits",
            "webhook retry counters",
            "replication delays and quotas",
            "split sizes for sparse vectors",
            "worker backlog and queue length",
            "startup latency and buffer depth",
        ):
            prompt = (
                verb
                + " "
                + field
                + (" with tests." if goal == 0 else " behaving incorrectly.")
            )
            launches.append(
                policy.case(
                    "new-open-" + str(len(launches)), policy.opening(prompt), goal
                )
            )
    return dict(
        oldhold=frozen["test"],
        stress=policy.transitions("R"),
        other=other,
        extra=launches,
    )


def evaluate(args):
    from types import SimpleNamespace

    suites = review_cases(args.parent)
    report = {}
    out = args.root / "review"
    out.mkdir(parents=True, exist_ok=False)
    for label, folder in (("parent", args.parent), ("candidate", args.root)):
        directory = out / label
        directory.mkdir()
        cmd = policy.server_command(
            SimpleNamespace(
                eos=args.eos, cache=args.cache, banks=args.banks, out=folder / "guarded"
            ),
            True,
        )
        report[label] = {}
        with policy.server(cmd, directory / "max.log") as url:
            for key, cases in suites.items():
                policy.native.save(directory / (key + ".json"), cases)
                policy.score(url, directory, key, cases)
                rows = [
                    json.loads(line)
                    for line in (directory / (key + ".jsonl")).read_text().splitlines()
                ]
                report[label][key] = dict(
                    policy.scoreboard(cases, rows),
                    seconds=sum(r["seconds"] for r in rows),
                )
    policy.native.save(out / "comparison.json", report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("worker", "controller", "evaluate"), required=True
    )
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument("--cache", type=Path, default=Path("/content/max"))
    parser.add_argument("--base", type=Path, default=Path("/content/aether-mini/base"))
    parser.add_argument("--banks", type=int, default=30)
    parser.add_argument(
        "--block",
        type=int,
        choices=(256, 384),
        default=256,
        help="use the same Max prefill block for training and serving",
    )
    parser.add_argument("--parent", type=Path, default=Path("/content/parent"))
    parser.add_argument("--root", type=Path, default=Path("/content/continued"))
    parser.add_argument("--steps", type=int, default=496)
    parser.add_argument(
        "--worker-system",
        type=lambda s: None if s == "none" else Path(s),
        help="optional fixed worker system message for one quarter of new examples",
    )
    args = parser.parse_args()
    if args.root.resolve() == args.parent.resolve():
        parser.error("continue into a new directory")
    if args.stage == "worker":
        train_worker(args)
    elif args.stage == "evaluate":
        evaluate(args)
    else:
        train_controller(args)


if __name__ == "__main__":
    main()
