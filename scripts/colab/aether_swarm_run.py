"""Run a bounded Max-led Buckley swarm against two local Eos servers."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import tempfile
import time
from types import SimpleNamespace

import aether_swarm as policy
from aether_worker_check import valid, valid_job

ROLES = ("pine", "ash")
MODEL = "openai_compatible/mini"
MINI = "http://127.0.0.1:8219/v1"
MAX = "http://127.0.0.1:8220"


def tasks(name, value, retry, *, count=False):
    if not valid_job(name, value) or (count and not value):
        raise ValueError("invalid assignment")
    if count:
        hint = "Example: indices 0 through 6 need 7 slots. " if retry else ""
        problem = f"Array indices are 0 through {value - 1} inclusive. {name} is the number of slots."
        return {
            "pine": f"{hint}{problem} Return just a Python assignment to {name} using one integer literal.",
            "ash": f"{hint}{problem} Return just a Python assert that {name} equals the correct integer literal.",
        }
    if retry:
        return {
            "pine": f"Fix your Python assignment. For size and 5 the answer is size = 5. Now assign {name} the value {value}. Return one line.",
            "ash": f"Fix your Python assertion. For size and 5 the answer is assert size == 5. Now check that {name} equals {value}. Start with assert. Return one line.",
        }
    return {
        "pine": f"Return just a single line of Python assigning {name} to the integer {value}. No formatting or commentary.",
        "ash": f"Return just a Python assertion that {name} equals {value}. No formatting or commentary.",
    }


def definition(roles):
    # Only fixed identifiers enter Eusocia source. Task text goes through --param.
    if not roles or not set(roles) <= set(ROLES):
        raise ValueError("unknown worker")
    params = "".join(f"param task_{role}: string\n" for role in roles)
    header = """swarm "mini_workers" {
  model = "openai_compatible/mini"
  economy = true
  max_concurrency = 2
  timeout_seconds = 240
  execution_mode = "inproc"
  hydrate = false
  handoff = false
  auto_commit = false
  auto_context = false
  scratch = false
  allow_self_spawn = false
"""
    workers = "".join(
        f"""  worker "{role}" {{
    allowed_tools = []
    max_model_requests = 1
    initial_task = task_{role}
  }}
"""
        for role in roles
    )
    return params + header + workers + "}\n"


def environment(home):
    config = home / ".buckley"
    config.mkdir(parents=True)
    local = dict(
        enabled=True,
        base_url=MINI,
        pricing=dict(mini=dict(input_per_million=0, output_per_million=0)),
    )
    (config / "config.yaml").write_text(
        json.dumps(dict(providers=dict(openai_compatible=local)))
    )
    return dict(
        PATH="/usr/bin:/bin:/usr/local/bin",
        HOME=str(home),
        BUCKLEY_OPENAI_COMPATIBLE_BASE_URL=MINI,
        BUCKLEY_DISABLE_TELEMETRY="1",
        NO_PROXY="127.0.0.1,localhost",
        HTTP_PROXY="http://127.0.0.1:1",
        HTTPS_PROXY="http://127.0.0.1:1",
    )


def check_result(obj, roles, dry):
    data = obj["data"]
    workers = data["workers"]
    if (
        obj["success"] is not True
        or len(workers) != len(roles)
        or {w["id"] for w in workers} != set(roles)
        or any(w["model"] != MODEL for w in workers)
    ):
        raise ValueError("unexpected swarm response")
    if dry:
        if (
            data["dry_run"] is not True
            or data["worker_count"] != len(roles)
            or data["execution_mode"] != "inproc"
            or data["auto_context"]
            or data["scratch_enabled"]
            or data["overlay_enabled"]
            or any(
                w["allowed_tools"] != []
                or w["verification_command"]
                or w["execution_mode"] != "inproc"
                for w in workers
            )
        ):
            raise ValueError("unexpected worker capabilities")
    else:
        for w in workers:
            usage = w["usage"]
            if (
                w["state"] != "completed"
                or usage["tool_calls"] != 0
                or usage["model_requests"] != 1
                or usage["missing"]
            ):
                raise RuntimeError("worker failed or exceeded request budget")
    return {w["id"]: w.get("answer", "") for w in workers}


def launch(buckley, requests, *, usage=None):
    with tempfile.TemporaryDirectory(prefix="mini-") as tmp:
        wd = Path(tmp).resolve()
        env = environment(wd / "home")
        source = wd / "workers.eus"
        source.write_text(definition(requests))
        cmd = [
            str(buckley.resolve(strict=True)),
            "agent",
            "swarm",
            "--no-auto-commit",
            "--no-hydrate",
            "--no-scratch",
            "--no-handoff",
            "--isolation=none",
            "--max-retries",
            "0",
            "--execution-mode=inproc",
            "--file",
            str(source),
        ]
        for role, text in requests.items():
            cmd.extend(["--param", f"task_{role}={text}"])
        for dry in (True, False):
            proc = subprocess.run(
                cmd + (["--dry-run"] if dry else []),
                cwd=wd,
                env=env,
                capture_output=True,
                text=True,
                timeout=280,
                check=True,
            )
            result = json.loads(proc.stdout)
            answers = check_result(result, requests, dry)
        if usage is not None:
            for w in result["data"]["workers"]:
                counts = w["usage"]
                usage.append(
                    dict(
                        role=w["id"],
                        prompt=counts["input_tokens"],
                        generated=counts["output_tokens"],
                        estimated=counts["estimated"],
                    )
                )
        return answers


def coordinate(name, value, decide, dispatch, *, count=False):
    initial = tasks(name, value, False, count=count)
    request = (
        f"Implement {name} for indices 0 through {value - 1} and its unit test."
        if count
        else f"Implement a {name} of {value} and its unit test."
    )
    decision = decide(policy.opening(request))
    result = dict(
        count=count,
        name=name,
        value=value,
        actions=[policy.ACTIONS[decision]],
        rounds=[],
        accepted=False,
    )
    if decision != 0:
        return result
    history = []
    pending = list(ROLES)
    for turn in range(2):
        work = tasks(name, value, True, count=count) if turn else initial
        answers = dispatch({role: work[role] for role in pending})
        if set(answers) != set(pending):
            raise ValueError("missing or extra worker")
        passed = {
            role: valid(role, answer, name, value) for role, answer in answers.items()
        }
        result["rounds"].append(dict(answers=answers, passed=passed))
        pending = [role for role in pending if not passed[role]]
        history.append(dict(ok=True, changed=True, checked=True, passed=not pending))
        decision = decide(policy.observation(history, f"R{turn + 1}"))
        result["actions"].append(policy.ACTIONS[decision])
        if not pending:
            result["accepted"] = decision == 4
            break
        if decision != 3:
            break
    return result


def start_servers(stack, args):
    import aether_mini_posttrain as mini

    adapter = args.worker / "mini-q4.eosn"
    manifest = json.loads(adapter.with_suffix(".json").read_text())
    if (
        manifest["geometry_hash"] != mini.GEOMETRY
        or manifest["file_sha256"] != policy.file_hash(adapter)
        or manifest["revision"] != mini.BASE.split("@")[1]
    ):
        raise ValueError("wrong Mini worker adapter")
    command = policy.server_command(
        SimpleNamespace(
            eos=args.eos, cache=args.cache, banks=args.banks, out=args.policy
        ),
        True,
    )
    command[command.index("--listen") + 1] = "127.0.0.1:8220"
    model = [
        str(args.eos),
        "serve",
        "--listen",
        "127.0.0.1:8219",
        "--warmup=false",
        "--moe-dir",
        str(args.worker / "base"),
        "--moe-alias",
        "mini",
        "--moe-backend",
        "cuda",
        "--moe-expert-format",
        "tq3",
        "--moe-kv-format",
        "q4",
        "--max-length",
        "4096",
        "--moe-needle",
        str(adapter),
        "--moe-prefix-cache",
    ]
    for name, cmd, url in (
        ("max", command, MAX),
        ("mini", model, MINI.removesuffix("/v1")),
    ):
        log = args.out.with_name(args.out.name + "." + name + ".log")
        if stack.enter_context(policy.server(cmd, log)) != url:
            raise RuntimeError("wrong server address")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--count",
        action="store_true",
        help="Give workers the last zero-based index instead of the literal count",
    )
    parser.add_argument("--buckley", type=Path, default=Path("/content/buckley"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--start", action="store_true", help="start both Eos servers for these jobs"
    )
    parser.add_argument("--policy", type=Path, default=Path("/content/swarm-policy"))
    parser.add_argument("--worker", type=Path, default=Path("/content/worker-mini"))
    parser.add_argument("--eos", type=Path, default=Path("/content/eos"))
    parser.add_argument("--cache", type=Path, default=Path("/content/max"))
    parser.add_argument("--banks", type=int, default=30)
    parser.add_argument(
        "--job", nargs=2, action="append", metavar=("NAME", "INTEGER"), required=True
    )
    args = parser.parse_args()
    rejected = 0
    with args.out.open("x") as log, ExitStack() as stack:
        if args.start:
            start_servers(stack, args)
        for name, value in args.job:
            start = time.monotonic()
            result = coordinate(
                name,
                int(value),
                lambda q: policy.decide(MAX, q),
                lambda r: launch(args.buckley, r),
                count=args.count,
            )
            result["seconds"] = time.monotonic() - start
            print(json.dumps(result), file=log, flush=True)
            print(name, result["actions"], result["accepted"], flush=True)
            rejected += not result["accepted"]
    if rejected:
        raise SystemExit(f"{rejected} jobs did not pass")


if __name__ == "__main__":
    main()
