#!/usr/bin/env python3
"""Colab H100/A100 acquisition, training orchestration, artifact collection, and .mll sealing.

Designed as the stage driver for `scripts/colab/microcosm_gpu_train.eus` (and usable standalone).
Standard-library only.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

REMOTE_TRAINER_PATH = "/content/train_microcosm.py"
REMOTE_LOG_PATH = "/content/train_microcosm.log"
REMOTE_DONE_PATH = "/content/DONE_V6"
REMOTE_ERROR_PATH = "/content/ERROR_V6"
REMOTE_RAW_PATH = "/content/microcosm_v6_raw.bin"
REMOTE_METRICS_PATH = "/content/train_v6_metrics.json"
REMOTE_GRID_PATH = "/content/eval_v6_grid.png"

GPU_PROBE_MARKER = "GPU_PROBE_JSON:"
LAUNCH_PID_RE = re.compile(r"LAUNCHED_PID=(\d+)")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    norm = str(value).strip().lower()
    if norm in {"1", "true", "yes", "y", "on"}:
        return True
    if norm in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value: {value!r}")


def _extract_last_json_object(text: str) -> dict[str, Any] | None:
    for line in reversed(text.splitlines()):
        s = line.strip()
        if not s:
            continue
        if s.startswith("{") and s.endswith("}"):
            try:
                parsed = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
    start = text.rfind("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(text[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            return None
    return None


def _coerce_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def run_cmd(
    argv: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            argv,
            cwd=str(cwd) if cwd is not None else None,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out_str = _coerce_text(exc.stdout)
        err_str = _coerce_text(exc.stderr)
        msg = f"command timed out after {timeout}s"
        combined_err = f"{msg}\n{err_str}".strip() if err_str else msg
        return subprocess.CompletedProcess(
            args=argv,
            returncode=124,
            stdout=out_str,
            stderr=combined_err,
        )


def run_colab(
    args: list[str],
    *,
    colab_bin: str = "colab",
    auth: str = "adc",
    timeout: float | None = None,
    extra_env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    argv = [colab_bin, "--auth", auth, *args]
    env = None
    if extra_env:
        env = os.environ.copy()
        env.update(extra_env)
    return run_cmd(argv, env=env, timeout=timeout)


def exec_colab_python(
    session: str,
    code: str,
    *,
    colab_bin: str = "colab",
    auth: str = "adc",
    timeout: float = 60.0,
) -> subprocess.CompletedProcess[str]:
    fd, tmp_path = tempfile.mkstemp(prefix="eos_colab_", suffix=".py")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(code)
        return run_colab(
            ["exec", "-s", session, "--timeout", str(timeout), "-f", tmp_path],
            colab_bin=colab_bin,
            auth=auth,
            timeout=timeout + 30.0 if timeout > 0 else None,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def session_in_output(session: str, text: str) -> bool:
    if not text or "no active sessions found" in text.lower():
        return False
    pattern = re.compile(rf"(^|[\s|│\[]){re.escape(session)}($|[\s|│:,\]])")
    return any(pattern.search(line) for line in text.splitlines())


ORPHAN_SESSION_RE = re.compile(r"^\[\?\]\s+(\S+)\s+\|\s+Hardware:\s*([A-Za-z0-9_-]+)", re.MULTILINE)


def _find_colab_python(colab_bin: str = "colab") -> str | None:
    uv_py = Path("/home/draco/.local/share/uv/tools/google-colab-cli/bin/python")
    if uv_py.is_file():
        return str(uv_py)
    resolved = shutil.which(colab_bin)
    if resolved:
        sibling = Path(resolved).resolve().parent / "python"
        if sibling.is_file():
            return str(sibling)
    return None


def adopt_orphan_gpu_session(
    session: str,
    allowed_gpus: list[str],
    *,
    sess_out: str,
    colab_bin: str = "colab",
    auth: str = "adc",
) -> tuple[bool, str]:
    """Attach an unmanaged `[?]` browser/Colab assignment into colab-cli StateStore if it matches allowed_gpus."""
    allowed_set = {g.strip().upper() for g in allowed_gpus if g.strip()}
    endpoint = ""
    for m in ORPHAN_SESSION_RE.finditer(sess_out):
        ep, hw = m.group(1), m.group(2).strip().upper()
        if hw in allowed_set:
            endpoint = ep
            break
    if not endpoint:
        return False, "no matching orphan GPU session"
    colab_py = _find_colab_python(colab_bin)
    if not colab_py:
        return False, "colab-cli python interpreter not found"
    script = (
        "import sys\n"
        "from colab_cli.auth import AuthProvider\n"
        "from colab_cli.common import state\n"
        "from colab_cli.state import SessionState\n"
        "sess_name, ep, auth_name = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "state.auth_provider = AuthProvider(auth_name)\n"
        "assignments = state.client.list_assignments()\n"
        "target = next((a for a in assignments if a.endpoint == ep), None)\n"
        "if target is None:\n"
        "    raise RuntimeError(f'orphan endpoint {ep!r} vanished')\n"
        "info = target.runtime_proxy_info\n"
        "if not info.token or not info.url:\n"
        "    info = state.client.refresh_connection(target.endpoint)\n"
        "state.store.add(SessionState(\n"
        "    name=sess_name, token=info.token, url=info.url, endpoint=target.endpoint,\n"
        "    token_expires_at=info.expires_at(), variant=target.variant.name,\n"
        "    accelerator=target.accelerator.value, machine_shape=target.machine_shape.name,\n"
        "))\n"
        "print(f'ADOPTED {ep} -> {sess_name}')\n"
    )
    res = run_cmd([colab_py, "-c", script, session, endpoint, auth], timeout=30.0)
    combined = f"{res.stdout}\n{res.stderr}".strip()
    return res.returncode == 0, combined


def list_sessions(
    *,
    colab_bin: str = "colab",
    auth: str = "adc",
) -> tuple[bool, str]:
    res = run_colab(["sessions"], colab_bin=colab_bin, auth=auth, timeout=45.0)
    combined = f"{res.stdout}\n{res.stderr}".strip()
    return res.returncode == 0, combined


def parse_gpu_probe_output(output: str) -> tuple[str, float] | None:
    for line in output.splitlines():
        s = line.strip()
        if GPU_PROBE_MARKER in s:
            payload = s.split(GPU_PROBE_MARKER, 1)[1].strip()
            try:
                data = json.loads(payload)
            except json.JSONDecodeError:
                data = None
            if isinstance(data, dict) and data.get("actual_gpu"):
                try:
                    return str(data["actual_gpu"]).strip(), float(data["vram_mib"])
                except (KeyError, TypeError, ValueError):
                    pass
    for line in output.splitlines():
        s = line.strip()
        if not s or "," not in s or s.startswith("{"):
            continue
        parts = [p.strip() for p in s.split(",")]
        if len(parts) >= 2:
            try:
                return parts[0], float(parts[1])
            except ValueError:
                continue
    return None


def probe_session_gpu(
    session: str,
    *,
    colab_bin: str = "colab",
    auth: str = "adc",
) -> tuple[bool, str, float, str]:
    code = (
        "import json, subprocess\n"
        "out = subprocess.check_output(\n"
        "    ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],\n"
        "    text=True,\n"
        ").strip()\n"
        "line = out.splitlines()[0].strip()\n"
        "name, mem = [p.strip() for p in line.split(',', 1)]\n"
        f"print('{GPU_PROBE_MARKER}' + json.dumps({{'actual_gpu': name, 'vram_mib': float(mem)}}), flush=True)\n"
    )
    res = exec_colab_python(session, code, colab_bin=colab_bin, auth=auth, timeout=60.0)
    combined = f"{res.stdout}\n{res.stderr}".strip()
    if res.returncode != 0:
        return False, "", 0.0, combined
    parsed = parse_gpu_probe_output(res.stdout)
    if parsed is None:
        return False, "", 0.0, combined
    name, vram_mib = parsed
    return True, name, vram_mib, combined


def stop_session(
    session: str,
    *,
    colab_bin: str = "colab",
    auth: str = "adc",
) -> tuple[bool, str]:
    res = run_colab(["stop", "-s", session], colab_bin=colab_bin, auth=auth, timeout=60.0)
    combined = f"{res.stdout}\n{res.stderr}".strip()
    return res.returncode == 0, combined


GPU_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "H100": ("H100",),
    "G4": ("G4", "RTX PRO 6000", "PRO 6000", "BLACKWELL"),
    "A100": ("A100",),
    "L4": ("L4",),
}


def gpu_matches(
    actual_gpu: str,
    allowed_gpus: list[str],
    vram_mib: float,
    min_vram_gib: float,
) -> bool:
    if not actual_gpu or not allowed_gpus:
        return False
    min_vram_mib = float(min_vram_gib) * 1024.0
    if float(vram_mib) < min_vram_mib:
        return False
    upper = actual_gpu.upper()
    for token in allowed_gpus:
        key = token.strip().upper()
        if not key:
            continue
        aliases = GPU_NAME_ALIASES.get(key, (key,))
        if any(alias in upper for alias in aliases):
            return True
    return False


def _parse_gpus_list(raw: str) -> list[str]:
    gpus = [g.strip().upper() for g in raw.split(",") if g.strip()]
    if not gpus:
        raise ValueError("--gpus must contain at least one accelerator variant")
    return gpus


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _supports_no_high_mem_retry(output: str) -> bool:
    low = output.lower()
    return "high-mem" in low or "no such option" in low or "unrecognized" in low or "unknown option" in low


def is_run_complete(out_dir: Path) -> bool:
    """Return True iff seal_manifest.json exists with f32, q8, q4 ParityVerified."""
    manifest_path = out_dir / "seal_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    artifacts = data.get("artifacts")
    if not isinstance(artifacts, dict):
        return False
    for quant in ("f32", "q8", "q4"):
        entry = artifacts.get(quant)
        if not isinstance(entry, dict) or entry.get("ParityVerified") is not True:
            return False
    return True


def pause_cron_job(
    cron_job: str,
    *,
    eusocia_bin: str = "eusocia",
) -> tuple[bool, str]:
    job = cron_job.strip()
    if not job:
        return False, "skipped"
    try:
        res = run_cmd([eusocia_bin, "cron", "pause", job], timeout=30.0)
    except OSError as exc:
        return False, str(exc)
    combined = f"{res.stdout}\n{res.stderr}".strip()
    return res.returncode == 0, combined


def stage_acquire(args: argparse.Namespace, sleep_fn: Callable[[float], None] = time.sleep) -> int:
    allowed_gpus = _parse_gpus_list(args.gpus)
    out_dir = Path(args.out_dir)
    lease_path = out_dir / "gpu_lease.json"

    if is_run_complete(out_dir):
        cron_job = getattr(args, "cron_job", "")
        eusocia_bin = getattr(args, "eusocia_bin", "eusocia")
        paused_ok, pause_detail = pause_cron_job(cron_job, eusocia_bin=eusocia_bin)
        print(
            f"[acquire] Run already complete and sealed at {out_dir / 'seal_manifest.json'}; "
            f"skipping GPU acquisition (cron_pause={paused_ok}: {pause_detail}).",
            file=sys.stderr,
            flush=True,
        )
        return 1

    ok_sess, sess_out = list_sessions(colab_bin=args.colab_bin, auth=args.auth)
    if ok_sess and not session_in_output(args.session, sess_out):
        adopted, adopt_detail = adopt_orphan_gpu_session(
            args.session,
            allowed_gpus,
            sess_out=sess_out,
            colab_bin=args.colab_bin,
            auth=args.auth,
        )
        if adopted:
            print(f"[acquire] Adopted browser/orphan GPU session: {adopt_detail}", flush=True)
            ok_sess, sess_out = list_sessions(colab_bin=args.colab_bin, auth=args.auth)

    if ok_sess and session_in_output(args.session, sess_out):
        ok_probe, actual_gpu, vram_mib, probe_out = probe_session_gpu(
            args.session, colab_bin=args.colab_bin, auth=args.auth
        )
        if not ok_probe:
            sleep_fn(5.0)
            ok_probe, actual_gpu, vram_mib, probe_out = probe_session_gpu(
                args.session, colab_bin=args.colab_bin, auth=args.auth
            )
        if ok_probe and gpu_matches(actual_gpu, allowed_gpus, vram_mib, args.min_vram_gib):
            lease = {
                "session": args.session,
                "requested_gpu": "REUSED",
                "actual_gpu": actual_gpu,
                "vram_mib": vram_mib,
                "acquired_at_utc": _utc_now(),
                "reused": True,
            }
            _write_json(lease_path, lease)
            print(json.dumps(lease), flush=True)
            return 0
        if not ok_probe:
            print(
                f"[acquire] Existing session {args.session!r} probe failed transiently; "
                f"preserving session without stopping (detail={probe_out[-200:]!r}).",
                file=sys.stderr,
                flush=True,
            )
            return 1
        print(
            f"[acquire] Existing session {args.session!r} incompatible "
            f"(probe_ok={ok_probe}, gpu={actual_gpu!r}, vram_mib={vram_mib}); stopping.",
            file=sys.stderr,
            flush=True,
        )
        stop_session(args.session, colab_bin=args.colab_bin, auth=args.auth)

    candidates: list[tuple[str, bool]] = []
    for gpu in allowed_gpus:
        if gpu == "A100" and args.high_mem:
            candidates.append((gpu, False))
            candidates.append((gpu, True))
        else:
            candidates.append((gpu, False))

    assign_env = {
        "COLAB_CLI_ASSIGN_RETRIES": "1",
        "COLAB_CLI_RETRY_BACKOFF": "3",
    }
    attempts: list[dict[str, Any]] = []
    for gpu, use_high_mem in candidates:
        new_cmd = ["new", "-s", args.session, "--gpu", gpu]
        if use_high_mem:
            new_cmd.append("--high-mem")
        res = run_colab(
            new_cmd,
            colab_bin=args.colab_bin,
            auth=args.auth,
            timeout=75.0,
            extra_env=assign_env,
        )
        new_out = f"{res.stdout}\n{res.stderr}".strip()

        if res.returncode != 0:
            attempts.append(
                {"gpu": gpu, "high_mem": use_high_mem, "stage": "new", "ok": False, "detail": new_out[-400:]}
            )
            ok_after, after_out = list_sessions(colab_bin=args.colab_bin, auth=args.auth)
            reused_after = False
            if ok_after and not session_in_output(args.session, after_out):
                adopted_late, adopt_detail = adopt_orphan_gpu_session(
                    args.session,
                    allowed_gpus,
                    sess_out=after_out,
                    colab_bin=args.colab_bin,
                    auth=args.auth,
                )
                if adopted_late:
                    print(f"[acquire] Adopted post-503 GPU session: {adopt_detail}", flush=True)
                    reused_after = True
                    ok_after, after_out = list_sessions(colab_bin=args.colab_bin, auth=args.auth)
            if ok_after and session_in_output(args.session, after_out):
                ok_probe, actual_gpu, vram_mib, _probe_out = probe_session_gpu(
                    args.session, colab_bin=args.colab_bin, auth=args.auth
                )
                if ok_probe and gpu_matches(actual_gpu, allowed_gpus, vram_mib, args.min_vram_gib):
                    lease = {
                        "session": args.session,
                        "requested_gpu": "REUSED" if reused_after else gpu,
                        "high_mem": use_high_mem,
                        "actual_gpu": actual_gpu,
                        "vram_mib": vram_mib,
                        "acquired_at_utc": _utc_now(),
                        "reused": reused_after,
                    }
                    _write_json(lease_path, lease)
                    print(json.dumps(lease), flush=True)
                    return 0
                stop_session(args.session, colab_bin=args.colab_bin, auth=args.auth)
            continue

        ok_probe, actual_gpu, vram_mib, probe_out = probe_session_gpu(
            args.session, colab_bin=args.colab_bin, auth=args.auth
        )
        if ok_probe and gpu_matches(actual_gpu, allowed_gpus, vram_mib, args.min_vram_gib):
            lease = {
                "session": args.session,
                "requested_gpu": gpu,
                "high_mem": use_high_mem,
                "actual_gpu": actual_gpu,
                "vram_mib": vram_mib,
                "acquired_at_utc": _utc_now(),
                "reused": False,
            }
            _write_json(lease_path, lease)
            print(json.dumps(lease), flush=True)
            return 0

        # Silent downgrade or failed nvidia-smi probe: kill VM immediately to protect compute units.
        attempts.append(
            {
                "gpu": gpu,
                "stage": "probe",
                "ok": False,
                "actual_gpu": actual_gpu,
                "vram_mib": vram_mib,
                "detail": probe_out[-400:],
            }
        )
        print(
            f"[acquire] Rejected VM for requested {gpu}: actual_gpu={actual_gpu!r} "
            f"vram_mib={vram_mib} (min {args.min_vram_gib * 1024:.0f} MiB); stopping session.",
            file=sys.stderr,
            flush=True,
        )
        stop_session(args.session, colab_bin=args.colab_bin, auth=args.auth)

    print(
        json.dumps(
            {
                "error": "no approved GPU acquired",
                "requested_gpus": allowed_gpus,
                "min_vram_gib": args.min_vram_gib,
                "attempts": attempts,
            }
        ),
        file=sys.stderr,
        flush=True,
    )
    return 1


def _probe_remote_training_state(
    session: str,
    *,
    colab_bin: str,
    auth: str,
    done_name: str = "DONE_V6",
    error_name: str = "ERROR_V6",
) -> tuple[bool, dict[str, Any] | None, str]:
    code = (
        "import json, os, subprocess\n"
        f"pg = subprocess.run(['pgrep', '-fa', '{REMOTE_TRAINER_PATH}'], capture_output=True, text=True)\n"
        "pids = [ln.strip() for ln in pg.stdout.splitlines() if ln.strip() and 'pgrep' not in ln]\n"
        f"done = os.path.exists('/content/{done_name}')\n"
        f"err = open('/content/{error_name}').read().strip() if os.path.exists('/content/{error_name}') else ''\n"
        "lines = []\n"
        f"if os.path.exists('{REMOTE_LOG_PATH}'):\n"
        f"    with open('{REMOTE_LOG_PATH}', 'r', errors='replace') as f:\n"
        "        lines = f.readlines()\n"
        "payload = {\n"
        "    'running': bool(pids),\n"
        "    'pids': pids,\n"
        "    'done': done,\n"
        "    'error': err,\n"
        "    'log_lines': len(lines),\n"
        "    'tail': ''.join(lines[-20:]),\n"
        "}\n"
        "print(json.dumps(payload), flush=True)\n"
    )
    res = exec_colab_python(session, code, colab_bin=colab_bin, auth=auth, timeout=60.0)
    combined = f"{res.stdout}\n{res.stderr}".strip()
    if res.returncode != 0:
        return False, None, combined
    parsed = _extract_last_json_object(res.stdout)
    if parsed is None:
        return False, None, combined
    return True, parsed, combined


def stage_launch(args: argparse.Namespace) -> int:
    trainer_path = Path(args.trainer)
    if not trainer_path.is_file():
        print(f"[launch] Trainer script not found: {trainer_path}", file=sys.stderr, flush=True)
        return 1

    out_dir = Path(args.out_dir)
    launch_path = out_dir / "launch.json"
    done_name = getattr(args, "done_name", "DONE_V6")
    error_name = getattr(args, "error_name", "ERROR_V6")
    ok_state, state, _ = _probe_remote_training_state(
        args.session, colab_bin=args.colab_bin, auth=args.auth, done_name=done_name, error_name=error_name
    )
    if ok_state and state is not None and (state.get("done") or state.get("running")):
        info = {
            "session": args.session,
            "trainer": str(trainer_path),
            "remote_trainer": REMOTE_TRAINER_PATH,
            "already_done": bool(state.get("done")),
            "already_running": bool(state.get("running")),
            "pids": state.get("pids", []),
            "checked_at_utc": _utc_now(),
        }
        _write_json(launch_path, info)
        print(json.dumps(info), flush=True)
        return 0

    up = run_colab(
        ["upload", "-s", args.session, str(trainer_path), REMOTE_TRAINER_PATH],
        colab_bin=args.colab_bin,
        auth=args.auth,
        timeout=120.0,
    )
    if up.returncode != 0:
        print(f"[launch] Upload failed: {up.stdout}\n{up.stderr}", file=sys.stderr, flush=True)
        return 1

    launch_code = (
        "import os, subprocess\n"
        "os.makedirs('/content', exist_ok=True)\n"
        f"for p in ('/content/{done_name}', '/content/{error_name}'):\n"
        "    if os.path.exists(p):\n"
        "        os.remove(p)\n"
        f"log_f = open('{REMOTE_LOG_PATH}', 'w')\n"
        "proc = subprocess.Popen(\n"
        f"    ['python3', '-u', '{REMOTE_TRAINER_PATH}'],\n"
        "    stdout=log_f,\n"
        "    stderr=subprocess.STDOUT,\n"
        "    start_new_session=True,\n"
        ")\n"
        "print(f'LAUNCHED_PID={proc.pid}', flush=True)\n"
    )
    ex = exec_colab_python(args.session, launch_code, colab_bin=args.colab_bin, auth=args.auth, timeout=60.0)
    combined = f"{ex.stdout}\n{ex.stderr}".strip()
    m = LAUNCH_PID_RE.search(ex.stdout)
    if ex.returncode != 0 or m is None:
        print(f"[launch] Remote spawn failed: {combined}", file=sys.stderr, flush=True)
        return 1

    info = {
        "session": args.session,
        "trainer": str(trainer_path),
        "remote_trainer": REMOTE_TRAINER_PATH,
        "pid": int(m.group(1)),
        "launched_at_utc": _utc_now(),
    }
    _write_json(launch_path, info)
    print(json.dumps(info), flush=True)
    return 0


def stage_wait(
    args: argparse.Namespace,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    consecutive_errors = 0
    done_name = getattr(args, "done_name", "DONE_V6")
    error_name = getattr(args, "error_name", "ERROR_V6")
    while True:
        ok, state, raw_out = _probe_remote_training_state(
            args.session, colab_bin=args.colab_bin, auth=args.auth,
            done_name=done_name, error_name=error_name,
        )
        if not ok or state is None:
            consecutive_errors += 1
            print(
                f"[wait] Transient probe failure ({consecutive_errors}/3): {raw_out[-250:]}",
                file=sys.stderr,
                flush=True,
            )
            if consecutive_errors >= 3:
                print("[wait] Aborting after 3 consecutive probe failures; stopping session.", file=sys.stderr, flush=True)
                stop_session(args.session, colab_bin=args.colab_bin, auth=args.auth)
                return 1
            sleep_fn(max(0, int(args.poll_interval)))
            continue

        consecutive_errors = 0
        running = bool(state.get("running"))
        done = bool(state.get("done"))
        err = str(state.get("error") or "").strip()
        log_lines = int(state.get("log_lines") or 0)
        tail = str(state.get("tail") or "").strip()
        last_line = tail.splitlines()[-1] if tail else ""
        print(
            f"[wait] running={running} done={done} log_lines={log_lines} last={last_line!r}",
            flush=True,
        )

        if done:
            return 0

        if err or not running:
            print(
                f"[wait] Training aborted (error={err!r}, running={running}).\n"
                f"--- remote log tail ---\n{tail}",
                file=sys.stderr,
                flush=True,
            )
            stop_session(args.session, colab_bin=args.colab_bin, auth=args.auth)
            return 1

        sleep_fn(max(0, int(args.poll_interval)))


def stage_collect(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_name = getattr(args, "raw_name", "microcosm_v6_raw.bin")
    metrics_name = getattr(args, "metrics_name", "train_v6_metrics.json")
    grid_name = getattr(args, "grid_name", "eval_v6_grid.png")
    required_files = [
        (f"/content/{raw_name}", out_dir / raw_name),
        (f"/content/{metrics_name}", out_dir / metrics_name),
        (f"/content/{grid_name}", out_dir / grid_name),
    ]
    optional_files = [
        (REMOTE_LOG_PATH, out_dir / "train_microcosm.log"),
    ]

    try:
        for remote, local in required_files:
            res = run_colab(
                ["download", "-s", args.session, remote, str(local)],
                colab_bin=args.colab_bin,
                auth=args.auth,
                timeout=300.0,
            )
            if res.returncode != 0:
                print(
                    f"[collect] Failed downloading {remote}: {res.stdout}\n{res.stderr}",
                    file=sys.stderr,
                    flush=True,
                )
                return 1
        for remote, local in optional_files:
            run_colab(
                ["download", "-s", args.session, remote, str(local)],
                colab_bin=args.colab_bin,
                auth=args.auth,
                timeout=120.0,
            )
    finally:
        if getattr(args, "keep_session", False):
            print(
                json.dumps(
                    {
                        "session": args.session,
                        "stopped": False,
                        "kept_session": True,
                    }
                ),
                flush=True,
            )
        else:
            stop_ok, stop_out = stop_session(args.session, colab_bin=args.colab_bin, auth=args.auth)
            ok_sess, sess_out = list_sessions(colab_bin=args.colab_bin, auth=args.auth)
            still_present = ok_sess and session_in_output(args.session, sess_out)
            print(
                json.dumps(
                    {
                        "session": args.session,
                        "stopped": stop_ok,
                        "still_present": still_present,
                        "stop_detail": stop_out[-200:],
                    }
                ),
                flush=True,
            )

    return 0


def _resolve_eos_import_prefix(args: argparse.Namespace) -> tuple[list[str], Path | None, dict[str, str]]:
    env = os.environ.copy()
    sdk_go = Path("/home/draco/sdk/go1.26.0/bin")
    if (sdk_go / "go").is_file():
        env["PATH"] = f"{sdk_go}:{env.get('PATH', '')}"

    for candidate in (Path(args.eos_repo), Path.cwd(), Path(__file__).resolve().parents[2]):
        if (candidate / "cmd/eos/microcosm_cli.go").is_file():
            return ["go", "run", "./cmd/eos", "microcosm", "import"], candidate, env

    eos_bin = shutil.which("eos")
    if eos_bin:
        return [eos_bin, "microcosm", "import"], None, env

    raise FileNotFoundError(
        f"cannot locate eos microcosm CLI in --eos-repo={args.eos_repo!r}, cwd, or PATH"
    )


def stage_seal(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    raw_path = out_dir / getattr(args, "raw_name", "microcosm_v6_raw.bin")
    metrics_path = out_dir / getattr(args, "metrics_name", "train_v6_metrics.json")
    grid_path = out_dir / getattr(args, "grid_name", "eval_v6_grid.png")

    for req_file in (raw_path, metrics_path, grid_path):
        if not req_file.is_file() or req_file.stat().st_size == 0:
            print(f"[seal] Missing or empty required artifact: {req_file}", file=sys.stderr, flush=True)
            return 1

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    vram_gb = float(metrics.get("vram_gb", 0.0))
    psnr_db = float(metrics.get("heldout_mean_psnr_db", 0.0))
    if vram_gb < float(args.min_vram_gib):
        print(f"[seal] Metrics vram_gb={vram_gb} < min_vram_gib={args.min_vram_gib}", file=sys.stderr, flush=True)
        return 1
    if psnr_db <= 0.0:
        print(f"[seal] Metrics heldout_mean_psnr_db={psnr_db} must be > 0", file=sys.stderr, flush=True)
        return 1

    try:
        cmd_prefix, cmd_cwd, cmd_env = _resolve_eos_import_prefix(args)
    except FileNotFoundError as exc:
        print(f"[seal] {exc}", file=sys.stderr, flush=True)
        return 1

    sealed: dict[str, Any] = {}
    for quant in ("f32", "q8", "q4"):
        out_mll = out_dir / f"{args.model_name}-{quant}.mll"
        argv = [*cmd_prefix, "--in", str(raw_path), "--out", str(out_mll), "--quant", quant, "--json"]
        res = run_cmd(argv, cwd=cmd_cwd, env=cmd_env, timeout=300.0)
        if res.returncode != 0:
            print(f"[seal] microcosm import ({quant}) failed: {res.stdout}\n{res.stderr}", file=sys.stderr, flush=True)
            return 1
        parsed = _extract_last_json_object(res.stdout)
        if parsed is None:
            print(f"[seal] Failed parsing JSON from microcosm import ({quant}): {res.stdout}", file=sys.stderr, flush=True)
            return 1
        if parsed.get("ParityVerified") is not True:
            print(f"[seal] ParityVerified is not True for {quant}: {parsed}", file=sys.stderr, flush=True)
            return 1
        sealed[quant] = parsed

    manifest = {
        "model_name": args.model_name,
        "sealed_at_utc": _utc_now(),
        "metrics": metrics,
        "artifacts": sealed,
        "eval_grid": str(grid_path),
    }
    _write_json(out_dir / "seal_manifest.json", manifest)
    cron_job = str(getattr(args, "cron_job", "") or "").strip()
    if cron_job:
        eusocia_bin = str(getattr(args, "eusocia_bin", "eusocia") or "eusocia")
        paused_ok, pause_detail = pause_cron_job(cron_job, eusocia_bin=eusocia_bin)
        manifest["cron_paused"] = paused_ok
        if not paused_ok:
            print(f"[seal] Warning: failed to pause cron {cron_job!r}: {pause_detail}", file=sys.stderr, flush=True)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Eusocia Colab H100/A100 Microcosm training driver")
    p.add_argument(
        "--stage",
        required=True,
        choices=["acquire", "launch", "wait", "collect", "seal"],
        help="Pipeline stage to execute",
    )
    p.add_argument("--session", default="microcosm-a100-h100")
    p.add_argument("--gpus", default="H100,G4,A100")
    p.add_argument("--min-vram-gib", type=float, default=38.0)
    p.add_argument("--auth", default="adc")
    p.add_argument("--high-mem", type=_parse_bool, default=True)
    p.add_argument("--trainer", default="scripts/colab/train_microcosm_v6.py")
    p.add_argument("--out-dir", default="runs/microcosm-v1/a100-h100")
    p.add_argument("--model-name", default="eos-microcosm-v6-xl")
    p.add_argument("--eos-repo", default=os.environ.get("EOS_REPO", "."))
    p.add_argument("--done-name", default="DONE_V6")
    p.add_argument("--error-name", default="ERROR_V6")
    p.add_argument("--raw-name", default="microcosm_v6_raw.bin")
    p.add_argument("--metrics-name", default="train_v6_metrics.json")
    p.add_argument("--grid-name", default="eval_v6_grid.png")
    p.add_argument("--poll-interval", type=int, default=30)
    p.add_argument("--colab-bin", default="colab")
    p.add_argument("--cron-job", default="")
    p.add_argument("--eusocia-bin", default="eusocia")
    p.add_argument("--keep-session", action="store_true", default=False)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dispatch = {
        "acquire": stage_acquire,
        "launch": stage_launch,
        "wait": stage_wait,
        "collect": stage_collect,
        "seal": stage_seal,
    }
    return dispatch[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
