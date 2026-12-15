"""Export only four boolean Buckley outcomes per tool step, grouped by Eos swarm.

Run locally with --workspace /path/to/eos --out runs/.../swarm/events.json.
A false passed flag has meaning only when checked is true.
"""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3


def valid_id(value):
    return (
        isinstance(value, str)
        and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", value) is not None
    )


def run_ids(folder, workspace):
    """Accept only terminal snapshots belonging to this checkout and control directory."""
    state = folder / "state.json"
    if folder.is_symlink() or state.is_symlink() or not state.is_file():
        return set()
    data = json.loads(state.read_bytes())
    if (
        not isinstance(data, dict)
        or data.get("swarm_id") != folder.name
        or data.get("control_dir") != str(folder)
        or data.get("work_dir") != str(workspace)
        or data.get("state") not in ("completed", "failed", "cancelled")
        or not isinstance(data.get("workers"), list)
    ):
        return set()
    workers = [
        w for w in data["workers"] if isinstance(w, dict) and valid_id(w.get("id"))
    ]
    ids = {w["run_id"] for w in workers if valid_id(w.get("run_id"))}
    # A resumed swarm replaces run IDs in state.json. Recover earlier attempts
    # only when launch and terminal records agree on both the worker and run.
    log = folder / "events.jsonl"
    if log.is_file() and not log.is_symlink():
        known = {w["id"] for w in workers}
        launched = set()
        with log.open("rb") as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if (
                    not isinstance(event, dict)
                    or event.get("swarm_id") != folder.name
                    or not valid_id(event.get("worker_id"))
                    or event["worker_id"] not in known
                    or not valid_id(event.get("run_id"))
                ):
                    continue
                key = event["worker_id"], event["run_id"]
                if event.get("type") == "worker.launched":
                    launched.add(key)
                elif key in launched and event.get("type") in (
                    "worker.completed",
                    "worker.failed",
                    "worker.cancelled",
                ):
                    ids.add(key[1])
    return ids


def outcome(kind, data):
    fields = (
        "success",
        "state_changed",
        "state_observed",
        "verification_observed",
        "verification_passed",
    )
    if not isinstance(data, dict) or any(type(data.get(k)) is not bool for k in fields):
        return None
    ok, changed, observed, checked, passed = (data[k] for k in fields)
    if (
        kind not in ("tool.completed", "tool.failed")
        or ok != (kind == "tool.completed")
        or data.get("state_observation_failed", False) is not False
        or data.get("verification_unavailable", False) is not False
        or (passed and not checked)
        or (changed and not observed)
    ):
        return None
    if not observed and not checked and data.get("effect_class") != "readonly":
        return None
    return dict(ok=ok, changed=changed, checked=checked, passed=passed)


def moments(con, runs):
    rows, seen = [], Counter()
    for run in sorted(runs):
        records = con.execute(
            "SELECT timestamp, sequence, event_type, payload_json FROM run_events "
            "WHERE run_id=? AND event_type IN ('tool.completed','tool.failed')",
            (run,),
        )
        for stamp, sequence, kind, raw in records:
            try:
                d = json.loads(raw)
                if (
                    not isinstance(d, dict)
                    or not isinstance(d.get("step_id"), str)
                    or not d["step_id"].strip()
                ):
                    continue
                key = run, d["step_id"]
                seen[key] += 1
                match = re.fullmatch(
                    r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?Z", stamp
                )
                if not match or type(sequence) is not int or sequence < 0:
                    continue
                # RFC3339Nano omits trailing zeros, so lexical sorting alone can reorder events.
                when = datetime.fromisoformat(match[1]), (match[2] or "").ljust(9, "0")
                item = outcome(kind, d)
                if item is not None:
                    rows.append((when, sequence, key, item))
            except (ValueError, TypeError):
                continue
    return [
        item for _, _, key, item in sorted(rows, key=lambda r: r[:3]) if seen[key] == 1
    ]


def collect(workspace, home):
    scope = hashlib.sha256(str(workspace).encode()).hexdigest()[:16]
    root = home / ".cache/buckley/swarms" / scope
    db = home / ".buckley/ledger.db"
    if (
        root.resolve(strict=True) != root
        or db.resolve(strict=True) != db
        or not db.is_file()
    ):
        raise ValueError("expected local Buckley swarm and ledger files")
    groups = []
    for folder in sorted(root.iterdir()):
        if not folder.is_dir() or not valid_id(folder.name):
            continue
        try:
            groups.append(run_ids(folder, workspace))
        except ValueError:
            continue
    owners = Counter(run for group in groups for run in group)
    # SQLite normally creates sidecar files even for a read-only WAL database.
    # Use the checkpointed file directly only when no WAL is present or appears.
    wal = db.with_name(db.name + "-wal")
    checkpoint = None if wal.exists() else db.stat()
    uri = db.as_uri() + "?mode=ro" + ("&immutable=1" if checkpoint else "")
    con = sqlite3.connect(uri, uri=True)
    try:
        con.execute("PRAGMA query_only=ON")
        con.execute("PRAGMA trusted_schema=OFF")
        con.execute("BEGIN")
        result = []
        for group in groups:
            rows = moments(con, [r for r in group if owners[r] == 1])
            if rows:
                result.append(rows)
        if checkpoint and (
            wal.exists() or db.stat().st_mtime_ns != checkpoint.st_mtime_ns
        ):
            raise RuntimeError("ledger changed during export")
        return result
    finally:
        con.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    workspace = args.workspace.resolve(strict=True)
    if workspace != Path(__file__).resolve().parents[2]:
        parser.error("workspace must match this Eos checkout")
    groups = collect(workspace, Path.home())
    if not groups:
        parser.error("no usable Eos tool outcomes")
    args.out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(
        args.out, "x", opener=lambda path, flags: os.open(path, flags, 0o600)
    ) as stream:
        json.dump(groups, stream, separators=(",", ":"))
        stream.write("\n")
    rows = [row for group in groups for row in group]
    print(
        json.dumps(
            dict(
                swarms=len(groups),
                steps=len(rows),
                **{k: sum(row[k] for row in rows) for k in rows[0]},
            )
        )
    )


if __name__ == "__main__":
    main()
