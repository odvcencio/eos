"""Build disjoint synthetic evidence chains and verify them from their rendered source."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import random
import re
from typing import NamedTuple

FIELDS = ("a_binding", "b_symbol", "c_ownership", "d_owner", "e_release", "f_date")
FORMAT = {"type": "json_schema", "json_schema": {"name": "audit", "strict": True, "schema": {
    "type": "object", "properties": {k: {"type": "string"} for k in FIELDS},
    "required": list(FIELDS), "additionalProperties": False}}}
ACTIVE = ("current", "approved", "confirmed")
INACTIVE = ("void", "superseded", "rejected")
ROLES = ("binding", "ownership", "release")
STYLES = {"train": ("memo", "bullet"), "dev": ("brief",), "test": ("table", "json", "reverse")}
COUNTS = {"train": 48, "dev": 24, "test": 200, "replication": 200}


class Row(NamedTuple):
    ref: str
    status: str
    role: str
    left: str
    right: str


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def pairs(left, right, sep=" "):
    values = [a + sep + b for a in left.split() for b in right.split()]
    random.Random("eos-sem-v1:" + left).shuffle(values)
    return values


def identities(split, size=200):
    projects = pairs("Alpine Bright Cobalt Desert Elm Frost Glacial Harbor Ivory Juniper Kelp Lunar Mist Noble "
                     "Opal Pine Quiet River Silver Timber Umber Violet West Yellow Zephyr Azure Fern Onyx",
                     "Arch Bank Bridge Cliff Creek Delta Echo Field Forest Gate Grove Haven Hill Lake Landing "
                     "Marsh Meadow Mill Park Peak Point Port Quarry Ridge Shore Sound Spring Summit Trail Vale "
                     "Valley Wood")
    owners = pairs("Aria Bram Cora Dario Ella Felix Gia Hugo Inez Jo Kian Lina Mona Nico Olga Pia Quinn Ravi "
                   "Sana Theo Uma Vera Wade Yara Zane Clara David Eden",
                   "Ames Bell Cole Dale Evans Finn Green Hall Ives Jones Kerr Lane Moss Nash Owen Page Ray Shaw "
                   "Tang Vega West York Lee Park Dawn Ford Dean Morse Chen Cruz Grace Quinn")
    symbols = pairs("alder birch cedar dune elm fjord grove haze iris jade kestrel lake mesa node orbit pine "
                    "quartz rune sage tide umber violet willow xray yew zinc fern reef",
                    "add_row build_tree cache_page check_key copy_blob decode_text emit_frame fetch_item get_node "
                    "hash_line join_rows load_map match_tag new_list open_file parse_date put_entry query_log "
                    "read_block render_card run_task save_path scan_dir set_mode sort_keys sync_state test_rule "
                    "trim_text update_ref validate_id write_data zip_rows", ".")
    offset = list(COUNTS).index(split) * size
    return list(zip(projects, symbols, owners))[offset:offset+size]


def make_rows(split):
    rng = random.Random("semantic-v1:" + split)
    entities = identities(split)
    if split == "replication":
        # Preserve the three original manifests. Reject reused numeric
        # references when sampling the new archive, regardless of prefix.
        used = {int(r.ref.split("-")[1]) for s in STYLES for r in make_rows(s)}
        refs = (v for v in rng.sample(range(100000, 1000000), 6*len(entities) + len(used))
                if v not in used)
    else:
        refs = iter(rng.sample(range(100000, 1000000), 6 * len(entities)))
    start = datetime.date(2028, 1, 1) + datetime.timedelta(days=list(COUNTS).index(split) * 900)
    dates = iter(rng.sample(range(900), len(entities)*2))
    rows = []
    for i, (project, symbol, owner) in enumerate(entities):
        _, other_symbol, other_owner = entities[(i+1) % len(entities)]
        times = [(start + datetime.timedelta(days=next(dates))).isoformat() for _ in range(2)]
        for role, left, good, bad in zip(ROLES, (project, symbol, owner),
                                         (symbol, owner, times[0]), (other_symbol, other_owner, times[1])):
            for value, vocabulary in [(good, ACTIVE), (bad, INACTIVE)]:
                rows.append(Row(rng.choice(("TK", "QA", "BC", "NR")) + "-" + str(next(refs)),
                                rng.choice(vocabulary), role, left, value))
    rng.shuffle(rows)
    return rows


def render(row, style):
    ref, status, role, left, right = row
    if style == "memo":
        return f"note {ref} ({status}): {role} links {left} to {right}."
    if style == "bullet":
        return f"- {role}: {left} => {right} ({status} {ref})"
    if style == "brief":
        return f"[{status}] {left} -> {right} / {role} / {ref}"
    if style == "json":
        return json.dumps(row._asdict(), sort_keys=True, separators=(",", ":"))
    if style == "table":
        return f"| {ref} | {status} | {role} | {left} | {right} |"
    if style == "reverse":
        return f"{right} corresponds to {left} under the {role} entry {ref} ({status})."
    raise ValueError("unknown format")


def parse(line):
    """Reverse the rendered text without consulting generator metadata."""
    if line.startswith("Log "):
        return None
    if line.startswith("{"):
        return Row(**json.loads(line))
    if line.startswith("|"):
        return Row(*(s.strip() for s in line.strip("|").split("|")))
    layouts = (
        (r"note (\S+) \((\w+)\): (\w+) links (.+) to (.+)\.", (0, 1, 2, 3, 4)),
        (r"- (\w+): (.+) => (.+) \((\w+) (\S+)\)", (4, 3, 0, 1, 2)),
        (r"\[(\w+)\] (.+) -> (.+) / (\w+) / (\S+)", (4, 0, 3, 1, 2)),
        (r"(.+) corresponds to (.+) under the (\w+) entry (\S+) \((\w+)\)\.", (3, 4, 2, 1, 0)),
    )
    for pattern, order in layouts:
        if match := re.fullmatch(pattern, line):
            return Row(*(match.group(i + 1) for i in order))
    raise ValueError("unrecognized evidence row")


def index_archive(lines):
    index, seen = {}, set()
    for number, line in enumerate(lines, 1):
        row = parse(line)
        if row is None:
            continue
        if row.ref in seen or row.role not in ROLES or row.status not in ACTIVE + INACTIVE:
            raise ValueError("duplicate reference or malformed source")
        seen.add(row.ref)
        if row.status in ACTIVE:
            key = row.role, row.left
            if key in index:
                raise ValueError("ambiguous current source")
            index[key] = number, row
    return index


def verified_chain(index, project):
    values, sources, visited = [], [], {project}
    left = project
    for role in ROLES:
        if (role, left) not in index:
            raise ValueError("missing link")
        line, row = index[role, left]
        if row.right in visited:
            raise ValueError("cycle")
        visited.add(row.right)
        values.extend((row.ref, row.right))
        sources.extend((line, line))
        left = row.right
    return json.dumps(dict(zip(FIELDS, values, strict=True)), separators=(",", ":")), sources


def question(project, split, i):
    if split == "replication":
        split = "test"
    query = {
        "train": f"Trace the release for project {project}.",
        "dev": f"Find the release evidence for the project called {project}.",
        "test": f"Audit project {project} from its assigned function to its maintainer and release date.",
    }[split]
    return (query + " Use only current, approved or confirmed entries. Ignore rejected, void and "
            "superseded entries. Give the binding reference and exact code symbol, then the ownership "
            "reference and full owner name, then that owner's release reference and ISO date. "
            f"Use the JSON schema. Ignore support ticket {7000 + i}.")


def build(split, filler_count):
    rng = random.Random("semantic-layout-v1:" + split)
    rows = make_rows(split)
    projects = identities(split)
    layouts = STYLES["test" if split == "replication" else split]
    styles = {}
    for i, (project, symbol, owner) in enumerate(projects):
        for key in (project, symbol, owner):
            styles[key] = layouts[i % len(layouts)]
    lines = [render(r, styles[r.left]) for r in rows]
    if any(parse(line) != row for line, row in zip(lines, rows, strict=True)):
        raise ValueError("render mismatch")
    for i in range(filler_count):
        value = rng.randrange(100, 999)
        lines.append(f"Log {i+1000000} from station {i % 91} reports level {value} "
                     f"and delay {i % 39} ms, with no outstanding work.")
    rng.shuffle(lines)
    index = index_archive(lines)
    answers = []
    for i, (project, symbol, owner) in enumerate(projects[:COUNTS[split]]):
        answer, sources = verified_chain(index, project)
        values = json.loads(answer)
        if values["b_symbol"] != symbol or values["d_owner"] != owner:
            raise ValueError("chain mismatch")
        answers.append(dict(seed=f"semantic-v1-{split}-{i}", question=question(project, split, i),
                            answer=answer, sources=sources, style=styles[project]))
    return dict(archive="\n".join(lines), examples=answers, response_format=FORMAT, task="semantic-v1")


def manifest(split, count, data):
    return dict(split=split, filler_count=count, archive_sha256=digest(data["archive"]),
                examples_sha256=digest(json.dumps(data["examples"], sort_keys=True)), response_format=FORMAT)


def frozen(path):
    meta = json.loads(path.read_text())
    split, count = meta["split"], meta["filler_count"]
    kwargs = {}
    if meta.get("task") == "intent-v1":
        from qwen4_intent_data import build as builder, intent_manifest as describe
        if "replication_pairs" in meta:
            kwargs = {"replication_pairs": meta["replication_pairs"]}
    else:
        builder, describe = build, manifest
    data = builder(split, count, **kwargs)
    if describe(split, count, data, **kwargs) != meta:
        raise ValueError("frozen semantic dataset changed")
    return meta, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir()
    for split, count in zip(COUNTS, (14550, 14550, 14380, 14380), strict=True):
        data = build(split, count)
        (args.output / f"{split}.json").write_text(json.dumps(manifest(split, count, data), indent=2))
        if split in ("train", "dev"):
            name = "teacher.json" if split == "train" else "dev_teacher.json"
            (args.output / name).write_text(json.dumps(data))
