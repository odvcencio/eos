"""Build deterministic deployment kits and a self-contained public Colab rerun."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

NOTEBOOK = "374f14a94f081fa7be21a5c8f8c46bbb2d9b19611660df8052b14bf77b210316"
BASE = "cb98ed9b46a6b4660fd1317545f07f0b23760f16355f90a8b7353e145656ab42"
MODELS = {
    "focus": "dcf4164e6f23e5384f0caa62d347a4858a80897baff1076df28d2a483f669804",
    "refined": "aaf763e90cd93367f3f3a971572e3826415518ac0e2a31f7be058011537c5285",
    "sense": "aca32162013c50324a1e5486dbf935a1a2609114086c56f5c4659129cea998a5",
}
EXTRA = (
    "span",
    "span_checks",
    "screen",
    "joint",
    "follow",
    "sketch",
    "hybrid_checks",
    "flip",
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def archive(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, body in sorted(files.items()):
            if Path(name).is_absolute() or ".." in Path(name).parts or "\\" in name:
                raise ValueError(name)
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = (0o100755 if name == "eos-omni" else 0o100644) << 16
            z.writestr(entry, body, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(buf) as z:
        if z.testzip() or {k: z.read(k) for k in z.namelist()} != files:
            raise ValueError("archive verification failed")
    return buf.getvalue()


def kit(previous, cli, arch, candidate):
    data = {"eos-omni": cli.read_bytes()}
    machine = {"ARM64": 183, "x86_64": 62}[arch]
    if (
        data["eos-omni"][:6] != b"\x7fELF\x02\x01"
        or int.from_bytes(data["eos-omni"][18:20], "little") != machine
    ):
        raise ValueError("incorrect ELF executable or architecture")
    for k, h in MODELS.items():
        name = f"omni-563k-{k}.omni"
        body = (previous / "omni-release" / name).read_bytes()
        if digest(body) != h:
            raise ValueError("unexpected model " + k)
        data[name] = body
    if candidate is None:
        raise ValueError("missing Search checkpoint")
    new = candidate.read_bytes()
    if (
        digest(new)
        != "7764fe1ec78ea596b0791833d17c032de0ad8fef01407cc41742b7dd881e9fe5"
    ):
        raise ValueError("unexpected Search checkpoint")
    data["omni-563k-search-2080.omni"] = new
    data["README.md"] = Path(__file__).with_name("FOCUS_SEARCH.md").read_bytes()
    data["SHA256SUMS"] = "".join(
        f"{digest(v)}  {k}\n" for k, v in sorted(data.items())
    ).encode()
    return archive(data)


def cell(label, source, kind="code"):
    if kind == "code":
        compile(source, label, "exec")
    return dict(
        id=label,
        cell_type=kind,
        metadata={},
        source=source.splitlines(True),
        **(dict(execution_count=None, outputs=[]) if kind == "code" else {}),
    )


def notebook(previous):
    raw = (previous / "EOS-Omni-563k-Colab.ipynb").read_bytes()
    if digest(raw) != NOTEBOOK:
        raise ValueError("unexpected base notebook")
    cells = {c["id"]: "".join(c["source"]) for c in json.loads(raw)["cells"]}
    source = cells["sources"]
    line = next(s for s in source.splitlines() if s.startswith("payload=base64."))
    payload = base64.b64decode(line.split("'")[1], validate=True)
    if digest(payload) != BASE:
        raise ValueError("unexpected base payload")
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        inputs = {k: z.read(k) for k in z.namelist()}
    for suffix in EXTRA:
        f = f"word_{suffix}.py"
        if f in inputs:
            raise ValueError(f)
        inputs[f] = Path(__file__).with_name(f).read_bytes()
    for name, body in inputs.items():
        if name.endswith(".py"):
            compile(body, name, "exec")
    payload = archive(inputs)
    code = source.splitlines()
    for i, s in enumerate(code):
        if s.startswith("payload="):
            code[i] = (
                f"payload=base64.b64decode({base64.b64encode(payload).decode()!r},validate=True)"
            )
        if s.startswith("expected="):
            code[i] = f"expected={digest(payload)!r}"
        if s.startswith("allowed="):
            code[i] = f"allowed={sorted(inputs)!r}"
        if s.startswith('run("word_run.py"'):
            code[i] = ""
    note = cell(
        "about",
        """# EOS Omni 563k · Focus search
Use a GPU runtime. The default checks synthetic examples and compares Q4 with three-bit vectors plus term hashes on eight NanoBEIR tasks. It uses the previously selected 0.20 word-match weight. **Full** also rebuilds public training splits, recalibrates the index on development queries, trains the joint models, tests sparse changes to the sign dictionary, and runs the larger evaluation panels. Full can take substantial time, bandwidth and Colab compute units.

This notebook uses embedded experiment scripts and a verified public-data checkpoint. It runs in a fresh temporary folder. There is no Drive mount, local corpus upload, or specialist selection. Only model files and benchmark reports are included in the download. The Linux CLI is distributed separately.
""",
        "markdown",
    )
    config = cell(
        "settings",
        """# @title Choose the experiment
preset = "quick" # @param ["quick", "full"]
assert preset in ("quick","full")
""",
    )
    evaluate = cell(
        "experiment",
        """# @title Test the frozen control and run the selected comparison
import json
run("word_span_checks.py")
run("word_hybrid_checks.py")
if preset=="quick":
    manifest=json.loads((root/"word_fresh.json").read_text())
    (root/"nano.json").write_text(json.dumps({k:v for k,v in manifest.items() if k.startswith("nano")}))
    run("fetch.py","nano.json")
    (root/"words/sketch-dev.json").write_text(json.dumps({"selected":{"3":0.2,"4":0.2},"source":"previous development calibration"}))
    run("word_sketch.py","nano")
else:
    for name in ("word_data","similarity_data","word_negation","word_fresh","word_more","word_wide"):
        run("fetch.py",name+".json")
    for name in ("prepare","lineage","replay","screen","joint"):
        run("word_"+name+".py")
    run("word_follow.py","export","beir","nano","transfer","domains")
    run("word_sketch.py","dev","beir","nano","domains","full")
    run("word_flip.py")
""",
    )
    summary = cell(
        "results",
        """# @title Show mean nDCG@10 and save results
for path in sorted((root/"words").glob("sketch-*.json")):
    result=json.loads(path.read_text())
    if "scores" not in result:continue
    tasks=result["scores"]
    for variant in ("4dense","3dense","3terms","4terms"):
        print(path.stem,variant,round(sum(row[variant]["mean"] for row in tasks.values())/len(tasks),5))
output=root/"EOS-Omni-Focus-results.zip"
with zipfile.ZipFile(output,"w",compression=zipfile.ZIP_DEFLATED) as z:
    hashes={}
    for f in sorted((root/"words").rglob("*")):
        if f.suffix not in (".json",".npy",".omni") or not f.name.startswith(("joint-","span-","flip-","sketch-","omni-")):
            continue
        name=str(f.relative_to(root/"words"))
        hashes[name]=hashlib.sha256(f.read_bytes()).hexdigest()
        z.write(f,name)
    z.writestr("manifest.json",json.dumps(hashes))
print(output,hashlib.sha256(output.read_bytes()).hexdigest())
""",
    )
    download = cell(
        "download",
        """from google.colab import files
files.download(str(output))
""",
    )
    doc = dict(
        nbformat=4,
        nbformat_minor=5,
        metadata=dict(
            accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3")
        ),
        cells=[
            note,
            config,
            cell("sources", "\n".join(code)),
            cell("software", cells["software"]),
            evaluate,
            summary,
            download,
        ],
    )
    return (json.dumps(doc, ensure_ascii=False, indent=1) + "\n").encode()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--amd64", type=Path)
    p.add_argument("--arm64", type=Path)
    p.add_argument("--candidate", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    products = {"EOS-Omni-Focus-Colab.ipynb": notebook(args.previous)}
    for name, binary in (("x86_64", args.amd64), ("ARM64", args.arm64)):
        if binary:
            products[f"EOS-Omni-Focus-Linux-{name}.zip"] = kit(
                args.previous, binary, name, args.candidate
            )
    for name, data in products.items():
        (args.out / name).write_bytes(data)
        print(name, len(data), digest(data))
    (args.out / "SHA256SUMS").write_text(
        "".join(f"{digest(data)}  {name}\n" for name, data in products.items())
    )
