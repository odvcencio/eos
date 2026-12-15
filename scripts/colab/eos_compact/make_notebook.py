"""Build a standalone Colab notebook from the explicit public experiment file list."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

from export import checked
from run import FILES


def source_zip(root, names=FILES):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in sorted(names):
            if Path(name).name != name or Path(name).suffix not in {".py", ".json", ".jsonl"}:
                raise ValueError(name)
            path = checked(root, name)
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o600 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
    return buf.getvalue()


def cell(key, text, markdown=False):
    data = {
        "id": key,
        "cell_type": "markdown" if markdown else "code",
        "metadata": {},
        "source": text.strip().splitlines(keepends=True),
    }
    if not markdown:
        data.update(execution_count=None, outputs=[])
    return data


def setup(blob):
    code = base64.b64encode(blob).decode("ascii")
    return (
        '''# @title Verify and unpack the experiment sources
import base64, hashlib, io, sys, subprocess, zipfile
from pathlib import Path
expected = "'''
        + hashlib.sha256(blob).hexdigest()
        + '''"
archive = base64.b64decode("'''
        + code
        + """", validate=True)
if hashlib.sha256(archive).hexdigest() != expected:
    raise ValueError("source archive digest mismatch")
root = Path("/content") / ("eos-compact-" + expected[:12])
root.mkdir(mode=0o700, exist_ok=True)
if root.is_symlink():
    raise ValueError(root)
with zipfile.ZipFile(io.BytesIO(archive)) as src:
    for member in src.infolist():
        name = member.filename
        if member.is_dir() or Path(name).name != name or name in (".", ".."):
            raise ValueError("unexpected notebook resource")
        dst, content = root / name, src.read(member)
        if dst.is_symlink() or (dst.exists() and dst.read_bytes() != content):
            raise FileExistsError(dst)
        if not dst.exists():
            with dst.open("xb") as f:
                f.write(content)
print(root, expected)
"""
    )


def notebook(blob):
    cells = [
        cell(
            "overview",
            """# EOS compact model experiments

Train an English text embedder, a causal language model with optional needles, or both. The models use separate tokenizers and losses. The embedder never handles routing.

Select a Colab **A100** runtime with high RAM. These experiments consume compute units and download public data. Compact trains the portable embedders, a decoder, seven skills and two experimental ways of reading related public notes. Donors tests Inkling and Qwen4 initialization and trains a four-needle model. Research adds extended pretraining, more architectures, the ten-layer instruction model and slower benchmarks. All presets can take hours. No Drive mount, access token or checkout is required.

Run the setup and preview cells first. Training writes checkpoints under the displayed runtime directory. Rerunning the training cell checks completed steps and resumes interrupted pretraining on the same VM. Download the output before disconnecting. Start a fresh runtime when switching presets. A new VM starts without the previous files.""",
            True,
        ),
        cell(
            "settings",
            """# @title Choose a recipe
target = "both"  # @param ["both", "embedder", "language"]
preset = "compact"  # @param ["compact", "donors", "research"]
""",
        ),
        cell("sources", setup(blob)),
        cell(
            "preview",
            """# @title Preview commands
options = [target] + {"compact":["--compact"],"donors":[],"research":["--research"]}[preset]
def run_script(*args):
    subprocess.run([sys.executable, "-u", *args], cwd=root, check=True)
run_script("run.py", *options, "--plan")""",
        ),
        cell(
            "runtime",
            """# @title Check the GPU and prepare dependencies
import torch
if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("Select a Colab A100 runtime and reconnect")
print(torch.__version__, torch.cuda.get_device_name())
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==5.24.1", "tokenizers==0.23.3",
                "safetensors", "pyarrow==23.0.1", "scikit-learn==1.6.1",
                "pyahocorasick==2.2.0", "requests"], check=True)""",
        ),
        cell(
            "train",
            """# @title Train and evaluate on public data
run_script("run.py", *options)""",
        ),
        cell(
            "download",
            """# @title Download selected checkpoints and metrics
from google.colab import files
import time
out = root / f"eos-{target}-{preset}-{time.time_ns()}.zip"
run_script("export.py", *options, "--out", str(out))
files.download(str(out))""",
        ),
        cell(
            "note-inputs",
            """# @title Optional notes for the selective reader and the date classifier
export_notes = False  # @param {type:"boolean"}
if export_notes:
    if target == "embedder" or preset == "donors":
        raise ValueError("Use the compact or research language recipe for the notes")
    from google.colab import files
    import tempfile
    note_file = Path(tempfile.mkdtemp(dir=root)) / "EOS-Notes.zip"
    run_script("-c", "from export import archive; from pathlib import Path; import sys; "
               "archive(Path('.'), Path(sys.argv[1]), ['notes.jsonl.gz', "
               "'examples/notes_closed_dev.jsonl', 'examples/notes_closed.jsonl'])",
               str(note_file))
    files.download(str(note_file))""",
        ),
        cell(
            "notes",
            """### CPU packaging

The archive includes a SHA-256 manifest, portable checkpoints, tokenizer files and evaluation reports. Use the packaging commands in the EOS compact guide. A sealed base and each attached needle have matching identities. Keep needles trained against different checkpoints in separate directories.""",
            True,
        ),
    ]
    cells[2]["metadata"] = {"collapsed": True, "cellView": "form"}
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    blob = source_zip(Path(__file__).resolve().parent)
    args.out.write_text(json.dumps(notebook(blob), indent=1, ensure_ascii=False) + "\n")
    print("source SHA-256", hashlib.sha256(blob).hexdigest(), args.out)
