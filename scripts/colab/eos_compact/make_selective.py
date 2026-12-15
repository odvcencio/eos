"""Build the optional Colab trial of a note reader that can decline."""

import argparse
import json
from pathlib import Path

from make_addon import ADDON_FILES
from make_notebook import cell, notebook, source_zip

FILES = [p for p in ADDON_FILES if p != "calibrate_addon.py"]
FILES.extend(["selective.py", "notes.py", "note_choices.py", "score_notes.py"])


def build(root):
    doc = notebook(source_zip(root, FILES))
    source, runtime = doc["cells"][2], doc["cells"][4]
    doc["cells"] = [
        cell(
            "overview",
            """# EOS Needle LM · Learn when to decline

Choose an L4 or A100 GPU. Upload `EOS-Needle-Starter.zip` and `EOS-Notes.zip` in the Files sidebar. Use the public experiment files from the same run. Compute units accrue while connected. The notebook regenerates public routing examples and never needs Drive or a private checkout.

The **verify** reader sees a question and up to three candidate notes from the training collection. During training, each question is removed from its own search results. The language model learns to produce A, B, C, or a question mark when none of the notes gives the reference answer. Model selection uses the development set. Evaluation reports exact match over all test questions, precision among answers given, coverage, abstentions and malformed outputs separately. This is an experimental selection model. Even when it answers, it can be wrong.""",
            True,
        ),
        source,
        cell(
            "inputs",
            """# @title Check the two uploads
starter = Path("/content/EOS-Needle-Starter.zip")
dataset = Path("/content/EOS-Notes.zip")
for f in [starter,dataset]:
    if not f.is_file() or f.is_symlink():
        raise FileNotFoundError(f"Upload {f.name} to the Files sidebar")
    print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())""",
        ),
        runtime,
        cell(
            "train",
            """# @title Train the reader on the frozen compact base
import time, os
out = Path("/content") / f"eos-verify-{time.time_ns()}.zip"
subprocess.run([sys.executable, "-u", "selective.py", "--out", str(out), "train",
                "--kit", str(starter), "--dataset", str(dataset)],
               check=True, cwd=root, env={**os.environ,"OMP_NUM_THREADS":"4",
                                          "MKL_NUM_THREADS":"4","RAYON_NUM_THREADS":"6"})""",
        ),
        cell(
            "download",
            """# @title Save the reader and both evaluations
from google.colab import files
files.download(str(out))""",
        ),
        cell(
            "install",
            """Save the archive before releasing the runtime. Use the unpack and packaging instructions in the compact EOS guide. The new reader is loaded only with the notes option. Choose `--use verify --json` to distinguish an abstention from an invalid response.""",
            True,
        ),
    ]
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.write_text(json.dumps(build(Path(__file__).resolve().parent), indent=1) + "\n")
