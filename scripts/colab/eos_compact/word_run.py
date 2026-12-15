"""Recipe for rebuilding or training the context layers of EOS Omni 563k."""

import argparse
import hashlib
from pathlib import Path
import os
import subprocess
import sys
import zipfile

PRESETS = ("repack", "refit", "evaluate", "research")


def commands(preset):
    if preset not in PRESETS:
        raise ValueError("unknown preset")
    if preset != "repack":
        for manifest in ("word_data", "similarity_data", "word_negation"):
            yield "fetch.py", manifest + ".json"
        yield ("word_prepare.py",)
        yield ("word_lineage.py",)
        yield ("word_replay.py",)
    if preset in ("refit", "research"):
        yield "word_gate.py", "--train"
        yield "word_focus.py", "--train"
        yield ("word_cues.py",)
    if preset == "refit":
        yield "word_final.py", "--refit"
    if preset in ("evaluate", "research"):
        for manifest in ("word_more", "word_fresh", "word_wide"):
            yield "fetch.py", manifest + ".json"
        yield ("check_large_search.py",)
        yield ("word_focus.py",)
        yield (
            "-c",
            "from word_focus import Enhanced; from word_transfer import evaluate; from word_domains import domains; e=Enhanced(); evaluate(e,'focus'); domains(e,'focus')",
        )
        yield ("word_fresh.py",)
        yield "word_fresh.py", "--panel", "full"
        yield ("word_wide.py",)
    if preset == "research":
        yield "word_rotate.py", "--train"
        yield ("word_rotate.py",)
        yield "word_sweep.py", "--train"
        yield ("word_sweep.py",)
        yield "word_final.py", "--train"
    if preset in ("evaluate", "research"):
        yield ("word_final.py",)
        yield "word_final.py", "--full"
    yield (
        "word_export.py",
        "--focus",
        "words",
        "--calibrated",
        "words",
        "--dest",
        "models",
    )
    if preset != "repack":
        yield "check_word.py", "--folder", "models"


def collect(folder, out):
    files = []
    for d, extensions in (("models", {".pyz", ".omni"}), ("words", {".npy", ".json"})):
        for p in sorted((folder / d).iterdir()):
            if p.suffix in extensions and p.is_file() and not p.is_symlink():
                files.append(p)
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED) as z:
        lines = []
        for f in files:
            name = f.relative_to(folder).as_posix()
            data = f.read_bytes()
            z.writestr(name, data)
            lines.append(hashlib.sha256(data).hexdigest() + "  " + name + "\n")
        z.writestr("SHA256SUMS", "".join(lines))
    with zipfile.ZipFile(out) as z:
        if z.testzip() is not None:
            raise ValueError("bad archive")


def run(preset, folder, plan=False):
    if not plan and (folder / "models").exists():
        raise FileExistsError("use a new notebook setup directory")
    env = {
        **os.environ,
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "RAYON_NUM_THREADS": "6",
    }
    for cmd in commands(preset):
        print(" ".join(cmd), flush=True)
        if cmd[0] != "-c" and not (folder / cmd[0]).is_file():
            raise FileNotFoundError(cmd[0])
        if not plan:
            subprocess.run(
                [sys.executable, "-u", *cmd], check=True, cwd=folder, env=env
            )
    if not plan:
        collect(folder, folder / "EOS-Omni-563k-outputs.zip")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("preset", choices=PRESETS)
    parser.add_argument("--plan", action="store_true")
    options = parser.parse_args()
    run(options.preset, Path.cwd(), options.plan)
