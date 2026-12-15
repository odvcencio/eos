"""Self-contained Colab experiment for Omni 563k and its frozen checkpoints."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

from export import checked
from make_notebook import cell, source_zip

FILES = """
beir.py bench_encoders.py bench_static.py bench_tiny.py check_large_search.py check_word.py
compare_retrieval.py fetch.py portable.py prepare_retrieval.py publicref.py references.json
retrieval_data.json short_queries.json similarity_data.json
word_adapt.py word_bench.py word_cues.py word_data.json word_domains.py word_export.py
word_final.py word_focus.py word_fresh.json word_fresh.py word_gain.py word_gate.py word_lineage.py
word_more.json word_neg.py word_negation.json word_pick.py word_pool.py word_portable.py
word_prepare.py word_replay.py word_rotate.py word_run.py word_study.py word_sweep.py
word_transfer.py word_wide.json word_wide.py
""".split()

CHECKPOINTS = {
    "omni-563k.pyz": "omni-563k.pyz",
    "words/choice.json": "colab/word-base/choice.json",
    "words/gate.npy": "colab/word-gate/gate.npy",
    "words/tuned.npy": "colab/word-calibration/tuned.npy",
    "words/release.json": "colab/word-calibration/release.json",
    "words/focus.npy": "colab/word-focus/focus.npy",
    "words/focus-rows.npy": "colab/word-focus/focus-rows.npy",
}


BUNDLED = "eos_omni_563k_colab.ipynb"
PINNED = {
    "omni-563k.pyz": "79807000ab6b45e373770f3ce5ad80c5c3693e9cab87cbb611eed8964b8a6114",
    "words/choice.json": "670e1c05e1d2e24be298fe04133efbd3a0d613c7335c011adc04705d2fba0cef",
    "words/gate.npy": "7e844e60f87a1fefd10eb34f748f8c822b59703f3d481e50522c42fa814b978c",
    "words/tuned.npy": "56146891912ac31c9f3c37bd32d21a268d7fdb58e32a5bfbc37d26c376b5469d",
    "words/release.json": "a0c840b76850225b5d4ef1c6c01eaa35e9813806bfca705e1a6a8eae3a0356c1",
    "words/focus.npy": "7bbb0b7a4b0352d7a072ec958e190e415dfc8062d8e3cfc9a87b8679d7153627",
    "words/focus-rows.npy": "1fd4c33679f8f5853f5ecb6cc0e449a467adc7047219ad7742892c5a0e62fd24",
}


def bundled_weights(path):
    """Recover exactly the public checkpoints, without executing any notebook code."""
    with path.open("rb") as f:
        data = f.read(3_000_001)
    if len(data) > 3_000_000:
        raise ValueError("unexpected notebook size")
    sources = [
        "".join(c["source"])
        for c in json.loads(data)["cells"]
        if c["cell_type"] == "code" and c["id"] == "sources"
    ]
    if len(sources) != 1:
        raise ValueError("expected one sources cell")
    prefix, suffix = "payload=base64.b64decode('", "',validate=True)"
    values = [
        s[len(prefix) : -len(suffix)]
        for s in sources[0].splitlines()
        if s.startswith(prefix) and s.endswith(suffix)
    ]
    if len(values) != 1:
        raise ValueError("expected one embedded archive")
    blob = base64.b64decode(values[0], validate=True)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        if (
            len(names) > 128
            or len(names) != len(set(names))
            or not PINNED.keys() <= set(names)
        ):
            raise ValueError("invalid embedded checkpoint list")
        weights = {}
        for name, want in PINNED.items():
            if z.getinfo(name).file_size > 600000:
                raise ValueError("unexpected checkpoint length")
            payload = z.read(name)
            if hashlib.sha256(payload).hexdigest() != want:
                raise ValueError("checkpoint changed: " + name)
            weights[name] = payload
    return weights


def package(source, run=None):
    weights = bundled_weights(source.parent / BUNDLED) if run is None else None
    data = io.BytesIO(source_zip(source, FILES))
    with zipfile.ZipFile(data, "a") as z:
        for name, src in CHECKPOINTS.items():
            if weights is None:
                f = checked(run, src)
                if f.stat().st_size > 600000:
                    raise ValueError("unexpected checkpoint length")
                content = f.read_bytes()
            else:
                content = weights[name]
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o600 << 16
            z.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED)
    return data.getvalue()


def setup(payload):
    return (
        """# @title Check the experiment archive and unpack to a fresh folder
import base64, hashlib, io, subprocess, sys, tempfile, zipfile
from pathlib import Path
expected=__EXPECTED__
payload=base64.b64decode(__PAYLOAD__,validate=True)
allowed=__NAMES__
if hashlib.sha256(payload).hexdigest()!=expected:
    raise ValueError("experiment payload changed")
root=Path(tempfile.mkdtemp(prefix="eos-omni-563k-",dir="/content"))
with zipfile.ZipFile(io.BytesIO(payload))as z:
    if sorted(z.namelist())!=allowed:
        raise ValueError("unexpected experiment files")
    for name in allowed:
        path=root/name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError("unexpected notebook resource")
        path.parent.mkdir(exist_ok=True)
        with path.open("xb")as stream:
            stream.write(z.read(name))
print(root, expected)
def run(*args):
    subprocess.run([sys.executable,"-u",*args],check=True,cwd=root)
run("word_run.py",preset,"--plan")
""".replace("__EXPECTED__", repr(hashlib.sha256(payload).hexdigest()))
        .replace("__PAYLOAD__", repr(base64.b64encode(payload).decode("ascii")))
        .replace("__NAMES__", repr(sorted([*FILES, *CHECKPOINTS])))
    )


def notebook(payload):
    cells = [
        cell(
            "overview",
            """# EOS Omni 563k · Context in half a megabyte

Run all cells in order. This standalone English embedder returns one 512-dimensional vector. The starting point is our original public-data one-bit table. These experiments keep its signs and token IDs fixed. There is no routing, text generation or private EOS data in this notebook.

* **repack** builds the published files and compares example rankings on a CPU. This is the default. It includes the trained weights and needs no dataset downloads.
* **refit** trains the 113- and 221-weight networks on a Colab GPU. It retains the selected pooling coefficients, rebuilds the original public training split, draws 368,640 examples from nine sources, fits both regularization levels for the larger network, calibrates the optional English negation treatment on NLI development data and checks CPU parity.
* **evaluate** uses the published checkpoints and evaluates them on public retrieval, similarity, paraphrase, negation and few-shot classification tasks.
* **research** refits and evaluates, then repeats the lexical cue and three-seed experiments. This preset reselects its checkpoint from the validation loss.

Choose a high-RAM **T4 or faster** for the GPU presets. They fetch several GB of public data, consume compute units and may take an hour or longer. Training results can vary with hardware and library versions. For a new run, rerun the setup cell to create a clean folder. There is no Drive mount or credential step. Download the archive before disconnecting and deleting the runtime.""",
            True,
        ),
        cell(
            "settings",
            """# @title Select experiment
preset = "repack"  # @param ["repack", "refit", "evaluate", "research"]
""",
        ),
        cell("sources", setup(payload)),
        cell(
            "software",
            """# @title Prepare the runtime
from importlib.metadata import version, PackageNotFoundError
pins = {"tokenizers":"0.23.3"}
if preset!="repack":
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Choose a GPU runtime for this preset")
    print(torch.__version__,torch.cuda.get_device_name())
    pins.update(pyarrow="23.0.1", scipy="1.16.3")
missing = []
for name,requested in pins.items():
    try:
        if version(name)==requested:
            continue
    except PackageNotFoundError:
        pass
    missing.append(name+"=="+requested)
if missing:
    run("-m","pip","install","-q",*missing)
print("Runtime ready")
""",
        ),
        cell(
            "models",
            """# @title Run in a fresh Python process
run("word_run.py",preset)
""",
        ),
        cell(
            "rank",
            '''# @title Compare statements and inspect the exact model sizes
query = "A dog chased a small cat"  # @param {type:"string"}
candidate_a = "The dog chased the cat"  # @param {type:"string"}
candidate_b = "The cat chased the dog"  # @param {type:"string"}
demo = """
from pathlib import Path
import sys, numpy as np
from portable import Encoder as Original
from word_portable import Encoder
for p in [Path("omni-563k.pyz"),*sorted(Path("models").glob("*.omni"))]:
    enc=(Original if p.suffix==".pyz" else Encoder)(p)
    q,a,b=[enc.embed(x) for x in sys.argv[1:]]
    assert q.shape==(512,) and np.isfinite([q,a,b]).all()
    print(f"{p.name:<26} {p.stat().st_size:>6} bytes    A {q@a:.5f}   B {q@b:.5f}")
"""
run("-c",demo,query,candidate_a,candidate_b)
''',
        ),
        cell(
            "download",
            """# @title Download checkpoints and measurements
from google.colab import files
output = root/"EOS-Omni-563k-outputs.zip"
print(output,hashlib.sha256(output.read_bytes()).hexdigest())
files.download(str(output))
""",
        ),
        cell(
            "guide",
            """Use one model for both documents and queries. Re-embed the index after switching. A **.omni** file holds data only and loads in the EOS CPU runtime. Its **.pyz** companion includes a Python entry point with the same data. Run trusted copies only. The directory `words` in the output contains the learned coefficients and reports. The cosine of two embeddings measures similarity. It cannot determine whether two statements are logically equivalent.""",
            True,
        ),
    ]
    return dict(
        cells=cells,
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
        nbformat=4,
        nbformat_minor=5,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--run",
        type=Path,
        help="use explicit checkpoints from a trusted run instead of the bundled notebook",
    )
    ap.add_argument("--out", required=True, type=Path)
    opt = ap.parse_args()
    blob = package(Path(__file__).resolve().parent, opt.run)
    opt.out.write_text(
        json.dumps(notebook(blob), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Payload SHA-256", hashlib.sha256(blob).hexdigest(), opt.out)
