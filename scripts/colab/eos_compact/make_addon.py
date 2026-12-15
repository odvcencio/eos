"""Build the standalone, incremental Colab trainer. No checkpoint data in the notebook."""

import argparse
import json
from pathlib import Path
from make_notebook import source_zip, cell, notebook, setup

ADDON_FILES = """
addon.py addon_kit.py addon_examples.py bank.py bench_bank.py check_gates.py compare_deployment.py calibrate_addon.py
deployment.py evaluate_lm.py export.py gates.py lm.py prepare.py qa_common.py records.py robust_gates.py
run.py tasks.py train_addon.py train_needles.py unpack.py weekday_cases.py
""".split()


def build(root):
    blob = source_zip(root, ADDON_FILES)
    doc = notebook(blob)
    # Reuse the same dependency checks and deterministic source verifier.
    doc["cells"] = [
        cell(
            "overview",
            """# Add a needle to an existing EOS language model

Use a Colab L4 or A100 runtime. This trains **one** new adapter with a frozen decoder and seven frozen skills. Upload `EOS-Needle-Starter.zip` through the Files sidebar. The starter contains only a tokenizer, a public-data checkpoint and its adapters. The notebook rebuilds routing examples from public country and element data using pinned checksums. No Drive mount, repository, account token or original pretraining session is required. Compute units are charged while the runtime is connected.

The default demonstration trains English dates to ISO form, and pairs that skill with geography and chemistry. Date values are disjoint between splits. The test also pairs dates with ordering, an unseen combination. Follow the last cell to install the result. The runtime never computes dates itself. To study interference between skills, enable `expose` to practice with the frozen adapters that also activate on a single-task question. The `ordering_pairs` option adds 384 mixed training examples to the date demo and makes the ordering pairing a trained combination. Both settings are off for the transfer baseline. The notebook evaluates a second set of 1,000 new dates separately.

For another skill, upload your own **non-sensitive** JSONL and fill in both the filename and the new ID. Each line has string fields `split` (train, dev or test), `question`, `answer` and optionally `context`. Use disjoint questions or documents. Include single-task training examples. A mixed example has a `partner`, such as `geography`, and a single `answer` with two values separated by ` | ` in question order. Provide enough varied examples to fit and test the gate. Contextual questions require a passage when the checkbox is on. This notebook uses short answers, up to 16 evaluation tokens for single tasks or 24 for pairs. Keep examples within the selected training length including the answer. The default dates are generated in Colab.""",
            True,
        ),
        cell(
            "calibration",
            """**Optional calibration for dates.** To reproduce the recommended variant select `expose`, `ordering_pairs` and `calibrate_dates`. Upload `EOS-Notes.zip` as well as the starter. Calibration refits just the date classifier with additional requests, unrelated date mentions and public training questions. This step measures interference and evaluates new phrasings separately. The calibrated result reports `calibration.json`. The uncalibrated result stays in the session as `source`.""",
            True,
        ),
        cell(
            "settings",
            """# @title Choose a starter and task
starter = "EOS-Needle-Starter.zip"  # @param {type:"string"}
needle_id = "dates"  # @param {type:"string"}
custom_jsonl = ""  # @param {type:"string"}
requires_context = False  # @param {type:"boolean"}
epochs = 5  # @param {type:"integer"}
length = 96  # @param {type:"integer"}
expose = False  # @param {type:"boolean"}
ordering_pairs = False  # @param {type:"boolean"}
# Optional date demonstration only. Upload EOS-Notes.zip for extra negative examples.
calibrate_dates = False  # @param {type:"boolean"}
""",
        ),
        cell("sources", setup(blob)),
        cell(
            "inputs",
            """# @title Verify uploaded inputs
def input_file(name, suffix):
    if not name.endswith(suffix) or Path(name).name != name:
        raise ValueError(f"Expected one {suffix} filename in /content")
    path = Path("/content") / name
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(f"Upload {name} in the Colab Files sidebar")
    return path

kit = input_file(starter, ".zip")
dataset = input_file(custom_jsonl, ".jsonl") if custom_jsonl else None
if calibrate_dates and dataset:
    raise ValueError("Extra public calibration applies only to the date exercise")
background = input_file("EOS-Notes.zip", ".zip") if calibrate_dates else None
print("Starter SHA-256", hashlib.sha256(kit.read_bytes()).hexdigest())
if dataset is None and (needle_id != "dates" or requires_context):
    raise ValueError("Upload custom JSONL or select the dates demo without a passage requirement")
""",
        ),
        doc["cells"][4],
        cell(
            "train",
            """# @title Train, compare with the previous model and export the new needle
import os, time
out = Path("/content") / f"eos-new-needle-{time.time_ns()}.zip"
args = [sys.executable, "-u", "addon.py", "--kit", str(kit), "--out", str(out),
        "--id", needle_id, "--epochs", str(epochs), "--length", str(length)]
if dataset:
    args.extend(["--data", str(dataset)])
if ordering_pairs and dataset is None:
    args.extend(["--ordering-pairs", "384"])
if expose:
    args.append("--expose")
if requires_context:
    args.append("--requires-context")
subprocess.run(args, cwd=root, check=True, env={**os.environ, "OMP_NUM_THREADS":"4",
                                              "MKL_NUM_THREADS":"4", "RAYON_NUM_THREADS":"6"})
if background:
    source = out
    out = Path("/content") / f"eos-calibrated-{time.time_ns()}.zip"
    subprocess.run([sys.executable, "-u", "calibrate_addon.py", "--kit", str(kit),
                    "--trained", str(source), "--notes", str(background), "--out", str(out)],
                   cwd=root, check=True, env={**os.environ, "OMP_NUM_THREADS":"4",
                                              "MKL_NUM_THREADS":"4", "RAYON_NUM_THREADS":"4"})
""",
        ),
        cell(
            "download",
            """# @title Save the trained factors, gate and evaluation
from google.colab import files
files.download(str(out))
""",
        ),
        cell(
            "install",
            """### Attach the new skill

Download the result before disconnecting the GPU. The result contains the new factors under `new/adapters`, an evaluation summary and hashes. Custom input text is left out of the result. The synthetic demonstration also saves its test cases and predictions. The metrics compare automatic routing with and without the new skill. Check for regressions before enabling it.

Use the EOS compact guide to unpack the starter and result, then run `eos-needle-lm pack --source starter/base --adapters starter/bank --adapters result/new/adapters --out expanded`. Keep the original bundle as a control. Files for different bases are incompatible.""",
            True,
        ),
    ]
    next(c for c in doc["cells"] if c["id"] == "sources")["metadata"] = {
        "collapsed": True,
        "cellView": "form",
    }
    return doc


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.write_text(json.dumps(build(Path(__file__).resolve().parent), indent=1) + "\n")
