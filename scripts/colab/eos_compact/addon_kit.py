"""Build an allowlisted checkpoint archive to train one more needle on Colab."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from export import archive, checked
from run import adapters, causal_model, digest

CORE = ("geography", "elements", "ordering", "calendar")
DOCS = ("news", "review")
BANK = (*CORE, *DOCS, "reader")


def verify_binding(root):
    key = hashlib.sha256()
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        key.update(bytes.fromhex(digest(root / "base" / name)))
    bank = {}
    for name in BANK:
        spec = json.loads((root / "bank" / name / "needle_spec.json").read_bytes())
        if spec["base_model"] != "sha256:" + key.hexdigest() or spec["id"] != name:
            raise ValueError(f"wrong checkpoint for {name}")
        bank[name] = spec
    return bank


def make_kit(source, out, enhanced=False):
    """Copy only frozen safetensors, configuration and tokenizer files."""
    parent = "enhanced" if enhanced else "small_general"
    banks = (
        [("extended_update/adapters", CORE), ("extended_documents", (*DOCS, "reader"))]
        if enhanced
        else [("updated/adapters", CORE), ("document_bank", DOCS), ("records/adapters", ("reader",))]
    )
    required = list(causal_model(parent))
    for folder, names in banks:
        required.extend(adapters(folder, names))
    hashes = json.loads(checked(source, "manifest.json").read_bytes())
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        names = []
        for name in required:
            src = checked(source, name)
            if digest(src) != hashes.get(name):
                raise ValueError(f"changed or unverified input {name}")
            dest = (
                "base/" + src.name
                if src.parent.name == parent
                else "bank/" + src.parent.name + "/" + src.name
            )
            if dest in names:
                raise ValueError(dest)
            (root / dest).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(src, root / dest)
            names.append(dest)
        verify_binding(root)
        archive(root, out, names)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("verified", type=Path, help="directory created by unpack.py")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--enhanced", action="store_true")
    args = ap.parse_args()
    make_kit(args.verified, args.out, args.enhanced)
