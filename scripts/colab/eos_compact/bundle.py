"""Create a reproducible CPU-only release zip from an existing local CLI and sealed models."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import os
import tempfile
import zipfile

EXEC = "eos-needle-lm"
NEEDLE = re.compile(r"[a-z][a-z0-9_-]{0,62}\.needle")


def file_content(path):
    if path.is_symlink() or not path.is_file() or not path.stat().st_size:
        raise ValueError(f"expected regular nonempty file {path}")
    return path.read_bytes()


def build(cli, bundle, readme, out, notes=None, extras=()):
    if bundle.is_symlink() or not bundle.is_dir():
        raise ValueError("expected model directory")
    entries = {
        EXEC: file_content(cli),
        "README.md": file_content(readme),
        "bundle/base.mll": file_content(bundle / "base.mll"),
    }
    for child in sorted(bundle.glob("*.needle")):
        if not NEEDLE.fullmatch(child.name):
            raise ValueError("invalid needle filename")
        entries["bundle/" + child.name] = file_content(child)
    for extra in sorted(extras):
        arc = f"extras/{extra.name}"
        if not NEEDLE.fullmatch(extra.name) or arc in entries or f"bundle/{extra.name}" in entries:
            raise ValueError(f"duplicate or invalid extra needle {extra.name}")
        entries[arc] = file_content(extra)
    if notes is not None:
        if notes.is_symlink() or not notes.is_dir():
            raise ValueError("expected notes directory")
        for name in ("facts.needle", "choose.needle", "notes.jsonl.gz"):
            entries["notes/" + name] = file_content(notes / name)
        selective = notes / "verify.needle"
        if selective.exists() or selective.is_symlink():
            entries["notes/verify.needle"] = file_content(selective)
    return write_archive(entries, EXEC, out)


def embedder(cli, packs, readme, out):
    if not packs:
        raise ValueError("missing .pyz model")
    entries = {"eos-omni": file_content(cli), "README.md": file_content(readme)}
    for pack in sorted(packs):
        name = pack.name
        if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*\.pyz", name) or name in entries:
            raise ValueError("duplicate or invalid .pyz name")
        entries[name] = file_content(pack)
    return write_archive(entries, "eos-omni", out)


def write_archive(entries, executable, out):
    checks = {name: hashlib.sha256(data).hexdigest() for name, data in sorted(entries.items())}
    entries["SHA256SUMS"] = "".join(f"{digest}  {name}\n" for name, digest in checks.items()).encode()
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        target = Path(tmp) / out.name
        size, digest = save(entries, executable, target)
        # Publish without overwriting an existing package.
        os.link(target, out)
    return {"bytes": size, "sha256": digest, "files": checks}


def save(entries, executable, out):
    with zipfile.ZipFile(out, "x") as archive:
        for name, data in entries.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = (0o100755 if name == executable else 0o100644) << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=3)
    with zipfile.ZipFile(out) as archive:
        if (
            archive.namelist() != list(entries)
            or archive.getinfo(executable).external_attr >> 16 != 0o100755
        ):
            raise ValueError("invalid archive metadata")
        for name, expected in entries.items():
            if archive.read(name) != expected:
                raise ValueError(f"zip verification failed for {name}")
    return out.stat().st_size, hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle", type=Path)
    source.add_argument("--packs", type=Path, nargs="+")
    ap.add_argument("--notes", type=Path, help="include the optional open-book readers with --bundle")
    ap.add_argument("--extra", type=Path, action="append", default=[], help="include a disabled needle")
    for key in ("cli", "readme", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    if args.bundle:
        result = build(args.cli, args.bundle, args.readme, args.out, args.notes, args.extra)
    else:
        if args.notes or args.extra:
            ap.error("--notes and --extra require --bundle")
        result = embedder(args.cli, args.packs, args.readme, args.out)
    print(json.dumps(result, indent=2))
