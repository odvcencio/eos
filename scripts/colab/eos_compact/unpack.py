"""Validate and unpack a model export. Never execute the contents of an archive."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import zipfile


def unique(pairs):
    out = {}
    for name, value in pairs:
        if name in out:
            raise ValueError("duplicate manifest key")
        out[name] = value
    return out


def unpack(source, dest):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(source) as z, tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        entries = z.infolist()
        names = {e.filename for e in entries}
        if (
            len(names) != len(entries)
            or "manifest.json" not in names
            or len(entries) > 4096
            or sum(e.file_size for e in entries) > 4 << 30
            or z.getinfo("manifest.json").file_size > 1 << 20
        ):
            raise ValueError("unexpected member count or size")
        for e in entries:
            p = PurePosixPath(e.filename)
            kind = stat.S_IFMT(e.external_attr >> 16)
            if (
                p.is_absolute()
                or not p.parts
                or p.as_posix() != e.filename
                or ".." in p.parts
                or "\\" in e.filename
                or ":" in e.filename
                or e.file_size > 512 << 20
                or kind not in (0, stat.S_IFREG)
            ):
                raise ValueError(f"unexpected member {e.filename!r}")
        hashes = json.loads(z.read("manifest.json"), object_pairs_hook=unique)
        if not isinstance(hashes, dict) or not hashes or set(hashes) != names - {"manifest.json"}:
            raise ValueError("manifest and archive disagree")
        root = Path(tmp) / "output"
        root.mkdir()
        for name, want in hashes.items():
            if not isinstance(want, str) or not re.fullmatch("[0-9a-f]{64}", want):
                raise ValueError(f"invalid digest for {name}")
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with z.open(name) as f, path.open("xb") as out:
                while chunk := f.read(1 << 20):
                    out.write(chunk)
                    h.update(chunk)
            if h.hexdigest() != want:
                raise ValueError(f"digest mismatch for {name}")
        (root / "manifest.json").write_bytes(z.read("manifest.json"))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        root.rename(dest)
    return len(hashes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print("verified files", unpack(args.archive, args.out))
