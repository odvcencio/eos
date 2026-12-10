#!/usr/bin/env bash
# Pack the Eos source that cmd/eos-nedo needs into eos-src-nedo.tgz for the
# NeDO Colab notebook (eos_nedo_deformable_colab.ipynb).
#
# The archive holds go.mod, go.sum, LICENSE, and the non-test files of every
# package of this module that `go list -deps ./cmd/eos-nedo` reports for
# linux/amd64 with cgo. That includes the Eos CUDA backend
# (runtime/backends/cuda), which `eos-nedo train --device cuda` trains on. It also holds the PyTorch reference trainer and the parity
# oracle (scripts/colab/train_nedo.py, scripts/colab/nedo_parity_oracle.py),
# which the notebook's optional cross-check cell runs. Its root folder is
# eos/, so `tar -xzf eos-src-nedo.tgz -C /content` gives /content/eos.
# Third-party modules are not vendored: `go build` fetches them from the public
# Go module proxy.
#
# Usage: scripts/colab/pack_nedo_src.sh [out.tgz]   (default: dist/eos-src-nedo.tgz)
# Then upload the archive to MyDrive/eos-foundry/nedo-v2/ on the Drive account
# that the notebook mounts.
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
out="${1:-$repo/dist/eos-src-nedo.tgz}"
case "$out" in /*) ;; *) out="$PWD/$out" ;; esac
cd "$repo"

list="$(mktemp)"
trap 'rm -f "$list"' EXIT

printf '%s\n' go.mod go.sum LICENSE \
  scripts/colab/train_nedo.py scripts/colab/nedo_parity_oracle.py >"$list"
GOOS=linux GOARCH=amd64 CGO_ENABLED=1 go list -deps \
  -f '{{if and .Module (eq .Module.Path "m31labs.dev/eos")}}{{.Dir}}{{end}}' \
  ./cmd/eos-nedo | sed '/^$/d' | while IFS= read -r dir; do
  rel="${dir#"$repo"/}"
  # Files directly in the package folder, for all platforms. Tests stay out:
  # runtime/nedo's tests import the root runtime package, which is not packed.
  find "$rel" -maxdepth 1 -type f ! -name '*_test.go'
  # Embedded files that live below the package folder.
  GOOS=linux GOARCH=amd64 CGO_ENABLED=1 go list -f '{{range .EmbedFiles}}{{$.Dir}}/{{.}}{{"\n"}}{{end}}' "./$rel" |
    sed '/^$/d' | sed "s#^$repo/##"
done >>"$list"

sort -u -o "$list" "$list"
mkdir -p "$(dirname "$out")"
tar -czf "$out" --owner=0 --group=0 --numeric-owner --transform 's#^#eos/#' -T "$list"

files="$(wc -l <"$list" | tr -d ' ')"
bytes="$(wc -c <"$out" | tr -d ' ')"
sha="$(sha256sum "$out" | cut -d' ' -f1)"
echo "packed $files files -> $out ($bytes bytes, sha256=$sha)"
