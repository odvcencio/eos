#!/usr/bin/env bash
set -euo pipefail

EOS_REPO="${EOS_REPO:-odvcencio/eos}"
EOS_VERSION="${EOS_VERSION:-latest}"
EOS_INSTALL_DIR="${EOS_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
ARCH="$(uname -m)"

case "$OS" in
  darwin|linux) ;;
  *)
    echo "error: unsupported OS '$OS' (expected darwin or linux)" >&2
    exit 1
    ;;
esac

case "$ARCH" in
  x86_64|amd64) ARCH="amd64" ;;
  arm64|aarch64) ARCH="arm64" ;;
  *)
    echo "error: unsupported architecture '$ARCH' (expected amd64 or arm64)" >&2
    exit 1
    ;;
esac

ASSET="eos-${OS}-${ARCH}.tar.gz"
if [ "$EOS_VERSION" = "latest" ]; then
  BASE_URL="https://github.com/${EOS_REPO}/releases/latest/download"
else
  BASE_URL="https://github.com/${EOS_REPO}/releases/download/${EOS_VERSION}"
fi

TMPDIR="$(mktemp -d)"
cleanup() { rm -rf "$TMPDIR"; }
trap cleanup EXIT

echo "Downloading ${BASE_URL}/${ASSET} ..."
if ! curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMPDIR}/${ASSET}"; then
  cat >&2 <<EOF
error: prebuilt release asset not found at ${BASE_URL}/${ASSET}

Install from source instead:
  Pure Go:    go install m31labs.dev/eos/cmd/eos@latest
  Native GPU: git clone https://github.com/${EOS_REPO}.git && cd eos && make build
EOF
  exit 1
fi

if curl -fsSL "${BASE_URL}/checksums.txt" -o "${TMPDIR}/checksums.txt"; then
  EXPECTED="$(awk -v f="$ASSET" '$2 == f || $2 == "*"f {print $1; exit}' "${TMPDIR}/checksums.txt")"
  if [ -n "$EXPECTED" ]; then
    if command -v sha256sum >/dev/null 2>&1; then
      ACTUAL="$(sha256sum "${TMPDIR}/${ASSET}" | awk '{print $1}')"
    elif command -v shasum >/dev/null 2>&1; then
      ACTUAL="$(shasum -a 256 "${TMPDIR}/${ASSET}" | awk '{print $1}')"
    else
      ACTUAL=""
    fi
    if [ -n "$ACTUAL" ] && [ "$ACTUAL" != "$EXPECTED" ]; then
      echo "error: SHA256 mismatch for ${ASSET} (expected ${EXPECTED}, got ${ACTUAL})" >&2
      exit 1
    fi
    echo "Verified SHA256 checksum."
  fi
fi

mkdir -p "$EOS_INSTALL_DIR"
tar -xzf "${TMPDIR}/${ASSET}" -C "$TMPDIR"

for bin in eos eos-glimmer; do
  if [ -f "${TMPDIR}/${bin}" ]; then
    chmod +x "${TMPDIR}/${bin}"
    mv "${TMPDIR}/${bin}" "${EOS_INSTALL_DIR}/${bin}"
    echo "Installed ${EOS_INSTALL_DIR}/${bin}"
  fi
done

case ":${PATH}:" in
  *":${EOS_INSTALL_DIR}:"*) ;;
  *)
    echo ""
    echo "Add ${EOS_INSTALL_DIR} to your PATH:"
    echo "  export PATH=\"${EOS_INSTALL_DIR}:\$PATH\""
    ;;
esac

echo ""
echo "Next steps:"
echo "  eos doctor"
echo "  eos pull hf://M31-Labs/Qwen4-35B-A3B-Eos-TQ3"
echo "  eos serve <model-dir | hf://owner/repo[@rev] | model.mll>"
