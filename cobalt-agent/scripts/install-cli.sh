#!/usr/bin/env sh
# install-cli.sh — install the Cobalt Agent CLI (`cobalt`) from GitHub Releases.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/Monoarchy/cobalt-agent/main/scripts/install-cli.sh | sh
#   curl -fsSL https://raw.githubusercontent.com/Monoarchy/cobalt-agent/main/scripts/install-cli.sh | sh -s -- --version v0.1.1
#
# Environment overrides:
#   COBALT_VERSION      Release tag to install (default: latest)
#   COBALT_INSTALL_DIR  Destination directory (default: $HOME/.local/bin)
set -eu

REPO="Monoarchy/cobalt-agent"
VERSION="${COBALT_VERSION:-}"
INSTALL_DIR="${COBALT_INSTALL_DIR:-$HOME/.local/bin}"

log() { printf '[cobalt] %s\n' "$*"; }
die() { printf '[cobalt] ERROR: %s\n' "$*" >&2; exit 1; }

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || die "--version requires an argument"
      VERSION="$2"
      shift 2
      ;;
    --dir)
      [ "$#" -ge 2 ] || die "--dir requires an argument"
      INSTALL_DIR="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '1,/^set -eu/p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      die "unknown option: $1"
      ;;
  esac
done

command -v curl >/dev/null 2>&1 || die "curl is required"
command -v tar >/dev/null 2>&1 || die "tar is required"

OS_RAW="$(uname -s)"
ARCH_RAW="$(uname -m)"

case "$OS_RAW" in
  Darwin) OS="macos" ;;
  Linux)  OS="linux" ;;
  *)      die "unsupported OS: $OS_RAW (supported: macOS, Linux)" ;;
esac

case "$ARCH_RAW" in
  arm64|aarch64) ARCH="arm64" ;;
  x86_64|amd64)  ARCH="x86_64" ;;
  *)             die "unsupported architecture: $ARCH_RAW" ;;
esac

if [ "$OS" = "linux" ] && [ "$ARCH" != "x86_64" ]; then
  die "prebuilt Linux binaries are currently only published for x86_64 (detected: $ARCH_RAW)"
fi

if [ -z "$VERSION" ]; then
  log "fetching latest release version..."
  VERSION="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
    | sed -n 's/.*"tag_name":[[:space:]]*"\([^"]*\)".*/\1/p' | head -n 1)"
  [ -n "$VERSION" ] || die "could not determine latest release tag"
fi

PKG="cobalt-agent-${VERSION}-${OS}-${ARCH}"
TARBALL="${PKG}.tar.gz"
URL="https://github.com/${REPO}/releases/download/${VERSION}/${TARBALL}"
SHA_URL="${URL}.sha256"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT INT TERM

log "downloading ${TARBALL} (${VERSION})..."
curl -fL --progress-bar "$URL" -o "${TMP_DIR}/${TARBALL}" \
  || die "failed to download ${URL}"

if curl -fsSL "$SHA_URL" -o "${TMP_DIR}/${TARBALL}.sha256" 2>/dev/null; then
  WANT_SHA="$(awk '{print $1}' "${TMP_DIR}/${TARBALL}.sha256")"
  if command -v shasum >/dev/null 2>&1; then
    HAVE_SHA="$(shasum -a 256 "${TMP_DIR}/${TARBALL}" | awk '{print $1}')"
  elif command -v sha256sum >/dev/null 2>&1; then
    HAVE_SHA="$(sha256sum "${TMP_DIR}/${TARBALL}" | awk '{print $1}')"
  else
    HAVE_SHA=""
  fi
  if [ -n "$HAVE_SHA" ] && [ -n "$WANT_SHA" ] && [ "$HAVE_SHA" != "$WANT_SHA" ]; then
    die "checksum mismatch for ${TARBALL} (expected ${WANT_SHA}, got ${HAVE_SHA})"
  fi
  [ -n "$HAVE_SHA" ] && log "checksum verified"
fi

tar -xzf "${TMP_DIR}/${TARBALL}" -C "$TMP_DIR"

SRC_DIR="${TMP_DIR}/${PKG}"
[ -d "$SRC_DIR" ] || SRC_DIR="$TMP_DIR"
[ -f "${SRC_DIR}/cobalt" ] || die "archive did not contain expected 'cobalt' executable"

mkdir -p "$INSTALL_DIR"
if [ -f "${SRC_DIR}/cobalt-bin" ]; then
  install -m 755 "${SRC_DIR}/cobalt-bin" "${INSTALL_DIR}/cobalt-bin"
fi
install -m 755 "${SRC_DIR}/cobalt" "${INSTALL_DIR}/cobalt"

if [ "$OS" = "macos" ] && command -v xattr >/dev/null 2>&1; then
  xattr -d com.apple.quarantine "${INSTALL_DIR}/cobalt" 2>/dev/null || true
  [ -f "${INSTALL_DIR}/cobalt-bin" ] && xattr -d com.apple.quarantine "${INSTALL_DIR}/cobalt-bin" 2>/dev/null || true
fi

log "installed cobalt (${VERSION}) to ${INSTALL_DIR}/cobalt"

case ":${PATH}:" in
  *":${INSTALL_DIR}:"*)
    ;;
  *)
    if [ "$OS" = "macos" ]; then
      RC_FILE="$HOME/.zshrc"
    else
      RC_FILE="$HOME/.bashrc"
    fi
    log "note: ${INSTALL_DIR} is not in your PATH. Add it with:"
    printf '  echo '\''export PATH="%s:$PATH"'\'' >> %s && source %s\n' "$INSTALL_DIR" "$RC_FILE" "$RC_FILE"
    ;;
esac

log "done. Run: cobalt"
