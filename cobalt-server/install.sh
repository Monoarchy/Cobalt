#!/usr/bin/env bash
# install.sh — build cobalt-server (release) and install it to ~/.local/bin/cobalt-server.
#
# Usage:
#   ./install.sh
#   ./install.sh --force    # rebuild even when nothing changed
#   ./install.sh --gui      # force-enable native GUI support (requires WebKit2GTK on Linux)
#   ./install.sh --no-gui   # force-disable native GUI support
set -euo pipefail
IFS=$'\n\t'

ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN_DST="$HOME/.local/bin/cobalt-server"
STAMP="$ROOT/target/.cobalt-server-build-stamp"

FORCE=0
GUI_MODE="auto"
for arg in "$@"; do
  case "$arg" in
    -h|--help)
      sed -n '1,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --force) FORCE=1 ;;
    --gui) GUI_MODE="on" ;;
    --no-gui) GUI_MODE="off" ;;
    *) printf '[install] ERROR: unknown flag: %s (see --help)\n' "$arg" >&2; exit 1 ;;
  esac
done

log() { printf '[install] %s\n' "$*"; }
die() { printf '[install] ERROR: %s\n' "$*" >&2; exit 1; }

# Include standard cargo location if not already in PATH
if ! command -v cargo >/dev/null 2>&1 && [ -x "$HOME/.cargo/bin/cargo" ]; then
  export PATH="$HOME/.cargo/bin:$PATH"
fi

command -v cargo >/dev/null 2>&1 || die "cargo not found — install Rust: https://rustup.rs"

BIN_SRC="$ROOT/target/release/cobalt-server"

hash_cmd() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum | cut -d' ' -f1
  elif command -v shasum >/dev/null 2>&1; then
    shasum -a 256 | cut -d' ' -f1
  else
    cksum | cut -d' ' -f1
  fi
}

fingerprint() {
  find "$ROOT/src" \( -name '*.rs' -o -name '*.html' \) -type f | sort | xargs cat 2>/dev/null
  cat "$ROOT/Cargo.toml" "$ROOT/Cargo.lock" 2>/dev/null
}

USE_GUI=0
if [ "$GUI_MODE" = "on" ]; then
  USE_GUI=1
elif [ "$GUI_MODE" = "auto" ]; then
  if [ "$(uname -s)" = "Darwin" ]; then
    USE_GUI=1
  elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists webkit2gtk-4.1 gtk+-3.0 2>/dev/null; then
    USE_GUI=1
  fi
fi

WANT="$({ printf 'gui=%s\n' "$USE_GUI"; fingerprint; } | hash_cmd)"
HAVE=""
[ -f "$STAMP" ] && HAVE="$(cat "$STAMP" 2>/dev/null || true)"

if [ "$FORCE" -eq 1 ] || [ "$WANT" != "$HAVE" ] || [ ! -x "$BIN_SRC" ]; then
  if [ "$USE_GUI" -eq 1 ]; then
    log "building cobalt-server (release, with native GUI)..."
    (cd "$ROOT" && cargo build --release --features gui)
  else
    log "building cobalt-server (release, headless CLI/TUI/WebApp)..."
    (cd "$ROOT" && cargo build --release)
  fi
  [ -x "$BIN_SRC" ] || die "build finished but $BIN_SRC is missing"
  printf '%s' "$WANT" > "$STAMP"
  log "build ok"
else
  log "code unchanged — reusing existing build (pass --force to rebuild)"
fi

mkdir -p "$HOME/.local/bin"
cp "$BIN_SRC" "$BIN_DST"
chmod +x "$BIN_DST"
log "installed $BIN_DST"

case ":$PATH:" in
  *":$HOME/.local/bin:"*) ;;
  *) log "note: $HOME/.local/bin is not in your PATH — add it to run cobalt-server from anywhere" ;;
esac

log "done. Try: cobalt-server"
