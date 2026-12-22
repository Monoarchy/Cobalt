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

# Docker is a required dependency for Cobalt Code Web per-project project containers.
if [ "${COBALT_SKIP_DOCKER_CHECK:-0}" != "1" ]; then
  command -v docker >/dev/null 2>&1 || die "docker not found — install Docker Engine (required by Cobalt Code Web project containers), or set COBALT_SKIP_DOCKER_CHECK=1"
  docker info >/dev/null 2>&1 || die "docker daemon not reachable — start Docker and add your user to the docker group, or set COBALT_SKIP_DOCKER_CHECK=1"
fi

TARGET_DIR="${CARGO_TARGET_DIR:-}"
if [ -z "$TARGET_DIR" ]; then
  TARGET_DIR="$(cd "$ROOT" && cargo metadata --format-version 1 --no-deps 2>/dev/null | sed -n 's/.*"target_directory":"\([^"]*\)".*/\1/p' | head -n 1 || true)"
fi
TARGET_DIR="${TARGET_DIR:-$ROOT/target}"
STAMP="$TARGET_DIR/.cobalt-server-build-stamp"
BIN_SRC="$TARGET_DIR/release/cobalt-server"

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
  mkdir -p "$TARGET_DIR"
  printf '%s' "$WANT" > "$STAMP"
  log "build ok"
else
  log "code unchanged — reusing existing build (pass --force to rebuild)"
fi

mkdir -p "$HOME/.local/bin"
install -m 755 "$BIN_SRC" "$BIN_DST"
log "installed $BIN_DST"

# Allow Cobalt Server + addon TCP ports over LAN only (private /24 subnet) if UFW is installed
if command -v ufw >/dev/null 2>&1 && command -v ip >/dev/null 2>&1; then
  LAN_IF="$(ip -4 route show default 2>/dev/null | awk '{print $5; exit}' || true)"
  LAN_CIDR="$(ip -4 -o addr show dev "${LAN_IF}" scope global 2>/dev/null | awk '{print $4; exit}' || true)"
  LAN_IP="${LAN_CIDR%%/*}"
  if [[ "${LAN_IP}" =~ ^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[0-1])\.) ]]; then
    LAN_SUBNET="$(echo "${LAN_IP}" | awk -F. '{printf "%s.%s.%s.0/24", $1, $2, $3}')"
    UFW_PORTS=(8080 8081 8082 8083 8084 8086 9000 9090)
    if [[ "${EUID}" -eq 0 ]]; then
      for p in "${UFW_PORTS[@]}"; do
        ufw allow from "${LAN_SUBNET}" to any port "$p" proto tcp comment "Cobalt LAN" >/dev/null 2>&1 || true
      done
      log "configured UFW LAN-only rules (${LAN_SUBNET}) for ports: ${UFW_PORTS[*]}"
    elif sudo -n true 2>/dev/null || [ -t 0 ]; then
      log "configuring UFW LAN-only rules (${LAN_SUBNET}) for Cobalt ports (${UFW_PORTS[*]})..."
      for p in "${UFW_PORTS[@]}"; do
        sudo ufw allow from "${LAN_SUBNET}" to any port "$p" proto tcp comment "Cobalt LAN" >/dev/null 2>&1 || true
      done
    else
      log "note: UFW detected; allow Cobalt over LAN with: sudo ufw allow from ${LAN_SUBNET} to any port 8080:9090 proto tcp"
    fi
  fi
fi

case ":$PATH:" in
  *":$HOME/.local/bin:"*) ;;
  *) log "note: $HOME/.local/bin is not in your PATH — add it to run cobalt-server from anywhere" ;;
esac

log "done. Try: cobalt-server"
