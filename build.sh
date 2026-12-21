#!/usr/bin/env bash
# build.sh — Build and install Cobalt 0.1 (cobalt-server + cobalt agent) from source.
#
# Usage:
#   ./build.sh                 # Build & install both cobalt-server and cobalt (agent)
#   ./build.sh --server        # Build & install cobalt-server only
#   ./build.sh --agent         # Build & install cobalt (agent) only
#   ./build.sh --gui           # Force-enable native desktop GUI on cobalt-server
#   ./build.sh --no-gui        # Build headless cobalt-server (WebApp + TUI + CLI only)
#   ./build.sh --test          # Run unit tests before installing
#   ./build.sh --help          # Show this help message

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="${COBALT_INSTALL_DIR:-$HOME/.local/bin}"

BUILD_SERVER=1
BUILD_AGENT=1
GUI_MODE="auto"
RUN_TESTS=0

log() { printf '\033[1;34m[cobalt-build]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[cobalt-build]\033[0m %s\n' "$*" >&2; }
die() { printf '\033[1;31m[cobalt-build] error:\033[0m %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --server)  BUILD_SERVER=1; BUILD_AGENT=0 ;;
    --agent)   BUILD_SERVER=0; BUILD_AGENT=1 ;;
    --all)     BUILD_SERVER=1; BUILD_AGENT=1 ;;
    --gui)     GUI_MODE="on" ;;
    --no-gui)  GUI_MODE="off" ;;
    --test)    RUN_TESTS=1 ;;
    -h|--help)
      sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *) die "Unknown option: $1 (try --help)" ;;
  esac
  shift
done

# 1. Check prerequisites
if ! command -v cargo >/dev/null 2>&1; then
  die "Rust/Cargo not found. Install Rust first: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh"
fi
if ! command -v cc >/dev/null 2>&1 && ! command -v clang >/dev/null 2>&1 && ! command -v gcc >/dev/null 2>&1; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    die "C compiler not found. Run: xcode-select --install"
  else
    die "C compiler not found. Install build tools (e.g. sudo apt install build-essential pkg-config)."
  fi
fi

# Docker is a required dependency for Cobalt Code Web project containers.
if [[ "${COBALT_SKIP_DOCKER_CHECK:-0}" != "1" ]]; then
  if ! command -v docker >/dev/null 2>&1; then
    die "Docker not found. Cobalt Code Web requires Docker for per-project containers. Install Docker Engine (https://docs.docker.com/engine/install/) or set COBALT_SKIP_DOCKER_CHECK=1 to bypass."
  fi
  if ! docker info >/dev/null 2>&1; then
    die "Docker daemon is not reachable. Start Docker (e.g. sudo systemctl start docker) and ensure your user is in the docker group, or set COBALT_SKIP_DOCKER_CHECK=1 to bypass."
  fi
fi

mkdir -p "$INSTALL_DIR"

cargo_target_dir() {
  local crate_dir="$1"
  local dir=""
  if command -v python3 >/dev/null 2>&1; then
    dir="$(cd "$crate_dir" && cargo metadata --format-version 1 --no-deps 2>/dev/null | python3 -c 'import sys,json; print(json.load(sys.stdin).get("target_directory",""))' 2>/dev/null || true)"
  fi
  if [[ -z "$dir" ]]; then
    dir="$crate_dir/target"
  fi
  printf '%s\n' "$dir"
}

# 2. Build & install cobalt-server
if [[ "$BUILD_SERVER" -eq 1 ]]; then
  SERVER_DIR="$ROOT_DIR/cobalt-server"
  [[ -f "$SERVER_DIR/Cargo.toml" ]] || die "Missing $SERVER_DIR/Cargo.toml"

  CARGO_FEATURES=()
  if [[ "$GUI_MODE" == "on" ]]; then
    CARGO_FEATURES=(--features gui)
  elif [[ "$GUI_MODE" == "auto" ]]; then
    if [[ "$(uname -s)" == "Darwin" ]]; then
      CARGO_FEATURES=(--features gui)
    elif command -v pkg-config >/dev/null 2>&1 && pkg-config --exists webkit2gtk-4.1 gtk+-3.0 2>/dev/null; then
      CARGO_FEATURES=(--features gui)
    fi
  fi

  if [[ "$RUN_TESTS" -eq 1 ]]; then
    log "Running cobalt-server unit tests..."
    (cd "$SERVER_DIR" && cargo test --release)
  fi

  if [[ "${#CARGO_FEATURES[@]}" -gt 0 ]]; then
    log "Building cobalt-server (release + native GUI)..."
    (cd "$SERVER_DIR" && cargo build --release "${CARGO_FEATURES[@]}")
  else
    log "Building cobalt-server (release, headless/WebApp/TUI)..."
    (cd "$SERVER_DIR" && cargo build --release)
  fi

  SERVER_TARGET_DIR="$(cargo_target_dir "$SERVER_DIR")"
  cp "$SERVER_TARGET_DIR/release/cobalt-server" "$INSTALL_DIR/cobalt-server.tmp"
  chmod +x "$INSTALL_DIR/cobalt-server.tmp"
  mv -f "$INSTALL_DIR/cobalt-server.tmp" "$INSTALL_DIR/cobalt-server"
  log "Installed $INSTALL_DIR/cobalt-server"
fi

# 3. Build & install cobalt (agent)
if [[ "$BUILD_AGENT" -eq 1 ]]; then
  AGENT_DIR="$ROOT_DIR/cobalt-agent"
  [[ -f "$AGENT_DIR/Cargo.toml" ]] || die "Missing $AGENT_DIR/Cargo.toml"

  log "Building cobalt-agent (release)..."
  (cd "$AGENT_DIR" && cargo build --release -p opencode-cli)

  AGENT_TARGET_DIR="$(cargo_target_dir "$AGENT_DIR")"
  cp "$AGENT_TARGET_DIR/release/opencode" "$INSTALL_DIR/cobalt-bin.tmp"
  chmod +x "$INSTALL_DIR/cobalt-bin.tmp"
  mv -f "$INSTALL_DIR/cobalt-bin.tmp" "$INSTALL_DIR/cobalt-bin"

  cat > "$INSTALL_DIR/cobalt" <<EOF
#!/usr/bin/env bash
BIN_SRC="$INSTALL_DIR/cobalt-bin"
case "\${1:-}" in
  serve|run|tui|mini|web|acp|session|stats|db|config|auth|agent|debug|mcp|export|import|upgrade|uninstall|github|models|generate|version|attach)
    exec "\$BIN_SRC" "\$@"
    ;;
  -v|--version)
    exec "\$BIN_SRC" version
    ;;
  *)
    exec "\$BIN_SRC" tui "\$@"
    ;;
esac
EOF
  chmod +x "$INSTALL_DIR/cobalt"
  log "Installed $INSTALL_DIR/cobalt (wrapping $INSTALL_DIR/cobalt-bin)"
fi

# 4. PATH check & quick-start hints
case ":$PATH:" in
  *":$INSTALL_DIR:"*) ;;
  *)
    warn "$INSTALL_DIR is not in your PATH. Add this to your shell profile (~/.bashrc or ~/.zshrc):"
    warn "  export PATH=\"$INSTALL_DIR:\$PATH\""
    ;;
esac

log "Build complete! Quick start:"
[[ "$BUILD_SERVER" -eq 1 ]] && log "  cobalt-server --webapp      # HTTPS WebApp on :9090"
[[ "$BUILD_SERVER" -eq 1 ]] && log "  cobalt-server --headless    # Headless API + agent bridge"
[[ "$BUILD_AGENT" -eq 1 ]]  && log "  cobalt                      # Cobalt 0.1 Agent TUI"
