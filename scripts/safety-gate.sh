#!/usr/bin/env bash
# Full Linux Docker Safety Gate for Cobalt (cobalt-server + cobalt-agent).
# Runs all verification stages inside the offline, read-only-source `gate` container
# and writes target/safety-gate.stamp on a complete pass.
#
# Usage:
#   scripts/safety-gate.sh [--only-stages=stage1,stage2,...] [--project=all|server|agent]
#
# Stages:
#   policy | static | tests | sanitizer | release-build | soak | perf

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# --- Project customization (leave empty if unused) --------------------------------
ALLOW_UNSAFE_CRATE=""
SOAK_BIN=""
SOAK_SHORT_ARGS="--headless --iterations 2000"
SOAK_LONG_ARGS="--headless --iterations 20000"
PERF_BIN=""
PERF_WARM_ARGS="--headless --iterations 10"
PERF_FULL_ARGS="--headless --iterations 50"
# ----------------------------------------------------------------------------------

ONLY_STAGES=""
PROJECT="all"
for arg in "$@"; do
  case "$arg" in
    --only-stages=*) ONLY_STAGES="${arg#*=}" ;;
    --project=*)     PROJECT="${arg#*=}" ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

case "$PROJECT" in
  all)    PROJECTS=("cobalt-server" "cobalt-agent") ;;
  server) PROJECTS=("cobalt-server") ;;
  agent)  PROJECTS=("cobalt-agent") ;;
  *) echo "Unknown project: $PROJECT (expected all|server|agent)" >&2; exit 2 ;;
esac

if [[ -n "$ONLY_STAGES" ]]; then
  IFS=, read -ra selected <<< "$ONLY_STAGES"
  for s in "${selected[@]}"; do
    case "$s" in
      policy|static|tests|sanitizer|release-build|soak|perf) ;;
      *) echo "Unknown stage: $s" >&2; exit 2 ;;
    esac
  done
fi

mkdir -p "$ROOT/target" "$ROOT/cobalt-server/target" "$ROOT/cobalt-agent/target"
LOG="$ROOT/target/safety-gate.log"
: > "$LOG"
failed=()

in_gate() {
  docker compose -f "$ROOT/compose.rust-gate.yaml" run --rm --no-deps gate "$@"
}

stage() {
  local name="$1"; shift
  if [[ -n "$ONLY_STAGES" && ",$ONLY_STAGES," != *",$name,"* ]]; then
    return 0
  fi
  echo "== [$name]"
  echo "== [$name] $*" >> "$LOG"
  if "$@" >> "$LOG" 2>&1; then
    echo "   PASS"
  else
    echo "   FAIL (see $LOG)"
    failed+=("$name")
  fi
}

# ---- 1. policy -------------------------------------------------------------------
policy() {
  local bad=0

  for proj in "${PROJECTS[@]}"; do
    # Block unapproved C/C++/assembly/build scripts
    local foreign
    foreign="$(find "./$proj" \( -path "./$proj/target" -o -path "./$proj/vendor" \) -prune -o \
      -type f \( -name '*.c' -o -name '*.cc' -o -name '*.cpp' -o -name '*.cxx' \
      -o -name '*.h' -o -name '*.hpp' -o -name '*.s' -o -name '*.S' \
      -o -name '*.asm' -o -name 'build.rs' \) -print)"
    if [[ -n "$foreign" ]]; then
      echo "Unapproved native/build.rs files found in $proj:"
      echo "$foreign"
      bad=1
    fi

    # Block inline assembly
    if grep -rn 'global_asm!\|asm!(' --include='*.rs' "./$proj" --exclude-dir=target --exclude-dir=vendor; then
      echo "Inline assembly found in $proj"
      bad=1
    fi

    # Verify `unsafe` is confined (or completely absent)
    local unsafe_hits
    unsafe_hits="$(grep -rnE '\bunsafe\b' --include='*.rs' "./$proj" --exclude-dir=target --exclude-dir=vendor \
      | grep -vE '^\./[^:]+:[0-9]+:\s*(//|\*)' \
      | grep -vE 'forbid\(unsafe_code\)|unsafe_code|`unsafe`' || true)"
    if [[ -n "$ALLOW_UNSAFE_CRATE" ]]; then
      unsafe_hits="$(printf '%s\n' "$unsafe_hits" | grep -v "^\./${ALLOW_UNSAFE_CRATE}" || true)"
    fi
    if [[ -n "$unsafe_hits" ]]; then
      echo "Disallowed unsafe found in $proj:"
      echo "$unsafe_hits"
      bad=1
    fi

    # Ensure Cargo.toml forbids unsafe_code
    grep -q 'unsafe_code = "forbid"' "./$proj/Cargo.toml" || {
      echo "$proj/Cargo.toml missing unsafe_code = \"forbid\""
      bad=1
    }

    # Ensure workspace member crates inherit workspace lints
    if [[ -d "./$proj/crates" ]]; then
      for member in "./$proj"/crates/*/Cargo.toml; do
        if ! grep -q 'workspace = true' "$member"; then
          echo "$member missing [lints] workspace = true"
          bad=1
        fi
      done
    fi
  done

  return "$bad"
}
stage policy policy

# ---- 2. static -------------------------------------------------------------------
static_checks() {
  for proj in "${PROJECTS[@]}"; do
    echo "--- static: $proj ---"
    in_gate bash -c "
      set -euo pipefail
      cd /workspace/$proj
      cargo fmt --all --check
      cargo deny --offline check bans licenses sources
      cargo clippy --locked --offline --workspace --all-targets -- -D warnings
    "
  done
}
stage static static_checks

# ---- 3. tests --------------------------------------------------------------------
run_tests() {
  for proj in "${PROJECTS[@]}"; do
    echo "--- tests: $proj ---"
    in_gate bash -c "
      set -euo pipefail
      cd /workspace/$proj
      cargo nextest run --locked --offline --workspace --all-targets --no-tests=pass
      if find . -path ./target -prune -o -path ./vendor -prune -o -path '*/src/lib.rs' -print -quit | grep -q .; then
        cargo test --locked --offline --workspace --doc
      else
        echo 'no library targets in $proj; skipping doc tests'
      fi
    "
  done
}
stage tests run_tests

# ---- 4. sanitizer (AddressSanitizer + LeakSanitizer on nightly) ------------------
run_sanitizer() {
  for proj in "${PROJECTS[@]}"; do
    echo "--- sanitizer: $proj ---"
    in_gate bash -c "
      set -euo pipefail
      cd /workspace/$proj
      export CARGO_TARGET_DIR=/workspace/target/asan/$proj
      export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS='-Zsanitizer=address -Cdebuginfo=1 -Cforce-frame-pointers=yes'
      export ASAN_OPTIONS='detect_leaks=1:abort_on_error=0:strict_string_checks=1:detect_stack_use_after_return=1:check_initialization_order=1'
      mkdir -p /workspace/target/asan/$proj
      touch /workspace/target/asan/lsan.supp
      export LSAN_OPTIONS='suppressions=/workspace/target/asan/lsan.supp:print_suppressions=0'
      cargo +nightly nextest run --locked --offline --target x86_64-unknown-linux-gnu --workspace --no-fail-fast --no-tests=pass
    "
  done
}
stage sanitizer run_sanitizer

# ---- 5. release-build ------------------------------------------------------------
release_build() {
  for proj in "${PROJECTS[@]}"; do
    echo "--- release-build: $proj ---"
    in_gate bash -c "
      set -euo pipefail
      cd /workspace/$proj
      cargo build --release --locked --offline --workspace --all-targets
    "
  done
}
stage release-build release_build

# ---- 6. soak (memory-flatness & error-free long run) -----------------------------
run_soak() {
  if [[ -z "$SOAK_BIN" ]]; then
    echo "SOAK_BIN not set; skipping soak run (set SOAK_BIN in scripts/safety-gate.sh to enable)"
    return 0
  fi
  in_gate bash -c "
    set -euo pipefail
    rss() { /usr/bin/time -f '%M' \"\$@\" 2>&1 >/dev/null | tail -1; }
    a=\$(rss $SOAK_BIN $SOAK_SHORT_ARGS)
    b=\$(rss $SOAK_BIN $SOAK_LONG_ARGS)
    echo \"soak maxRSS: short=\${a} kB, long=\${b} kB\"
    [ \"\$b\" -le \$(( a + a / 20 + 2048 )) ] || { echo 'FAIL: memory grew across soak run'; exit 1; }
  "
}
stage soak run_soak

# ---- 7. perf (Valgrind Callgrind steady-state instruction delta) -----------------
run_perf() {
  if [[ -z "$PERF_BIN" ]]; then
    echo "PERF_BIN not set; skipping Callgrind perf check (set PERF_BIN in scripts/safety-gate.sh to enable)"
    return 0
  fi
  in_gate bash -c "
    set -euo pipefail
    cg_ir() {
      local out=/tmp/cg.out
      valgrind --tool=callgrind --callgrind-out-file=\"\$out\" \"\$@\" >/dev/null 2>&1
      grep '^summary:' \"\$out\" | awk '{print \$2}'
    }
    ir_warm=\$(cg_ir $PERF_BIN $PERF_WARM_ARGS)
    ir_full=\$(cg_ir $PERF_BIN $PERF_FULL_ARGS)
    delta=\$(( ir_full - ir_warm ))
    bin_bytes=\$(stat -c '%s' $PERF_BIN)
    echo \"perf: warm=\${ir_warm} ir, full=\${ir_full} ir, steady-delta=\${delta} ir, binary=\${bin_bytes} bytes\"
  "
}
stage perf run_perf

# ---- verdict & stamp -------------------------------------------------------------
echo
STAMP="$ROOT/target/safety-gate.stamp"
if (( ${#failed[@]} )); then
  rm -f "$STAMP"
  echo "SAFETY GATE: FAILED — ${failed[*]}"
  echo "Details: $LOG"
  exit 1
fi

if [[ -n "$ONLY_STAGES" || "$PROJECT" != "all" ]]; then
  echo "SAFETY GATE: selected run passed (project=$PROJECT, stages=${ONLY_STAGES:-all}); no stamp written."
  exit 0
fi

source_hash="$(find . \( -path ./target -o -path ./cobalt-server/target -o -path ./cobalt-agent/target \
  -o -path ./.git -o -path ./vendor -o -path ./cobalt-server/vendor -o -path ./cobalt-agent/vendor \) -prune -o \
  -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | awk '{print $1}')"

printf 'commit=%s\nsources=%s\ndate=%s\n' \
  "$(git rev-parse --short HEAD 2>/dev/null || echo 'no-git')" \
  "$source_hash" \
  "$(date -u +%FT%TZ)" > "$STAMP"

echo "SAFETY GATE: PASSED. Stamp written to $STAMP"
