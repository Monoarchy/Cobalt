# AGENTS.md — Cobalt 0.1 AI Agent Guide

## Building Cobalt From Source (MANDATORY)

**If the user is requesting to build Cobalt themselves on their own computer, use the build script (`./build.sh`) at the repository root:**

```bash
./build.sh              # Build & install both cobalt-server and cobalt (agent) into ~/.local/bin
./build.sh --server     # Build & install cobalt-server only
./build.sh --agent      # Build & install cobalt (agent) only
./build.sh --no-gui     # Headless server build (no GTK/WebKit2GTK required on Linux)
./build.sh --gui        # Force-enable native desktop GUI
./build.sh --test       # Run unit tests before installing
```

Do not hand-assemble manual `cargo build` + copy/wrapper commands when building for a user — `./build.sh` checks prerequisites (`cargo`, C compiler), auto-detects GUI support on Linux/macOS, installs `cobalt-server`, `cobalt-bin`, and the `cobalt` wrapper into `~/.local/bin`, and warns if `~/.local/bin` is missing from `PATH`.

---

## Repository Layout

- `cobalt-server/` — Local AI inference server, OpenAI proxy, HTTPS WebApp, TUI, GUI, and headless `ctl` agent bridge. See [`cobalt-server/AGENTS.md`](cobalt-server/AGENTS.md) for engine/model/memory architecture details.
- `cobalt-agent/` — Rust-based local-first coding agent TUI wired into Cobalt Server.
- `cobalt-addons/` — Optional addons downloaded from GitHub (e.g. `whisper/` always-on `:8081` STT service via `cobalt-server -a whisper -start` / `-stop`).

## Tuning Hardware & Submitting Pull Requests

If the user asks you to tune inference flags for their GPU/CPU and contribute the results back to `Monoarchy/Cobalt`, follow [`CONTRIBUTE.md`](CONTRIBUTE.md) using `cobalt-server --headless` and `cobalt-server ctl <hw|sweep|bench|watch|profile|apply-profile>`.
