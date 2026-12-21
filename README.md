<p align="center">
  <img src="cobalt-server/assets/cobalt-logo.svg" alt="Cobalt 0.1" width="88" />
</p>

<h1 align="center">COBALT 0.1</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3B82F6?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Built%20with-Rust-2563EB?style=for-the-badge&logo=rust&logoColor=white" alt="Rust" />
</p>

<p align="center">
  <strong>Cobalt 0.1</strong> is a local-first AI inference server, coding agent, and optional addon suite — all in one repository.
</p>

## Repository Layout

| Path | Description |
|---|---|
| [`cobalt-server/`](cobalt-server) | Local AI inference orchestrator, OpenAI proxy, HTTPS WebApp, TUI, native GUI, and headless `ctl` agent bridge (LLM, STT, TTS). |
| [`cobalt-agent/`](cobalt-agent) | Fast, Rust-based local-first coding agent TUI wired directly into Cobalt Server. |
| [`cobalt-addons/`](cobalt-addons) | Optional addons downloaded directly from this repo (e.g. `whisper/` always-on `:8081` STT service via `cobalt-server -a whisper -start`). |

## Dependencies

- **Rust / Cargo** and a C compiler (`cc`/`clang`/`gcc`).
- **Docker Engine** (required) — Cobalt Code Web runs every project inside its own per-project Docker container bind-mounted to `~/cobalt-server/Projects/<project>`. The project runtime image (`cobalt-codeweb-runtime:latest`) is prepared automatically from [`docker/Dockerfile.codeweb-project`](docker/Dockerfile.codeweb-project). Set `COBALT_SKIP_DOCKER_CHECK=1` only if you intentionally want to bypass the build-time Docker check.

## Build From Source

```bash
git clone https://github.com/Monoarchy/Cobalt.git
cd Cobalt
./build.sh                 # builds & installs cobalt-server + cobalt into ~/.local/bin
```

Options: `./build.sh --server`, `./build.sh --agent`, `./build.sh --gui`, `./build.sh --no-gui`, `./build.sh --test`.

- **Server:** `cobalt-server --webapp` (HTTPS WebApp on `:9090`) or `cobalt-server --headless`
- **Agent:** `cobalt`
- **Addons:** `cobalt-server -a whisper -install && cobalt-server -a whisper -start`

## Contributing Hardware Tuning

Have an AI agent tune `cobalt-server` for your GPU/CPU? Follow [`cobalt-server/CONTRIBUTE.md`](cobalt-server/CONTRIBUTE.md) to share your tuning profile and flags.

---

<p align="center">
  <sub>Licensed under the <a href="LICENSE">MIT License</a>.</sub>
</p>
