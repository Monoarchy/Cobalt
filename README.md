<p align="center">
  <img src="assets/cobalt-banner.jpg" alt="Cobalt 0.1 — Local-First AI Inference & Coding Suite" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Monoarchy/Cobalt/releases/latest"><img src="https://img.shields.io/badge/Release-v0.1-60A5FA?style=for-the-badge&logo=github&logoColor=white" alt="Release v0.1" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2563EB?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Built%20with-Rust-1D4ED8?style=for-the-badge&logo=rust&logoColor=white" alt="Built with Rust" />
</p>

<p align="center">
  <a href="https://monoarchy.com"><img src="https://img.shields.io/badge/Created%20by-Monoarchy-3B82F6?style=for-the-badge" alt="Created by Monoarchy" height="44" /></a>
</p>

<p align="center">
  <strong>Auto-configuring local AI inference server, Rust coding agent, and optional addon suite — all in one repository.</strong><br/>
  Zero flag fighting. Detects your hardware, picks the fastest engine, and pairs your coding agent in one command.
</p>

---

## Highlights

- **Category-First Home:** Manage **LLMs** (`:8080`), **Speech-to-Text** (`:8081`), **Text-to-Speech** (`:8082`), **ComfyUI / Image Generation** (`:8083`), and **WebChat** from one place.
- **Model-First Engine Selection:** Pick a model first and Cobalt recommends the best engine automatically (**PXA** / **Scream-P100** on Pascal/CUDA, **MLX** on Apple Silicon, **ik_llama.cpp** on Intel Macs, **llama.cpp** across CPU/GPU).
- **VRAM & RAM Aware:** Automatic hardware detection, GPU/CPU compute toggles, and explicit VRAM/RAM allocation sliders so you keep GPU memory free for LLMs.
- **Fast Rust Coding Agent:** Built-in `cobalt` TUI harness wired directly into Cobalt Server with live tool streaming, rolling thinking output, and `/connect <IP>` remote pairing.
- **Headless Control Bridge:** Full JSON CLI (`cobalt-server --headless` + `cobalt-server ctl`) for automated benchmarking, flag sweeps, and AI-agent tuning.
- **Optional Addons:** Install on demand from `cobalt-addons/` — including `whisper` (always-on STT), `webchat`, `codeweb` (Docker-isolated coding environment), `chim`, and `pems` (Pinecone Embodied Mind bridge).

---

## Screenshots

### Cobalt Server — Category-First WebApp
<p align="center">
  <img src="assets/screenshot-webapp.png" alt="Cobalt Server WebApp — Category-First Home" width="100%" />
</p>

### Cobalt Code Web & WebChat
<table>
  <tr>
    <td width="50%">
      <p align="center"><strong>Cobalt Code Web</strong></p>
      <img src="assets/screenshot-codeweb.png" alt="Cobalt Code Web UI" width="100%" />
    </td>
    <td width="50%">
      <p align="center"><strong>Cobalt WebChat</strong></p>
      <img src="assets/screenshot-webchat.png" alt="Cobalt WebChat UI" width="100%" />
    </td>
  </tr>
</table>

### Terminal UIs — Cobalt Server & Cobalt Agent
<table>
  <tr>
    <td width="50%">
      <p align="center"><strong>Cobalt Server TUI</strong></p>
      <img src="assets/screenshot-server-tui.png" alt="Cobalt Server TUI" width="100%" />
    </td>
    <td width="50%">
      <p align="center"><strong>Cobalt Agent TUI (<code>cobalt</code>)</strong></p>
      <img src="assets/screenshot-agent-tui.png" alt="Cobalt Agent TUI" width="100%" />
    </td>
  </tr>
</table>

---

## Benchmarks

### 2× Tesla P100 · 32GB VRAM

<p align="center">
  <img src="assets/p100-benchmarks.png" alt="Cobalt 2x Tesla P100 LLM Benchmarks" width="100%" />
</p>

### 1× Tesla P100 · 16GB VRAM + RAM Offload

<p align="center">
  <img src="assets/p100-1x-benchmarks.png" alt="Cobalt 1x Tesla P100 LLM Benchmarks (RAM Offload)" width="100%" />
</p>

---

## Downloads (`v0.1`)

Unified releases bundle both **`cobalt-server`** and **`cobalt`** (agent). Prebuilt packages are available on the [Releases page](https://github.com/Monoarchy/Cobalt/releases/latest) and [monoarchy.com/cobalt](https://monoarchy.com/cobalt).

| Platform | Architecture | Package |
|---|---|---|
| **macOS** | Apple Silicon (M1–M4, MLX) | [`Cobalt-v0.1-macos-arm64.dmg`](https://github.com/Monoarchy/Cobalt/releases/download/v0.1/Cobalt-v0.1-macos-arm64.dmg) |
| **macOS** | Intel (`x86_64`, `ik_llama.cpp`) | [`Cobalt-v0.1-macos-x86_64.dmg`](https://github.com/Monoarchy/Cobalt/releases/download/v0.1/Cobalt-v0.1-macos-x86_64.dmg) |
| **Linux (Arch / Generic)** | `x86_64` | [`cobalt-v0.1-arch-x86_64.tar.gz`](https://github.com/Monoarchy/Cobalt/releases/download/v0.1/cobalt-v0.1-arch-x86_64.tar.gz) · [headless](https://github.com/Monoarchy/Cobalt/releases/download/v0.1/cobalt-v0.1-arch-x86_64-headless.tar.gz) |
| **Linux (Debian / Ubuntu)** | `amd64` | [`cobalt_0.1.0_amd64.deb`](https://github.com/Monoarchy/Cobalt/releases/download/v0.1/cobalt_0.1.0_amd64.deb) · [`tar.gz`](https://github.com/Monoarchy/Cobalt/releases/download/v0.1/cobalt-v0.1-debian-x86_64.tar.gz) · [headless](https://github.com/Monoarchy/Cobalt/releases/download/v0.1/cobalt-v0.1-debian-x86_64-headless.tar.gz) |

SHA-256 checksums are attached to every release (`SHA256SUMS-arch.txt`, `SHA256SUMS-debian.txt`, `*.dmg.sha256`).

---

## Repository Layout

| Path | Description |
|---|---|
| [`cobalt-server/`](cobalt-server) | Local AI inference orchestrator, OpenAI-compatible proxy, HTTPS WebApp, TUI, native GUI, and `ctl` bridge. |
| [`cobalt-agent/`](cobalt-agent) | Fast, Rust-based local-first coding agent TUI (`cobalt`). |
| [`cobalt-addons/`](cobalt-addons) | Optional addons: `whisper` (STT), `webchat`, `codeweb`, `chim`, and `pems`. |
| [`cobalt-server/tuning/`](cobalt-server/tuning) | Community hardware tuning profiles, raw sweep logs, and variant files. |
| [`docker/`](docker) | Container image definition for Cobalt Code Web project sandboxes. |

---

## Build From Source

**Prerequisites:** Rust / Cargo, a C compiler (`cc` / `clang` / `gcc`), and Docker Engine (for `codeweb` project containers; set `COBALT_SKIP_DOCKER_CHECK=1` to bypass).

```bash
git clone https://github.com/Monoarchy/Cobalt.git
cd Cobalt
./build.sh                 # builds & installs cobalt-server + cobalt into ~/.local/bin
```

Build options:

```bash
./build.sh --server        # cobalt-server only
./build.sh --agent         # cobalt agent only
./build.sh --no-gui        # headless server (no GTK/WebKit2GTK required)
./build.sh --gui           # force-enable native desktop GUI
./build.sh --test          # run unit tests before installing
```

---

## Quick Start

```bash
# Start the HTTPS WebApp on :9090
cobalt-server --webapp

# Or run headless (LLM :8080, STT :8081, TTS :8082)
cobalt-server --headless --json

# Launch the coding agent TUI
cobalt

# Pair an agent from another machine on your LAN
# Inside cobalt: /connect <SERVER_IP>

# Install & start an optional addon (e.g. always-on Whisper STT)
cobalt-server -a whisper -install && cobalt-server -a whisper -start
```

---

## Contributing

Want to share your **hardware settings & benchmarks**, add support for a **new GPU/CPU**, or integrate a **new inference engine**?

Read **[`CONTRIBUTING.md`](CONTRIBUTING.md)** — one consolidated guide covering:
- Running `cobalt-server ctl hw`, `bench`, `sweep`, and `profile`
- Submitting `cobalt-tuning-profile/v1` profiles and raw JSONL sweep logs
- Adding hardware rules to `cobalt-server/src/hwdb.rs`
- Integrating new engine backends

---

<p align="center">
  <sub>MIT License · Built by <a href="https://monoarchy.com">Monoarchy</a></sub>
</p>
