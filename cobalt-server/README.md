<p align="center">
  <img src="assets/cobalt-logo.svg" alt="Cobalt Server" width="88" />
</p>

<h1 align="center">COBALT 0.1 — SERVER</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-3B82F6?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/Built%20with-Rust-2563EB?style=for-the-badge&logo=rust&logoColor=white" alt="Rust" />
</p>

<p align="center">
  Cobalt Server is an auto-configuring manager that sits on top of local AI inference engines like llama.cpp and LM Studio so you don't have to fight launch flags or hardware settings. It automatically detects your VRAM and RAM to handle offloading, logs your models and setups in a built-in SQLite database, and makes it simple to attach LoRA adapters and adjust context windows—even if you aren't technical. It runs in the terminal, as an HTTPS WebApp (<code>cobalt-server --webapp</code>), or as a native desktop GUI app (<code>cobalt-server -gui</code>) for Linux and macOS, and works cleanly out of the box with Cobalt Agent.
</p>

<p align="center">
  <img src="assets/screenshot-server.png" alt="Cobalt Server TUI" width="100%" />
</p>

## Headless & AI-Agent Control

```bash
cobalt-server --headless --json           # no UI: LLM :8080, STT :8081, TTS :8082
cobalt-server ctl status                  # JSON status for scripts / AI agents
cobalt-server ctl set-flags <model> --set-args "-fa on -b 4096 -ub 2048" --wait
cobalt-server ctl sweep <model> --variants-file tuning/variants/llama-family-03-batching.txt
cobalt-server ctl watch --logs            # stream errors & engine logs as JSON Lines
```

Tuned your hardware with an agent? Share it — see [CONTRIBUTING.md](../CONTRIBUTING.md).

---

<p align="center">
  <sub>Licensed under the <a href="LICENSE">MIT License</a>.</sub>
</p>
