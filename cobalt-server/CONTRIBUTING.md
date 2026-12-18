# Contributing to Cobalt Server

Thank you for helping expand **Cobalt Server** across more hardware configurations, operating systems, and inference engines!

Anyone can openly fork this repository and submit a Pull Request for review — especially improvements that broaden hardware compatibility (NVIDIA Pascal/Volta/Turing/Ampere/Ada/Blackwell, AMD ROCm/Vulkan, Apple Silicon Metal/MLX, Intel Arc, CPU-only, multi-GPU setups, etc.).

> **Tuning flags for your hardware with an AI agent?** Follow the standardized agent tuning protocol in [CONTRIBUTE.md](CONTRIBUTE.md) (`cobalt-server --headless` + `cobalt-server ctl sweep/profile`) and submit results under `tuning/`.

## How to Submit Changes

1. **Fork** `Monoarchy/cobalt-server` on GitHub and clone your fork locally.
2. **Create a feature branch** from `main`:
   ```bash
   git checkout -b feat/my-hardware-improvement
   ```
3. **Make your changes** and test locally:
   ```bash
   cargo test
   cargo build --release
   ```
4. **Open a Pull Request** against `Monoarchy/cobalt-server:main` using the PR template. Include your hardware specs (OS, CPU, GPU/VRAM, driver/CUDA/ROCm/Metal version) so the maintainer can review and test efficiently.

## Key Areas for Hardware Expandability

- **Hardware Detection & Profiles (`src/hwdb.rs`)**: Detecting GPUs, VRAM, compute capabilities, Apple Silicon unified memory, Vulkan/ROCm devices, and auto-tuning engine defaults per tier.
- **Engine Adapters & Launch Flags (`src/engines.rs`)**: Adding or tuning flags for `pxa`, `llama.cpp`, `scream-p100`, `mlx`, `whisper.cpp`, `higgs`, `xtts`, or new inference backends.
- **Memory & Context Calibration (`src/memdb.rs`)**: Improving VRAM/RAM/KV-cache estimation formulas across diverse GPUs and model architectures.
- **Model Discovery (`src/models.rs`, `src/config.rs`)**: Supporting new model formats, directory layouts, or quantization schemes cleanly within their engine category.
- **WebApp & TUI (`src/webapp.rs`, `src/webapp.html`, `src/tui.rs`)**: Keeping both interfaces responsive, accessible, and cross-platform.

## Guidelines

- Keep PRs focused and well-scoped (one hardware tier, engine fix, or feature per PR).
- Avoid breaking existing hardware tiers (e.g., pre-Volta CUDA `sm_60` / Tesla P100, Apple Silicon, CPU-only).
- Never commit API keys, model weights, voice clips, or local machine logs.
- Run `cargo test` before submitting.
