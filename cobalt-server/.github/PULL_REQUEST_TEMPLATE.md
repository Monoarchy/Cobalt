## Summary
<!-- Briefly describe what this PR improves, fixes, or adds. -->

## Hardware & Environment Tested
- **OS / Arch**: (e.g., Debian 12 x86_64, macOS 15 arm64, Ubuntu 24.04 x86_64)
- **CPU / RAM**: (e.g., Ryzen 9 / 64 GB RAM)
- **GPU(s) & VRAM**: (e.g., 2x Tesla P100 16GB `sm_60`, RTX 4090 24GB, M3 Max 64GB, AMD RX 7900 XTX, CPU-only)
- **Driver / Runtime**: (e.g., CUDA 12.4, ROCm 6.2, Vulkan, Metal)
- **Engine(s) Tested**: (e.g., PXA, llama.cpp, Scream-P100, Whisper.cpp, Higgs v2, XTTS)

## Type of Change
- [ ] Hardware compatibility / new hardware tier (`src/hwdb.rs`)
- [ ] Engine adapter or launch flag tuning (`src/engines.rs`)
- [ ] Memory / KV-cache estimation (`src/memdb.rs`)
- [ ] WebApp / TUI improvement (`src/webapp.rs`, `src/webapp.html`, `src/tui.rs`)
- [ ] Bug fix
- [ ] Documentation
- [ ] Performance tuning profile (`tuning/`) — please use the tuning template (`?template=tuning.md`) and follow [CONTRIBUTE.md](../CONTRIBUTE.md)

## Verification
- [ ] `cargo test` passes
- [ ] `cargo build --release` succeeds
- [ ] Tested live with at least one model on the hardware listed above
