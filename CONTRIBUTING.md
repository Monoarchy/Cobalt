# Contributing to Cobalt

This single guide covers **everything** you can contribute to `Monoarchy/Cobalt`:

1. [Hardware Settings & Benchmark Profiles](#1-hardware-settings--benchmark-profiles)
2. [Adding Support for New Cards (GPUs / CPUs)](#2-adding-support-for-new-cards-gpus--cpus)
3. [Adding Support for New Inference Engines](#3-adding-support-for-new-inference-engines)
4. [Pull Request Checklist](#4-pull-request-checklist)

---

## 1. Hardware Settings & Benchmark Profiles

Use Cobalt's headless control bridge (`cobalt-server --headless` + `cobalt-server ctl`) to benchmark and tune flags on your machine, then share the resulting profile so everyone with the same hardware gets the speedup automatically.

### Quick Start

```bash
cobalt-server --headless --json                       # 1. start detached (no UI)
cobalt-server ctl hw                                   # 2. fingerprint hardware & hardware_slug
cobalt-server ctl load <model> --wait                  # 3. load target model
cobalt-server ctl bench --prompt-tokens 512 --max-tokens 64 --runs 3 > baseline.json
cobalt-server ctl sweep <model> \
  --variants-file cobalt-server/tuning/variants/<file>.txt \
  --objective balanced \
  --out cobalt-server/tuning/sweeps/<hardware_slug>/<engine>/<model-slug>-<YYYYMMDD>.jsonl
cobalt-server ctl set-flags <model> --set-args "<winning flags>" --wait
cobalt-server ctl chat "Write a haiku about GPUs."     # 4. verify output quality
cobalt-server ctl profile \
  --contributor <github-user> \
  --agent <agent-name-or-manual> \
  --notes "<gains and failed variants>"                # 5. write profile JSON
```

Every `ctl` command prints JSON to stdout and exits non-zero on failure.

### Key `ctl` Commands

| Command | Purpose |
|---|---|
| `ctl status` / `ctl health` | Slot PIDs, active engines/models, GPU/RAM usage, `last_error` |
| `ctl hw` | Hardware fingerprint + stable `hardware_slug` (e.g. `2x-tesla-p100-pcie-16gb`) |
| `ctl models` / `ctl load <id> --wait` | List or load/switch models (`--category llm\|stt\|tts`) |
| `ctl get-config <id>` / `ctl set-flags <id> ...` | Inspect or edit saved flags in `config.toml` (`--wait` reloads) |
| `ctl bench [--prompt-tokens N] [--max-tokens N] [--runs N]` | Median prompt-processing (**pp**) and decode (**tg**) tok/s |
| `ctl sweep <id> --variant "..." \| --variants-file f` | Automated one-group-at-a-time flag sweep with JSONL output |
| `ctl logs` / `ctl errors` / `ctl watch --logs` | Inspect or stream engine console logs and crashes/OOMs |
| `ctl chat "<prompt>"` | Sanity-check output quality (fast gibberish is a regression) |
| `ctl profile` | Generates `cobalt-tuning-profile/v1` JSON with paths/secrets stripped |
| `ctl apply-profile <file> --wait` | Apply another contributor's profile to your local model |

**Variant syntax:** mix raw engine flags with Cobalt `@` settings:

```text
-fa on -b 4096 -ub 2048 @kv=q8 @ctx=16384 @ngl=999 @threads=14 @kv-offload=false @ngram=nvme @engine=pxa
```

### Benchmarking Rules

1. **Always record a baseline first** on stock flags.
2. **Change one flag group at a time**:
   1. GPU placement / split (`@ngl=999`, single GPU vs `-sm layer` / `-sm tensor` / `-sm row`, `-ts`)
   2. Flash Attention (`-fa on` / `-fa off`)
   3. Batch & micro-batch (`-b`, `-ub` — biggest lever for **pp**)
   4. KV cache (`@kv=fp16|q8|q4`, `@kv-offload=`, leave `>= 5%` VRAM headroom at target `@ctx=`)
   5. CPU threads (`@threads=`, `-tb`)
   6. Engine-specific flags or alternate engine (`@engine=...`)
3. **Keep bench params identical** across runs and compare **medians**.
4. **Noise threshold:** treat `< 3%` differences as noise unless repeated across two sweeps.
5. **Check quality** with `ctl chat` after picking a winner.
6. **Log failures too** (OOM, unsupported kernel, crash) — failed flags prevent wasted runs for others.
7. **Never commit** model weights, voice clips, API keys, hostnames/IPs, or personal paths.

> **Reference result (`2x-tesla-p100-pcie-16gb`, `sm_60`, PXA):**
> - **Inkling-2 Mini:** 1 GPU, `-b 4096 -ub 2048 -fa on` → `317 pp / 28.6 tg tok/s`
> - **Qwen4-35B-A3B:** 2 GPUs, `-b 4096 -ub 4096 -ts 0.45,0.55`, `q8` KV, FA on → `582 pp (2k) / 87.5 tg tok/s`

---

## 2. Adding Support for New Cards (GPUs / CPUs)

To make your measured tuning profile the **automatic default** for anyone with the same hardware:

1. **Add/confirm the `HardwareTier`** in `cobalt-server/src/hwdb.rs`:
   - Check if your GPU/chip already maps to a tier (e.g., Pascal P100, Ampere, Apple Silicon, AMD ROCm/Vulkan).
   - If not, add a new `HardwareTier` variant and detection rule without changing existing tiers.
2. **Add a rule to `seed_hw_rules()`** in `cobalt-server/src/hwdb.rs`:
   - Format: `(model_pattern, tier, engine, single_gpu, cpu_only, gpu_layers, extra_args, note)`
   - Include your measured `pp`/`tg` numbers in `note`.
3. **Add a unit test** in `cobalt-server/src/hwdb.rs` verifying your rule is selected.
4. **Run tests:** `./build.sh --test` (or `cargo test` inside `cobalt-server/`).

---

## 3. Adding Support for New Inference Engines

When adding a new LLM, STT, TTS, or image-generation engine backend:

1. **Wire the engine definition & launch flags** in `cobalt-server/src/`:
   - Register the engine identifier, default binary detection, supported categories (`llm`, `stt`, `tts`, `image`), and health/props endpoint.
   - Map Cobalt's standard settings (`ctx_size`, `kv_cache_type`, `n_gpu_layers`, `threads`, `extra_args`) into the engine's CLI args.
2. **Add hardware compatibility rules** in `cobalt-server/src/hwdb.rs` so the UI recommends the engine at the top for the hardware/model combinations where it wins.
3. **Verify via the control bridge:**
   - Start headless (`cobalt-server --headless --json`), load a model with `ctl load <model> --engine <new-engine> --wait`, run `ctl bench`, and confirm `ctl chat` and clean shutdown (`cobalt-server --stop` frees VRAM).
4. **Document minimal install/build notes** only where needed (don't add duplicate `CONTRIBUTE`/`benchmark` markdown files).

---

## 4. Pull Request Checklist

- **Branch:** `tune/<hardware_slug>/<engine>/<model-slug>` (or `feat/<topic>`)
- **Tuning PR title:** `tune(<hardware_slug>): <engine> <model> pp <X>→<Y> tok/s, tg <A>→<B> tok/s`
- **Include:**
  - `cobalt-server/tuning/profiles/<hardware_slug>/<engine>/<model-slug>.json` (generated by `ctl profile`)
  - `cobalt-server/tuning/sweeps/<hardware_slug>/<engine>/<model-slug>-<YYYYMMDD>.jsonl` (raw `sweep --out` log, including failures)
  - Optional: `cobalt-server/src/hwdb.rs` rule + unit test
- **Verify:**
  - [ ] Baseline recorded first, one flag group changed per sweep
  - [ ] `ctl chat` output sanity-checked
  - [ ] No model weights, keys, hostnames, or personal paths committed
  - [ ] `./build.sh --test` passes (if Rust source was modified)
