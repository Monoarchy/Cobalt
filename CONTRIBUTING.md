# Contributing to Cobalt

Single guide for contributing to `Monoarchy/Cobalt`:
1. [Hardware Tuning & Benchmark Profiles](#1-hardware-tuning--benchmark-profiles) (incl. [`ik_llama.cpp` MoE Offloading](#ik_llamacpp-moe--hybrid-vramram-offloading))
2. [Adding GPU/CPU Support](#2-adding-gpucpu-support)
3. [Adding Inference Engines](#3-adding-inference-engines)
4. [PR Checklist](#4-pr-checklist)

---

## 1. Hardware Tuning & Benchmark Profiles

Use the headless control bridge (`cobalt-server --headless` + `cobalt-server ctl`) to sweep flags and generate a shareable `cobalt-tuning-profile/v1` JSON.

### Quick Start

```bash
cobalt-server --headless --json                      # start detached (no UI)
cobalt-server ctl hw                                 # fingerprint + hardware_slug
cobalt-server ctl load <model> --wait                # load target model
cobalt-server ctl bench --prompt-tokens 512 --max-tokens 64 --runs 3 > baseline.json
cobalt-server ctl sweep <model> \
  --variants-file cobalt-server/tuning/variants/<file>.txt \
  --objective balanced \
  --out cobalt-server/tuning/sweeps/<hardware_slug>/<engine>/<model-slug>-<YYYYMMDD>.jsonl
cobalt-server ctl set-flags <model> --set-args "<winning flags>" --wait
cobalt-server ctl chat "Write a haiku about GPUs."    # quality sanity check
cobalt-server ctl profile \
  --contributor <github-user> \
  --agent <agent-name-or-manual> \
  --notes "<gains and failed variants>"              # write sanitized profile JSON
```

Every `ctl` command outputs JSON to stdout and exits non-zero on error.

### Key `ctl` Commands

| Command | Purpose |
|---|---|
| `ctl status` / `ctl health` | PIDs, active engines/models, GPU/RAM usage, `last_error` |
| `ctl hw` | Hardware fingerprint + `hardware_slug` (e.g. `2x-tesla-p100-pcie-16gb`) |
| `ctl models` / `ctl load <id> --wait` | List/load models (`--category llm\|stt\|tts`) |
| `ctl get-config <id>` / `ctl set-flags <id> ...` | Read/update flags in `config.toml` (`--wait` reloads) |
| `ctl bench [--prompt-tokens N] [--max-tokens N] [--runs N]` | Median **pp** (prompt) and **tg** (decode) tok/s |
| `ctl sweep <id> --variant "..." \| --variants-file f` | One-group-at-a-time sweep → JSONL log |
| `ctl logs` / `ctl errors` / `ctl watch --logs` | Console logs, crashes, OOMs |
| `ctl chat "<prompt>"` | Output quality check (fast gibberish = regression) |
| `ctl profile` / `ctl apply-profile <file> --wait` | Export or apply `cobalt-tuning-profile/v1` JSON |

**Variant syntax** (mix raw engine flags with Cobalt `@` settings):
```text
-fa on -b 4096 -ub 2048 @kv=q8 @ctx=16384 @ngl=999 @threads=14 @kv-offload=false @ngram=nvme @engine=pxa
```

### Benchmarking Rules

1. **Baseline first** on stock flags; keep bench params identical and compare **medians**.
2. **One flag group per sweep:**
   1. Placement/split (`@ngl=999`, single GPU vs `-sm layer|tensor|row`, `-ts`)
   2. Flash Attention (`-fa on|off`)
   3. Batching (`-b`, `-ub` — main **pp** lever)
   4. KV cache (`@kv=fp16|q8|q4`, `@kv-offload=`; keep `>=5%` VRAM headroom at target `@ctx=`)
   5. CPU threads (`@threads=`, `-tb`)
   6. Engine-specific flags or alternate engine (`@engine=...`)
3. **Noise floor:** ignore `<3%` diffs unless reproduced across two sweeps.
4. **Always run `ctl chat`** on winners and **log failures** (OOM, unsupported kernel, crash).
5. **Never commit** weights, voice clips, API keys, hostnames/IPs, or personal paths.

> **Reference (`2x-tesla-p100-pcie-16gb`, `sm_60`, PXA):**
> - Inkling-2 Mini: 1 GPU, `-b 4096 -ub 2048 -fa on` → `317 pp / 28.6 tg tok/s`
> - Qwen4-35B-A3B: 2 GPUs, `-b 4096 -ub 4096 -ts 0.45,0.55`, `q8` KV, FA on → `582 pp (2k) / 87.5 tg tok/s`

---

### `ik_llama.cpp` MoE & Hybrid VRAM/RAM Offloading

For single-GPU rigs with limited VRAM and generous RAM (e.g. **RTX 3060 12GB VRAM + 32GB RAM** → ~10–11GB usable VRAM, ~24–26GB usable RAM):

- **Split rule:** Keep always-active tensors (**attention, dense FFNs, shared experts `shexp`, norms, KV cache**) in VRAM via `-ngl 999`. Spill bulky **routed experts (`ffn_*_exps`)** to system RAM.
- **Model sizing:** Target ~20–32GB MoE GGUF quants (`IQ4_NL`, `IQ4_XS`, `Q4_K_M`, `IQ3_S`) so weights + OS overhead fit without swapping.
- **RAM bandwidth:** Hybrid **tg** is DDR4/DDR5 bandwidth-bound — enable XMP/EXPO in BIOS.

#### Flag Reference

| Group | Flag | Effect / Notes |
|---|---|---|
| **Offload** | `-ngl 999` (`--n-gpu-layers`) | Push all non-overridden layers to GPU. |
| **Offload** | `-cmoe` / `--cpu-moe` | Shortcut: offload **all** routed MoE expert tensors to CPU/RAM. |
| **Offload** | `-ncmoe N` / `--n-cpu-moe N` | Offload routed experts for `N` layers to CPU/RAM; keep remaining experts in leftover VRAM. |
| **Offload** | `-ot "<regex>=<dev>"` (`--override-tensor`) | Repeatable regex placement (first match wins). Examples:<br>• All experts to RAM: `-ot "exps=CPU"` or `-ot "ffn_.*_exps=CPU"`<br>• Partial (pin blk 0–5 to GPU, rest RAM): `-ot "blk\.([0-5])\.ffn_.*_exps=CUDA0" -ot "ffn_.*_exps=CPU"`<br>• Targeted: match `ffn_up_exps`, `ffn_gate_exps`, `ffn_down_exps`; keep `ffn_.*_shexp=CUDA0`. |
| **Offload** | `-op <id>,<0\|1>` (`--offload-policy`) | Per-op GPU offload override (e.g. `-op 27,0` disables GPU `MUL_MAT_ID` for MoE experts). |
| **MoE Kernel** | `-fmoe` / `--fused-moe` (`--no-fmoe`) | Fuses MoE `ffn_up` + `ffn_gate` kernels (major speedup). |
| **MoE Kernel** | `-rtr` / `--run-time-repack` | Row-interleaved SIMD repack for CPU tensors. **Warning:** avoid with K-quants (`Q4_K_M`, etc.) in hybrid CPU/GPU runs — lacks CUDA row-interleaved kernels and forces matmuls to CPU, tanking **pp**. |
| **MoE Kernel** | `-ser <mode>,<k_min>` (`--smart-expert-reduction`) | Caps active experts/token (e.g. `-ser 1,6`) for faster **tg** at a small quality cost. Always verify with `ctl chat`. |
| **MoE Kernel** | `-mqkv` / `--merge-qkv` | Merges Q/K/V projections (disables `mmap`; needs full RAM load). |
| **Attn / KV** | `-fa on` (`--flash-attn`) | Cuts KV VRAM and accelerates long context. |
| **Attn / KV** | `-ctk <t> -ctv <t>` | KV cache quant (`q8_0` balanced, `q4_0`/`q4_1` max context). |
| **Attn / KV** | `-nkvo` (`--no-kv-offload`) | Keep KV cache in RAM (last resort if VRAM is full). |
| **Attn / KV** | `-mla <1\|2\|3>` | Multi-head Latent Attention (DeepSeek-V3/R1): `1`=CPU, `2`=hybrid pp, `3`=CUDA/CPU tg. |
| **Attn / KV** | `-amb <MB>` (`--attention-max-batch`) | Caps attention scratch buffer (default `256`); lowers peak VRAM on long ctx / MLA. |
| **Perf / Mem** | `-b <N> -ub <N>` | Logical/micro batch (e.g. `-b 2048 -ub 512` or `-b 4096 -ub 1024`; lower `-ub` saves VRAM). |
| **Perf / Mem** | `-t <N>` / `-tb <N>` | Decode threads (**physical cores**, not hyperthreads) / prompt-batch threads. |
| **Perf / Mem** | `--no-mmap` | Load weights into physical RAM (avoids mmap page-fault stutters; watch swap on 32GB). |
| **Multi-GPU** | `-sm <layer\|row\|graph>`, `-ts <ratios>` | Split mode & ratios. Add `-cuda graphs=0` if partial offload + `-sm graph` emits gibberish. |

#### Starter Presets (RTX 3060 12GB + 32GB RAM, `ctl sweep` Variant Syntax)

```text
# Full expert offload (safest default, leaves VRAM headroom for 16k ctx)
-fa on -fmoe -b 2048 -ub 512 -ot "exps=CPU" @kv=q8 @ctx=16384 @ngl=999 @threads=6 @engine=ik_llama

# Full offload using built-in convenience flag + no-mmap (try if >=4GB free RAM)
-fa on -fmoe -cmoe --no-mmap -b 2048 -ub 512 @kv=q8 @ctx=16384 @ngl=999 @threads=6 @engine=ik_llama

# Partial offload (pin first 6 layers' experts to 12GB VRAM, tune range 0-N until ~95% VRAM)
-fa on -fmoe -b 2048 -ub 512 -ot "blk\.([0-5])\.ffn_.*_exps=CUDA0" -ot "ffn_.*_exps=CPU" @kv=q8 @ctx=16384 @ngl=999 @threads=6 @engine=ik_llama

# Partial offload with layer count shorthand (increase N if OOM, decrease if VRAM free)
-fa on -fmoe -ncmoe 24 -b 2048 -ub 512 @kv=q8 @ctx=16384 @ngl=999 @threads=6 @engine=ik_llama

# Tight-RAM / max-speed experiment (verify quality with `ctl chat` — `-ser` can hurt coherence)
-fa on -fmoe -ser 1,6 -b 2048 -ub 512 -ot "exps=CPU" @kv=q4 @ctx=16384 @ngl=999 @threads=6 @engine=ik_llama
```

---

## 2. Adding GPU/CPU Support

1. Confirm or add a `HardwareTier` variant + detection rule in `cobalt-server/src/hwdb.rs` (preserve existing tiers).
2. Add a rule in `seed_hw_rules()` (`(model_pattern, tier, engine, single_gpu, cpu_only, gpu_layers, extra_args, note)`) with measured `pp`/`tg` in `note`.
3. Add a unit test in `cobalt-server/src/hwdb.rs` asserting selection.
4. Verify: `./build.sh --test` (or `cargo test` in `cobalt-server/`).

---

## 3. Adding Inference Engines

1. Register engine ID, binary detection, categories (`llm`, `stt`, `tts`, `image`), health/props endpoint, and CLI arg mapping (`ctx_size`, `kv_cache_type`, `n_gpu_layers`, `threads`, `extra_args`) in `cobalt-server/src/`.
2. Add recommendation rules in `cobalt-server/src/hwdb.rs`.
3. Verify via bridge: `cobalt-server --headless --json` → `ctl load <model> --engine <new-engine> --wait` → `ctl bench` → `ctl chat` → `cobalt-server --stop`.
4. Keep docs minimal — don't add duplicate `CONTRIBUTE`/benchmark markdown files.

---

## 4. PR Checklist

- **Branch:** `tune/<hardware_slug>/<engine>/<model-slug>` or `feat/<topic>`
- **Title:** `tune(<hardware_slug>): <engine> <model> pp <X>→<Y> tok/s, tg <A>→<B> tok/s`
- **Include:**
  - `cobalt-server/tuning/profiles/<hardware_slug>/<engine>/<model-slug>.json`
  - `cobalt-server/tuning/sweeps/<hardware_slug>/<engine>/<model-slug>-<YYYYMMDD>.jsonl` (incl. failures)
  - Optional: `cobalt-server/src/hwdb.rs` rule + test
- **Checks:**
  - [ ] Baseline recorded; one flag group per sweep
  - [ ] `ctl chat` quality verified
  - [ ] No weights, keys, hostnames, or personal paths committed
  - [ ] `./build.sh --test` passes (if Rust code changed)
