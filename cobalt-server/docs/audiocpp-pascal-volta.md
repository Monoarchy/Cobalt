# `audio.cpp` Optimizations for NVIDIA Pascal & Volta (P100 / P40 / GTX 10 / V100)

*Benchmarked 2026-12-18 on `0xShug0/audio.cpp` (`eafeb7c`, `ggml 0.12.0`, CUDA 12.8, `sm_60`, Release) running on **2× NVIDIA Tesla P100-PCIE-16GB** + **Intel Xeon E5-2680 v4 (14c/28t)**.*

Cobalt Server (`src/hwdb.rs` → `recommended_audiocpp_tuning`, wired in `src/engines.rs`) automatically detects **Pascal (`sm_60` P100, `sm_61` P40/GTX 10-series/Titan Xp/Quadro P, including ≤ 8 GiB cards under `NvidiaLowVram`)** and **Volta (`sm_70` V100/GV100/Titan V)** and applies these defaults whenever the user has not explicitly overridden the corresponding flag in `extra_args`.

---

## Automatic Rules Applied by Cobalt Server

| Model / Category | Backend | `--threads` | Auto `--session-option` | Tiers |
|---|---|---:|---|---|
| `micro_wake_word` | `cpu` | `1` | *(none)* | Pascal (`sm_60`/`sm_61`), Volta (`sm_70`) |
| `firered_vad`, `ced`, `smart_turn` | `cpu` | `physical_cores` | *(none)* | Pascal (`sm_60`/`sm_61`), Volta (`sm_70`) |
| `omnivoice` | `cuda` | `max(cfg.threads, 4)` | `omnivoice.perf_mode=flash_attention`, `omnivoice.weight_type=f16` | **P100 (`sm_60`), V100 (`sm_70`)** |
| `omnivoice` | `cuda` | `max(cfg.threads, 4)` | `omnivoice.perf_mode=flash_attention` *(no `f16` — `sm_61` is 1:64 FP16)* | **Pascal `sm_61`** |
| `sortformer` (`sortformer_diar`) | `cuda` | `physical_cores` | `graph_capacity_mode=grow` *(keep default `f32` — `weight_type=f16` crashes)* | Pascal (`sm_60`/`sm_61`), Volta (`sm_70`) |
| `htdemucs`, `dettato` | `cuda` | `physical_cores` | *(none)* | Pascal (`sm_60`/`sm_61`), Volta (`sm_70`) |
| All other `audio.cpp` models | `cuda` | `physical_cores` | *(none)* | Pascal (`sm_60`/`sm_61`), Volta (`sm_70`) |

### Why `sm_61` skips `omnivoice.weight_type=f16`
- **P100 (`sm_60`)** has fast **2:1 native FP16** (18.7 TFLOPS FP16 vs 9.3 TFLOPS FP32).
- **V100 (`sm_70`)** has fast **Tensor Core FP16** (125 TFLOPS FP16 vs 15.7 TFLOPS FP32).
- **Pascal `sm_61`** (Tesla P40/P4, GTX 10-series, Titan Xp, Quadro P-series) has **1:64 FP16** throughput, so keeping native `q8_0`/`f32` weights is much faster.

### Environment Variables & Build Notes
- **Leave `GGML_CUDA_GRAPHS_PRE_AMPERE` unset.** Even on warm repeated `--request-sequence` calls, enabling CUDA graphs on `sm_60` was **1–3% slower** (`pocket_tts`, `moonshine_asr`, `omnivoice`, `htdemucs`, `soulx_singer`). Cobalt Server logs a warning if this variable is detected in the environment on Pascal/Volta.
- **`GGML_CUDA_FORCE_CUBLAS_COMPUTE_16F=1` is a no-op on P100** because `ggml-cuda` already picks FP16 cuBLAS compute for `sm_60`.
- **`GGML_CUDA_FORCE_CUBLAS` / `GGML_CUDA_FORCE_MMQ` rebuilds are unnecessary on P100:** `ggml-cuda/mmq.cu` already disables MMQ for `cc < 610` (no DP4A) and uses cuBLAS/MMVQ.
- **Prefix session options for `omnivoice`:** unprefixed `perf_mode=flash_attention` is silently ignored; always pass `omnivoice.perf_mode=flash_attention`.
- **`q8_0` vs `f16` GGUF files:** within ~1–2% on P100 (`htdemucs`, `sortformer_diar`); prefer `q8_0` to save VRAM/disk.
- **Keep `pocket_tts.use_full_mimi=true` (default):** setting it to `false` regressed latency from 1,144 ms to 1,929 ms on a 67-word paragraph.
- **Optional `GGML_CUDA_CUDNN_CONV2D=ON`:** only relevant if `libcudnn` is installed and you want to chase extra speed on conv-heavy models (`apollo`, `htdemucs`, `redimnet`).
- **Keep models resident** (`audiocpp_server` / `--request-sequence`): eliminates ~0.4–1.5s load time and cuts first-request warmup latency nearly in half.

---

## Measured P100 vs Xeon E5-2680 v4 Summary (All 17 Tasks)

Single-shot inference wall time (`metrics.wall_ms`, excluding model load; median of steady runs):

| Task | Model | Best Config | Time | Speed | vs Default `cuda -t 4` |
|---|---|---|---:|---:|---|
| `wake` | `micro_wake_word_okay_nabu` (`f32`) | `cpu --threads 1` | 76.1 ms | 185× RT | 3.1× faster (CUDA: 238.7 ms) |
| `vad` | `firered_vad` (`f32`) | `cpu --threads 14` | 34.5 ms | 408× RT | 1.19× faster (CUDA: 40.9 ms) |
| `cls` | `ced_tiny` (`f32`) | `cpu --threads 14` | 52.5 ms | 268× RT | 1.23× faster (CUDA: 64.7 ms) |
| `turn` | `smart_turn_v3_2` (`f32`) | `cpu --threads 14` | 41.3 ms | 144× RT | 1.28× faster (CUDA: 52.7 ms) |
| `spk` | `redimnet2-plus` (`f32`) | `cuda --threads 8` | 367.2 ms | 38.3× RT | ~same (CPU t14: 2,724 ms) |
| `asr` | `moonshine_streaming_tiny` (`q8_0`) | `cuda --threads 8` | 132.5 ms *(70.1 ms warm)* | 106× *(201× warm)* | ~same (CPU t14: 136 ms) |
| `align` | `cohere_transcribe_2_nano` (`q8_0`) | `cuda --threads 8` | 206.2 ms | 68.3× RT | ~same (CPU t14: 678 ms) |
| `diar` | `sortformer_diar_4spk_v1` (`q8_0`) | `cuda --threads 14` + `session_len_sec=30` | 96.1 ms | 291.5× RT | 1.11× vs t4 (t1: 148 ms) |
| `sep` | `htdemucs` (`q8_0`) | `cuda --threads 14` | 577.1 ms | 13.0× RT | 1.07× vs t4 (t1: 717 ms) |
| `s2s` | `apollo` (`f32`) | `cuda --threads 4` | 860.5 ms | 6.9× RT | ~same (CPU t14: 11.2s) |
| `midi` | `dettato` (`f16`) | `cuda --threads 14` | 1,414.2 ms | 5.3× RT | 1.05× vs t4 (t1: 3,072 ms) |
| `vc` | `tone_color_vc` (`f16`) | `cuda --threads 4` | 329.3 ms | 18.1× RT | ~same (CPU t14: 2.73s) |
| `tts` | `pocket_tts_english` (`q8_0`) | `cuda --threads 4` | 228.7 ms *(97.7 ms warm)* | 16.1× *(26.2× warm)* | ~same (CPU t14: 846 ms) |
| `clon` | `pocket_tts_english` (`q8_0`) | `cuda --threads 4` | 272.8 ms | 15.3× RT | ~same (CPU t14: 1.36s) |
| `vdes` | `omnivoice` (`q8_0`) | `cuda` + prefixed `perf_mode=flash_attention` + `weight_type=f16` | 1,022.7 ms *(32 st)* / 597 ms *(16 st)* | 2.74× / 4.69× RT | 1.18× faster (no step drop) |
| `svc` | `soulx_singer_svc` (`q8_0`) | `cuda --threads 4` *(or `num_steps=16`)* | 9,642 ms *(32 st)* / 5,527 ms *(16 st)* | 0.62× / 1.08× RT | 12.9× vs CPU (124.3s) |
| `gen` | `stable_audio_3_small_sfx` (`q8_0`) | `cuda --threads 4` *(or `--num-inference-steps 4`)* | 1,117 ms *(8 st)* / 893 ms *(4 st)* | 4.48× / 5.60× RT | ~same (CPU t14: 4.64s) |

## Reaction Time & Words/s (Speech/Text)

- **`moonshine_streaming_tiny` ASR** (14.1s, 22 words): ~401 ms load, 130.1 ms 1st req (**169 words/s**), **70.1 ms warm (314 words/s)**.
- **`cohere_transcribe_2_nano` ASR / Align** (14.1s, 22 words): ~520–542 ms load, **206–212 ms (104–107 words/s)**.
- **`pocket_tts` TTS** (9 words → 2.56s): ~471 ms load, 174 ms 1st req (**49 words/s**), **97.7 ms warm (92 words/s)**; streaming TTFA **~25–35 ms** (80 ms chunk, ~3.0–3.3 ms/Mimi step after). Long (67 words → 23.8s): **1,047 ms warm (64 words/s)**.
- **`omnivoice` Voice Design** (9 words → 2.80s): ~1,532 ms load, **1,023 ms tuned 32-step (8.8 words/s)** or **597 ms 16-step (15.1 words/s)**. Long (67 words → 26.0s): **7,272 ms FA 32-step (9.2 words/s)** (down from 8,764 ms / 7.6 words/s).
