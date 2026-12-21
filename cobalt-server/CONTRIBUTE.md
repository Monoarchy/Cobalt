# CONTRIBUTE.md — Agent Tuning Protocol for Cobalt Server

This file is a **standard procedure for AI agents (and humans) to tune Cobalt Server on a specific hardware setup** and to send the results back as a pull request, so that anyone else with the same hardware gets the same speed-ups automatically.

It's the same loop we used to tune 2× Tesla P100 (`sm_60`): change one flag group, reload, benchmark, keep what helps, write down what doesn't, then turn the winners into a hardware rule.

> For general code contributions (new engines, UI, bug fixes) see [CONTRIBUTING.md](CONTRIBUTING.md). This file covers **performance tuning contributions**.

---

## 0. TL;DR for agents

```bash
cobalt-server --headless --json                      # 1. start the server with no UI (detached)
cobalt-server ctl hw                                  # 2. fingerprint the hardware
cobalt-server ctl load <model> --wait                 # 3. load the model you are tuning
cobalt-server ctl bench > baseline.json               # 4. baseline numbers
cobalt-server ctl sweep <model> --variants-file tuning/variants/<file>.txt \
    --objective balanced --out sweep.jsonl            # 5. automated flag sweep
cobalt-server ctl watch --logs --duration 30          #    (look at errors/logs at any point)
cobalt-server ctl set-flags <model> --set-args "<winning args>" --wait
cobalt-server ctl profile --contributor <gh-user> --agent <agent-name> \
    --notes "<what you tried>"                        # 6. write tuning/profiles/<hw>/<engine>/<model>.json
# 7. open a PR using the template in §6
```

Everything the bridge prints is **JSON on stdout**, and it exits non-zero when something fails, so an agent can parse each step and branch on it.

---

## 1. The control bridge (headless + `ctl`)

### Start the server without a UI

| Command | What it does |
|---|---|
| `cobalt-server --headless` | Starts a detached daemon serving LLM `:8080`, STT `:8081`, TTS `:8082` (no WebApp/TUI/GUI). |
| `cobalt-server --headless --foreground` | Runs the same thing in the foreground (for systemd, Docker, CI, or an agent that wants to own the process). |
| `cobalt-server --headless --json` | Prints the startup result as JSON: `{"status":"live","pid":…,"ports":{…}}`. |
| `cobalt-server serve --model <id> [--engine …] [--ctx …] [--kv-cache q8] [--ngl 999] [--extra-arg=-fa --extra-arg=on]` | Runs in the foreground and loads a model with explicit flags straight away. |
| `cobalt-server --stop` | Stops the daemon and every engine. Leaves no orphaned processes and frees all VRAM. |

The bridge also works while the **WebApp (`--webapp`), TUI, or GUI** is running, because they all share the same `:8080/:8081/:8082` control API. So an agent can tune flags while a person watches in the WebApp.

### `cobalt-server ctl` — the agent bridge

Global options: `--category llm|stt|tts` (chooses the port), `--url http://host:port` (for a remote server), `--api-key` (or the `COBALT_API_KEY` environment variable), and `--compact` (one JSON object per line).

| Subcommand | Purpose |
|---|---|
| `status` | All 3 slots, PIDs, engines, models, GPU/RAM metrics, and `last_error`. |
| `health` | `/health` of the slot (exits 1 if unhealthy). |
| `models` | Models discovered for that slot. |
| `load <id> [--engine e] [--wait]` | Loads a model or switches to it. |
| `stop [--all \| --target llm]` | Stops one slot, or all of them. |
| `get-config <id>` | Shows the saved flags for a model. |
| `set-flags <id> [--ctx N] [--kv-cache q8] [--ngl 999] [--threads N] [--ngram nvme] [--set-args "…"] [--add-arg=…] [--remove-arg=…] [--clear-args] [--reload] [--wait]` | Edits flags while the server is running. They are saved to `config.toml`. Add `--wait` to reload and block until the engine is healthy. |
| `logs [--lines N] [--filter s]` | Recent engine console lines. |
| `errors [--limit N]` | Recent structured errors (crashes, OOMs, bad flags). |
| `watch [--logs] [--interval-ms 1000] [--duration S]` | **Streams** new errors (and log lines) as JSON Lines. |
| `chat "<prompt>"` | A one-shot request to check the output (catches flags that are fast but produce garbage). |
| `clear-context` | Clears the KV cache slot. |
| `bench [--prompt-tokens 512] [--max-tokens 64] [--runs 3]` | Median prompt-processing (**pp**) and decode (**tg**) speed in tok/s. |
| `sweep <id> --variant "…" … \| --variants-file f [--objective tg\|pp\|balanced] [--apply-best] [--out f.jsonl]` | For each variant: apply it, reload, wait until healthy, benchmark, and emit a JSONL line. Variants that fail to load are recorded along with their errors and log tail. Afterwards it restores the original flags (or keeps the winner with `--apply-best`). |
| `hw` | Hardware fingerprint plus a stable `hardware_slug` (e.g. `2x-tesla-p100-pcie-16gb`). |
| `profile [--model id] [--bench-file f] [--contributor u] [--agent a] [--notes …]` | Writes a `cobalt-tuning-profile/v1` JSON file to `tuning/profiles/<hardware_slug>/<engine>/<model>.json`. |
| `apply-profile <file> [--model id] [--wait]` | Applies someone else's profile to your local model. The output says whether your hardware matches theirs. |

**Variant syntax** (used by `sweep` and in variant files): raw engine args, optionally mixed with Cobalt settings:

```
-fa on -b 4096 -ub 2048 @kv=q8 @ctx=16384 @ngl=999 @threads=14 @kv-offload=false @ngram=nvme @engine=pxa
```

Lines beginning with `#` in a variants file are comments.

The raw HTTP endpoints sit under `/api/v1/cobalt/*` (`status`, `models`, `modelconfig`, `switch`, `stop`, `logs`, `errors`) together with the OpenAI-compatible `/v1/*`, if you'd rather call them directly.

---

## 2. Rules of the road (read before touching flags)

1. **Measure before you change anything.** Always record a `baseline` on the stock flags first. `sweep` does this automatically unless you pass `--no-baseline`.
2. **Change one flag group per variant** (batching, attention, KV cache, GPU split, threads, engine). If you change three things at once, you won't know which one helped.
3. **Use the same bench parameters for every comparison**: the same `--prompt-tokens`, `--max-tokens`, `--runs`, and `--effort off`. Only compare medians.
4. **Check output quality, not just speed.** After choosing a winner, run `ctl chat "Write a haiku about GPUs."` (and, for reasoning models, one short math question). A flag that makes the model 20% faster but produces gibberish is a regression.
5. **Watch for errors.** If a variant fails, `sweep` records `load_failed` / `bench_failed` with `recent_errors` and `log_tail`. Note why it failed (OOM, unsupported flag, `sm_60` lacking a kernel, …). Failed experiments are useful data, so put them in the PR.
6. **Watch VRAM headroom.** A winner that leaves less than ~5% VRAM free can OOM on longer contexts. Re-bench it at the context size you actually intend to ship (`@ctx=`).
7. **Leave the machine as you found it.** `sweep` restores the original flags by default. Don't modify engines or drivers, and don't rebuild CUDA, without the owner's permission.
8. **Noise threshold.** Treat differences of **< 3%** as noise unless they repeat across 2 separate sweeps.
9. **Never commit** model weights, voice clips, API keys, hostnames/IPs, or personal paths. `ctl profile` saves only model **file names**, never full paths.

---

## 3. The tuning loop

```
┌─ fingerprint (ctl hw) ─► load model ─► baseline bench ─┐
│                                                         ▼
│      ┌──────── sweep one flag group (variants file) ◄───┘
│      ▼
│  pick winner (objective) ─► quality check (ctl chat) ─► re-bench at target ctx
│      │
│      └─► next flag group, starting from the new winner ──┐
│                                                           │
└──────────── stop when 2 groups in a row give < 3% ◄───────┘
                     ▼
           ctl profile ─► PR
```

Suggested order of flag groups for llama.cpp-family engines (`pxa`, `llama`, `ik_llama`, `scream`, `llama-vulkan`, `llama-rocm`):

| # | Group | Typical variants | What it mostly moves |
|---|---|---|---|
| 1 | **GPU placement** | `@ngl=999`; single GPU vs split (`-sm layer`, `-sm row`, `-ts a,b`, `-mg 0`) | Both; multi-GPU PCIe hops often hurt tg |
| 2 | **Flash attention** | `-fa on` / `-fa off` | pp and long-context tg |
| 3 | **Batching** | `-b 512/2048/4096` × `-ub 256/512/1024/2048/4096` | **pp** (MoE models love big `-ub`) |
| 4 | **KV cache** | `@kv=fp16` / `q8` / `q4`, `@kv-offload=` | VRAM, long-context tg |
| 5 | **Threads** | `@threads=` physical cores, half, `1` (fully offloaded) | CPU-bound or hybrid tg |
| 6 | **Engine** | `@engine=pxa` vs `llama` vs `ik_llama` … | Everything |
| 7 | **Engine-specific** | e.g. `--no-mmap`, `--mlock`, `-ctk/-ctv`, speculative/ngram, CUDA env toggles | Varies |

For **STT/TTS** (`whisper`, `audiocpp`, `higgs`, `xtts`), use `--category stt|tts`. Measure wall-clock latency and the real-time factor (× RT) with the engine's own CLI or `/v1/audio/*`, and sweep backend (`cpu` vs `cuda`), `--threads`, and model-prefixed session options. [docs/audiocpp-pascal-volta.md](docs/audiocpp-pascal-volta.md) is the reference write-up of this kind of sweep.

Starter variant files live in [`tuning/variants/`](tuning/variants/). Copy one and adapt it to your hardware.

### Reference result: 2× Tesla P100-PCIE-16GB (`sm_60`), PXA

| Model | Winning flags | pp tok/s | tg tok/s | Why it won |
|---|---|---:|---:|---|
| Inkling-2 Mini | 1 GPU, `-b 4096 -ub 2048 -fa on` | 317 | 28.6 | FA off was −40%; layer-split across both P100s was −58% (PCIe hops) |
| Qwen4-35B-A3B | 2 GPUs, `-b 4096 -ub 4096 -ts 0.45,0.55`, `q8` KV, FA on | 582 (pp2k) | 87.5 | Big MoE ubatch: 2.5× prefill vs auto `-ub 256` |
| Muse-Glimmer-1.5-30B | 2 GPUs, `-b 2048 -ub 1024 -fa on`, FP16 KV, ctx 65536 | 141.05 (213.65 PXQ4) | 19.31 (22.93 PXQ4) | PXA v5.1.0 refuses `-sm tensor` for `muse-glimmer`; PXQ4 requant +51.5% pp / +18.7% tg, 17,326 MiB |

These ship as rules in `src/hwdb.rs` (`seed_hw_rules` / `recommended_model_defaults`), so every P100 owner gets them with no extra setup. That is the end goal for every contribution.

---

## 4. Profile format (`cobalt-tuning-profile/v1`)

`ctl profile` produces this for you. Don't write it by hand.

```json
{
  "schema": "cobalt-tuning-profile/v1",
  "created": "2026-12-18T16:00:00Z",
  "cobalt_server_version": "0.1.2",
  "contributor": "github-user",
  "agent": "claude-code | gemini-cli | codex | manual | …",
  "hardware_slug": "2x-tesla-p100-pcie-16gb",
  "hardware": { "os": "linux", "cpu_model": "…", "gpu_names": ["…"], "max_compute_cap": "6.0", "tier": "pascal_p100", "…": "…" },
  "engine": "pxa",
  "model": { "id": "Qwen4-35B-A3B-Q4_K_M", "file_name": "Qwen4-35B-A3B-Q4_K_M.gguf", "size_bytes": 21000000000, "lora_adapters": [] },
  "flags": { "ctx_size": 16384, "kv_cache_type": "q8", "kv_offload_ram": false, "n_gpu_layers": "999", "ngram_storage": "nvme", "threads": 14, "extra_args": ["-b","4096","-ub","4096","-ts","0.45,0.55"] },
  "results": { "median_pp_tok_s": 582.1, "median_tg_tok_s": 87.5, "vram_used_mib": 28100, "bench_params": { "prompt_tokens": 2048, "max_tokens": 64, "runs": 3, "effort": "off" }, "runs": [ … ] },
  "notes": "FA off −40%. -sm row slower than layer. -ub 8192 OOM at ctx 32k."
}
```

Location: `tuning/profiles/<hardware_slug>/<engine>/<model-slug>.json`. If a profile already exists for the same hardware, engine, and model, **update it only if your medians beat it by ≥ 3%**, and keep the old numbers in `notes`.

---

## 5. From profile to everyone's defaults (optional, recommended)

A profile on its own already lets people with matching hardware run `cobalt-server ctl apply-profile tuning/profiles/<hw>/<engine>/<model>.json --wait`.

To make it the **automatic default**, also:

1. Add a row to `seed_hw_rules()` in `src/hwdb.rs`: `(model_pattern, tier, engine, single_gpu, cpu_only, gpu_layers, extra_args, note)`. Put the measured numbers in `note`.
2. If your hardware has no `HardwareTier` yet, add one (with detection) in `src/hwdb.rs`. Don't change the behaviour of existing tiers.
3. Add or extend a unit test in `src/hwdb.rs` that asserts your rule is selected.
4. Run `cargo test`.

---

## 6. Pull request standard

**Branch name:** `tune/<hardware_slug>/<engine>/<model-slug>` (e.g. `tune/2x-tesla-p100-pcie-16gb/pxa/qwen4-35b-a3b-q4-k-m`)

**PR title:** `tune(<hardware_slug>): <engine> <model> pp <X>→<Y> tok/s, tg <A>→<B> tok/s`

**Files in the PR:**

- `tuning/profiles/<hardware_slug>/<engine>/<model>.json` (**required**)
- `tuning/sweeps/<hardware_slug>/<engine>/<model>-<YYYYMMDD>.jsonl`: the raw `sweep --out` log (**required**; include failed variants)
- `tuning/variants/<your-file>.txt`: any new variant files you used (optional)
- `src/hwdb.rs` rule + test (optional, see §5)

**PR body (copy this):**

```markdown
## Tuning contribution
- Hardware slug: `…`  (paste `cobalt-server ctl hw --compact`)
- Driver / CUDA / ROCm / Metal: `…`
- Engine + version/commit: `…`
- Model file: `…` (quant, size)
- Agent used: `…` (or "manual")

## Results (median of N runs, same bench params)
| Variant | pp tok/s | tg tok/s | VRAM MiB |
|---|---:|---:|---:|
| baseline (stock) | | | |
| winner | | | |

Bench params: `--prompt-tokens … --max-tokens … --runs … --effort off`

## What was tried
- Flag groups swept, in order:
- Variants that failed and why (OOM / unsupported / crash):
- Noise check: repeated? (yes/no)

## Quality check
- `ctl chat` output looks correct: yes/no (paste a short sample)

## Checklist
- [ ] Baseline recorded first, one flag group changed per sweep
- [ ] Profile generated by `ctl profile` (not hand-written)
- [ ] Raw sweep JSONL included (with failures)
- [ ] No weights, keys, hostnames, or personal paths committed
- [ ] `cargo test` passes (if `src/` was touched)
- [ ] Existing tiers' defaults unchanged (or justified above)
```

**How reviewers verify:** a maintainer or a second contributor with the same `hardware_slug` runs `ctl apply-profile … --wait` followed by `ctl bench` using the same params. The PR is accepted if the result is within ±5% of what the profile claims.

---

## 7. Copy-paste prompt for your agent

> You are tuning Cobalt Server on this machine. Follow `CONTRIBUTE.md` exactly. Use only `cobalt-server ctl …` and `cobalt-server --headless`. Do not reinstall drivers or engines. Fingerprint the hardware with `ctl hw`, load `<MODEL>`, record a baseline with `ctl bench`, then sweep flag groups in the order given in §3 using `ctl sweep --out`, one group at a time, carrying each winner forward. After each sweep, read the JSONL and run `ctl errors` to understand any failures. Verify quality with `ctl chat`. Stop when two groups in a row improve by less than 3%. Then run `ctl profile` and prepare a PR following §6, including the raw sweep logs. Restore the original flags if you did not find a winner.
