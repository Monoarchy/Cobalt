# AGENTS.md — Cobalt Server Contributor & AI Agent Guide

This guide explains how an AI coding agent can add new **inference engines**, wire new **model architectures** (thinking/effort, looped/recurrent, engram/ngram, LoRA), **measure and calibrate VRAM/RAM/context budgets**, and verify end-to-end compatibility with **Cobalt Agent** (`Monoarchy/cobalt-agent`).

---

## Building From Source

**If the user is requesting to build Cobalt themselves on their own computer, use the root build script (`../build.sh`, e.g. `./build.sh` or `./build.sh --server`).**

## Controlling a Running Server (Headless / Agent Bridge)

Agents can drive Cobalt Server without any UI: start it with `cobalt-server --headless [--foreground] [--json]`, then use `cobalt-server ctl <status|models|load|stop|get-config|set-flags|logs|errors|watch|chat|bench|sweep|hw|profile|apply-profile>` (JSON on stdout, non-zero exit on failure). See [CONTRIBUTE.md](CONTRIBUTE.md) for the full command reference and the standardized flag-tuning + pull-request protocol.

## Architecture Overview

| File | Responsibility |
| :--- | :--- |
| `src/config.rs` | `EngineKind`, `SavedModelConfig`, `CobaltServerConfig`, model capability helpers (`is_qwen4_model`, `is_inkling2_model`, `supported_efforts_for_model`, `normalize_effort_for_model`, `supports_looping`, `supported_loops_for_model`, `discover_lora_adapters`). |
| `src/models.rs` | Model discovery across `models_dir`, `extra_model_dirs`, `BOTH/`, and `Models/` (single `.gguf`, split shards `*-00001-of-*.gguf`, and ngram/engram folder models). |
| `src/engines.rs` | Engine binary detection (`detect_engines`) and `EngineSupervisor::start_model` (builds CLI flags, env vars, `--override-kv`, `--loop-depth`, `--lora`, manages stdout/stderr ring buffer, polls `/health`). |
| `src/memdb.rs` | SQLite memory profile database (`~/.local/share/cobalt-server/memory_profiles.db`): stores measured VRAM/RAM per model + KV MiB per 1K tokens, estimates fit, and auto-recalibrates `ctx_size` (`recalibrate_ctx_for_budget`). |
| `src/proxy.rs` | Axum HTTP server (`0.0.0.0:8080`): OpenAI proxy (`/v1/models`, `/v1/chat/completions`, `/v1/completions`), Cobalt control API (`/api/v1/cobalt/status`, `/models`, `/modelconfig`, `/switch`, `/stop`, `/logs`), effort normalization, and custom chat adapters. |
| `src/inkling2.rs` | Custom prompt renderer & streaming parser for non-OpenAI-template architectures (example: Inkling 2 `<|message_*|>` tokens & continuous `Thinking effort level: 0..0.99`). |
| `src/tui.rs` | Ratatui terminal UI: Setup wizard, Dashboard, Launch Popup (`LoRA Adapters`, `Back`, `Run`), Context/VRAM slider, Model Config modal, Hardware Monitor, and live Engine Logs. |
| `src/monitor.rs` | Live host RAM and NVIDIA GPU VRAM/temp/power polling (`nvidia-smi` / `/proc/meminfo`). |

---

## 1. Adding a New Inference Engine

1. **Register the enum variant** in `src/config.rs`:
   - Add a variant to `EngineKind` (`as_str`, `display_name`, `short_name`, `all`, `from_str_loose`).
   - Add its default model directory in `default_models_dir_for_engine`.
2. **Detect the binary** in `src/engines.rs`:
   - In `detect_engines()`, search standard install paths (`$PATH`, `~/.local/bin`, `/usr/local/bin`, custom directories) and report `DetectedEngine { kind, installed, binary_path, ... }`.
3. **Wire launch flags** in `src/engines.rs` (`EngineSupervisor::start_model`):
   - Bind backend to `127.0.0.1:18080` (or `self.backend_port`).
   - Pass `-m <model_file>`, `--alias <model_id>`, `-c <ctx_size>`, `-t <threads>`, `-ngl <n_gpu_layers>`, `--jinja` (if supported), `--no-kv-offload` when `model.kv_offload_ram` is true.
   - Pass `--lora <path>` for each existing path in `model.lora_adapters`.
   - Pass loop overrides (`--override-kv` or engine-specific loop flag) when `model.loop_count` is set.
   - Ensure the engine exposes `/health` (or adapt `wait_for_healthy`) and OpenAI `/v1/chat/completions` + `/v1/completions`.
4. **Verify TUI & API**:
   - `src/tui.rs` automatically lists engines from `detect_engines()`.
   - Confirm `POST /api/v1/cobalt/switch` and `cobalt-server serve --model <id>` start and pass `/health`.

---

## 2. Adding a New Model Architecture (Thinking, Looping, Custom Templates)

### Step A — Inspect the GGUF Metadata & Chat Template
Before wiring a new model, inspect its GGUF header (or live `GET http://127.0.0.1:18080/props` once loaded):
- Check `general.architecture` (e.g. `qwen4exp`, `inkling2_loop`, `llama`, `deepseek2`).
- Check **loop metadata** keys (e.g. `<arch>.loop.count`, `<arch>.loop.start`, `<arch>.loop.end`, `<arch>.loop.varying`).
- Check the embedded **Jinja `chat_template`** for:
  - Supported `reasoning_effort` values (e.g. Qwen4 strictly allows `('xhigh', 'high', 'low', 'off')` and raises an exception on anything else).
  - Reasoning tags (`<think>...</think>` vs custom tokens) and whether `enable_thinking` / `preserve_thinking` kwargs exist.
  - Tool-call format and grammar triggers.

### Step B — Wire Capabilities in `src/config.rs` & `src/proxy.rs`
1. **Thinking / Effort support:**
   - Add an arch matcher (like `is_qwen4_model` / `is_inkling2_model`) in `src/config.rs`.
   - Add its exact valid stops to `supported_efforts_for_model(model_id)`.
   - Map aliases cleanly in `normalize_effort_for_model(model_id, effort)` so a client sending `none`/`medium`/`max` never triggers a Jinja template exception.
   - In `src/proxy.rs::handle_chat_completions`, forward normalized `reasoning_effort` to both top-level `body["reasoning_effort"]` and `body["chat_template_kwargs"]["reasoning_effort"]` (or pass into a custom renderer like `src/inkling2.rs` if the model doesn't use Jinja).
2. **Looped / Recurrent support:**
   - Return `true` from `supports_looping(model_id)`, set `default_loop_count_for_model(model_id)` and `supported_loops_for_model(model_id)` in `src/config.rs`.
   - In `src/engines.rs::start_model`, pass the appropriate load-time flag when `model.loop_count` is `Some(n)`:
     - GGUF KV override: `--override-kv <arch>.loop.count=int:{n}`
     - Or engine flag: `--loop-depth {n}`
   - Verify `/api/v1/cobalt/status` and `/v1/models` return `supports_looping`, `loop_count`, and `supported_loops`.

### Step C — Wire into Cobalt Agent (`Monoarchy/cobalt-agent`)
To make `/effort` and `/loops` match the new model in Cobalt Agent:
- **Effort stops:** update `default_levels_for_model()` in `crates/opencode-tui/src/components/dialogs/effort_select.rs`.
- **Loop detection:** update `supports_looping()` and `default_loops_for_model()` in `crates/opencode-tui/src/components/dialogs/loops_select.rs`.
- **Provider forwarding:** verify `openai_reasoning_effort()` in `crates/opencode-provider/src/openai.rs` matches the model name so `reasoning_effort` is included in outgoing `/v1/chat/completions` payloads.

---

## 3. Measuring & Calibrating Memory, Context, and Speed

Cobalt Server's SQLite memory profiler (`src/memdb.rs`) uses a linear model per model ID:

```text
total_vram_mib(ctx) ≈ weights_vram_mib + (kv_mib_per_1k * (ctx / 1024)) + compute_overhead_mib
```

### How to Measure a New Model
1. **Baseline VRAM/RAM:** record idle GPU VRAM (`nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`) and host RAM (`/proc/meminfo`).
2. **Test at two context sizes** (e.g. `-c 8192` and `-c 65536`, plus max target like `262144` or `524288`):
   - Launch via `cobalt-server serve --model <id>` or `POST /api/v1/cobalt/modelconfig` with `ctx_size` and `reload: true`.
   - Wait for `GET http://127.0.0.1:8080/health` → `200 OK`.
   - Measure total GPU VRAM used across all GPUs and host RSS of the engine process.
   - Compute `kv_mib_per_1k = (vram_at_ctx2 - vram_at_ctx1) / ((ctx2 - ctx1) / 1024.0)`.
   - Note: `src/engines.rs` automatically records a measured `ModelMemoryProfile` into `memory_profiles.db` after every successful load; verify it in SQLite (`~/.local/share/cobalt-server/memory_profiles.db`).
3. **Check KV offload & engram/ngram behavior:**
   - If the model has per-layer token embeddings (`per_layer_token_embd.weight`), verify NVMe streaming (`PXA_PLE_DIRECT=1`, `-ot per_layer_token_embd\.weight=CPU`) keeps host RAM and VRAM within budget.
   - If VRAM exceeds `target_vram_mib`, verify `recalibrate_ctx_for_budget` scales `ctx_size` cleanly or enables `--no-kv-offload` when `target_ram_offload_mib > 0`.

### End-to-End Verification Checklist
Run these checks against `http://127.0.0.1:8080` after wiring a model or engine:

1. **Health & metadata:**
   ```bash
   curl -s http://127.0.0.1:8080/health
   curl -s http://127.0.0.1:8080/api/v1/cobalt/status | jq '{model: .backend.model_id, efforts: .supported_efforts, loops: .supported_loops}'
   ```
2. **Streaming thinking (`reasoning_content`) & effort levels:**
   ```bash
   curl -sN http://127.0.0.1:8080/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"<model_id>","messages":[{"role":"user","content":"2+2=?"}],"stream":true,"max_tokens":32,"reasoning_effort":"low"}'
   ```
   - Verify SSE chunks emit `delta.reasoning_content` for thinking tokens and `delta.content` for final output.
   - Verify `"reasoning_effort":"off"` skips thinking cleanly (and inspect `http://127.0.0.1:18080/slots` prompt header to confirm template rendering).
3. **Token throughput (prompt eval & decode eval):**
   - Check `GET http://127.0.0.1:8080/api/v1/cobalt/logs` for `slot print_timing` (`prompt eval time` and `eval time` tok/s, plus `draft acceptance rate` if MTP/speculative decoding is active).
4. **Loop override (if looped):**
   - Test `POST /api/v1/cobalt/modelconfig` with `{"id":"<model_id>","loop_count":2,"reload":true}` and confirm `/health` returns `200` and `ps aux` shows `--override-kv <arch>.loop.count=int:2` (or `--loop-depth 2`).
5. **LoRA adapters:**
   - Drop a `.gguf` LoRA into `~/cobalt-server/lora-adapters/`, select it in the TUI Launch Popup, and confirm `--lora <path>` is passed to the engine.
6. **Build & install:**
   ```bash
   cargo build --release
   install -m 755 target/release/cobalt-server ~/.local/bin/cobalt-server
   ```
