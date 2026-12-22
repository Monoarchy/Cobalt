# Pinecone Embodied Mind Bridge Addon (`pems`)

Always-on **PEMS v1** (Pinecone Embodied Mind Schema) System-2 bridge for **Cobalt 0.1** on port **8087** (`0.0.0.0:8087` by default). Zero third-party Python dependencies (pure Python 3 standard library).

It bridges fast local System-1 policies running inside **Pinecone Engine** (`10–60 Hz` over newline-delimited JSON TCP) with a shared System-2 LLM served by **Cobalt** (`/v1/chat/completions`, `cache_prompt: true`, strict `json_schema`).

## Features

- **18 canonical intents** (`noop` .. `control_macro`) packed into Pinecone's `(goal_id, params[0..7])` wire contract.
- **5-tier KV-cache-friendly prompt** with compact hybrid KV + **TOON** encoding and quantized egocentric polar coordinates (`4.5m@FR+0m`).
- **Hysteresis-gated P0 / P1 / P2 interrupt scheduler** with per-NPC cooldowns (damage/HP drop, speech/stuck/novelty, TTL expiry).
- **Causal World Ledger** tracking cross-episode threat scores, confidence, attack cues, and discovered affordances.
- **Per-NPC persistent Markdown memory** (`SOUL.md`, `WORKING.md`, `THREATS.md`, `SOCIAL.md`, `EPISODIC.md`, `archive/`) with strict slug validation, inline `mem_ops`, bounded rollover, and idle dreaming (`POST /api/dream/:id`).
- **TraceLogger v2 JSONL** output ready for SFT, DPO, and GRPO training.
- **Pure Python 3 stdlib** (`pems_bridge.py`).

## CLI Usage

```bash
cobalt-server -a pems -install
cobalt-server -a pems -start
cobalt-server -a pems -status
cobalt-server -a pems -stop
```

Or run directly:

```bash
./install-pems.sh
python3 ~/cobalt-server/addons/pems/pems_bridge.py \
  --host 0.0.0.0 \
  --port 8087 \
  --llm-url http://127.0.0.1:8080/v1 \
  --model "" \
  --npc-dir ~/cobalt-server/pems/npcs \
  --trace-path ~/cobalt-server/pems/traces.jsonl
```

Pass `--pinecone-addr 127.0.0.1:7777` to auto-connect on startup, or connect dynamically via `POST /api/connect`.

## HTTP Endpoints (default port `8087`)

| Method & Path | Purpose |
|---|---|
| `GET /health` | Liveness probe (`ok`, `schema`, `connected`, `port`) |
| `GET /api/status` | Runtime stats (connection state, ticks, decisions, errors, counts, uptime) |
| `POST /api/connect` | Connect background TCP client to a Pinecone game (`{"addr":"host:port"}`) |
| `POST /api/disconnect` | Disconnect the active Pinecone TCP client |
| `GET /api/npcs` | List NPC memory folders |
| `GET /api/npcs/:id/:file` | Read `SOUL`, `WORKING`, `THREATS`, `SOCIAL`, or `EPISODIC` |
| `PUT /api/npcs/:id/:file` | Write `SOUL`, `WORKING`, `THREATS`, `SOCIAL`, or `EPISODIC` (JSON `{"content":"..."}` or plain text) |
| `GET /api/threats` | Dump the `CausalWorldLedger` (threats and affordances) |
| `POST /api/dream/:id` | Archive older `EPISODIC.md` entries into `archive/rollover.md` (`{"keep_recent":10}`) |
| `GET /api/traces` | Read recent JSONL trace records (`?limit=50&npc_id=...`) |

## Connecting Pinecone Engine

1. Start a Pinecone game with the AI TCP bridge enabled (e.g. `pinecone-script ai-serve <game>` listening on `127.0.0.1:7777`) and opt agents in with `ai.profile(slot, "pems_v1")`.
2. Point the PEMS addon at the game:

```bash
curl -sS -X POST http://127.0.0.1:8087/api/connect \
  -H 'Content-Type: application/json' \
  -d '{"addr":"127.0.0.1:7777","game_name":"survival_valley"}'
```

3. Seed an NPC persona:

```bash
curl -sS -X PUT http://127.0.0.1:8087/api/npcs/scout_aria/SOUL \
  -H 'Content-Type: application/json' \
  -d '{"content":"# Aria\nCautious frontier scout. Short, crisp callouts."}'
```

4. Check status, learned threats, and traces:

```bash
curl -s http://127.0.0.1:8087/api/status
curl -s http://127.0.0.1:8087/api/threats
curl -s 'http://127.0.0.1:8087/api/traces?limit=10'
```

If UFW is enabled on the Cobalt host, allow port `8087`:

```bash
sudo ufw allow 8087/tcp
```

## Included Assets

- `addon.json` — Cobalt addon manifest (`cobalt-addon/v1`, default port `8087`)
- `pems_bridge.py` — Self-contained stdlib-only HTTP + TCP PEMS v1 bridge
- `install-pems.sh` — Installs assets to `~/cobalt-server/addons/pems/` and creates `~/cobalt-server/pems/npcs/`
- `pems_v1_output.schema.json` — Strict JSON Schema for Cobalt `/v1/chat/completions`
- `pems_v1_output.gbnf` — Equivalent GBNF grammar for `llama.cpp`
- `system_prompt_tier0.txt` — Immutable Tier-0 system prompt shared across all games and NPCs
