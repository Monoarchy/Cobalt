<h1 align="center">COBALT 0.1 — ADDONS</h1>

Optional addons for **Cobalt 0.1** (`Monoarchy/Cobalt`). Addons live in their own folders, can declare dependencies on other addons, and stay running in the background even after closing `cobalt-server`.

## Available Addons

| Folder / ID | Dependencies | Description | Start / Stop |
|---|---|---|---|
| [`whisper/`](whisper) | — | Always-on `whisper.cpp` STT background service on port `:8081` for local & LAN devices | `cobalt-server -a whisper -start` / `-stop` |
| [`webchat/`](webchat) | `whisper` | Always-on dark Webchat UI on port `:8084` with streaming thinking, mid-thought interjection, live Whisper mic, `audio.cpp` Qwen3-TTS 0.6B voices, and securely wiped server-side chats | `cobalt-server -a webchat -start` / `-stop` |
| [`chim/`](chim) | — | Always-on CHIM/HerikaServer-compatible `audio.cpp` TTS gateway on port `:8086` with cross-host `voice_ref` rewriting and Skyrim voice sync | `cobalt-server -a chim -start` / `-stop` |
| [`pems/`](pems) | — | Always-on PEMS v1 System-2 bridge on port `:8087` connecting Pinecone Engine games over TCP to Cobalt `/v1/chat/completions` with TOON encoding, causal threat ledger, per-NPC Markdown memory, and JSONL traces | `cobalt-server -a pems -start` / `-stop` |

Stop all running addons at once: `cobalt-server -a '*' -stop` (or `cobalt-server -a all -stop`).

---

Licensed under the [MIT License](LICENSE).
