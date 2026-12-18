# Cobalt Webchat Addon

Clean, always-on dark web chat UI for **Cobalt 0.1** (`:8084` by default).

## Dependencies
- **`whisper`** (`cobalt-addons/whisper`) — auto-installed and auto-started when Webchat starts to power live speech-to-text.

## Features
- **Automatic `:8080` LLM Binding**: Always streams directly from whatever LLM is currently loaded on Cobalt Server (`http://127.0.0.1:8080`), automatically following model switches without manual endpoint or model configuration.
- **Internet Search & Research API**: Built-in web search, SSRF-guarded page fetcher, and parallel multi-source research pipeline — usable directly from the WebChat UI (`🌐 Off` / `🌐 Search` / `🌐 Research` toggle in the composer) or programmatically via HTTP JSON endpoints.
- **Live Thinking Blocks**: Streams `reasoning_content` and `<think>…</think>` blocks in an auto-scrolling downward preview window, then hides the block automatically once finished so you see the clean final output.
- **Mid-Thinking Interjections**: Send a new chat message while the model is still thinking to interject (`User interjected mid-thought`) and steer the model before its final response.
- **Live Whisper Microphone**: Floating live speech box above the mic button transcribes 16kHz PCM audio in rolling chunks via the Whisper addon while you speak.
- **audio.cpp Voices (Default: Qwen3-TTS 0.6B)**: Select supported emulated voices and toggle the speaker button (muted/OFF by default). Clicking it lists the text being sent to TTS and reads it aloud once synthesized.
- **Server-Side Chats + Secure Wipe**: Chats are saved inside `~/.local/share/cobalt-server/addons/webchat/chats/`. Deleting a chat overwrites the file with random bytes + zeroes, fsyncs, truncates, renames, unlinks, and fsyncs the directory so it cannot be recovered.
- **Always-On Background Service**: Keeps running even if you close `cobalt-server`.
- **Automatic LAN Hostname (`http://chat.<hostname>.local`)**: On Linux, starting WebChat from a terminal (`cobalt-server -a webchat -start`) automatically configures Avahi mDNS (`chat.<hostname>.local`), a lightweight `systemd-socket-proxyd` port `80` → `:8084` proxy, and UFW LAN rules so any device on the same LAN can open `http://chat.<hostname>.local` directly.

## CLI Usage
```bash
cobalt-server -a webchat -install
cobalt-server -a webchat -start
cobalt-server -a webchat -status
cobalt-server -a webchat -stop
cobalt-server -a '*' -stop   # or: cobalt-server -a all -stop
```

## Internet Search & Research HTTP API
All endpoints are served directly by the WebChat addon (default `http(s)://127.0.0.1:8084`):

- **`POST /api/web/search`** — Search the web (DuckDuckGo HTML with automatic Wikipedia fallback):
  ```json
  { "query": "NVIDIA Tesla P100 specs", "max_results": 6 }
  ```
- **`POST /api/web/fetch`** — Fetch and extract clean plain text from a public HTTP/HTTPS URL (with SSRF protection blocking loopback/private/link-local hosts):
  ```json
  { "url": "https://example.com/article", "max_chars": 12000 }
  ```
- **`POST /api/web/research`** — Full research pipeline: searches the web, fetches the top `fetch_pages` pages in parallel, and returns structured `sources` plus a ready-to-inject `context_markdown` block:
  ```json
  { "query": "latest llama.cpp CUDA optimizations", "max_results": 6, "fetch_pages": 4, "max_chars_per_page": 5000 }
  ```
