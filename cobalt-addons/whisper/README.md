# Whisper Always-On STT Addon (`whisper`)

Runs `whisper.cpp` (`whisper-server`) as an always-on background service on port **8081** (`0.0.0.0:8081`) so any local app or device on your LAN can hit it for speech-to-text at any time — even when the Cobalt Server WebApp/TUI is closed.

## CLI Usage

```bash
# Install addon metadata from GitHub
cobalt-server -a whisper -install

# Start the always-on background STT service on :8081
cobalt-server -a whisper -start

# Check status, PID, model, and LAN URL
cobalt-server -a whisper -status

# Stop the background service
cobalt-server -a whisper -stop
```

## Endpoints (port `8081`)

- `POST http://<host>:8081/v1/audio/transcriptions` (OpenAI-compatible multipart upload)
- `POST http://<host>:8081/inference` (native `whisper.cpp` multipart upload)
- `GET  http://<host>:8081/health`

## Configuration

Configure the model, quant, language, threads, beam size, GPU acceleration, Flash Attention, and other STT settings directly in the **Addons** section of the Cobalt Server WebApp, or edit `~/.config/cobalt-server/addons/whisper.toml`.
