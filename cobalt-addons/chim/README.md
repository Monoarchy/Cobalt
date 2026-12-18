# CHIM (HerikaServer) TTS Addon (`chim`)

Runs a dedicated `audio.cpp` PocketTTS server on port **8086** (`0.0.0.0:8086`) for **CHIM / HerikaServer** over the LAN — independent of the WebApp/TUI. It accepts CHIM's `tts-pockettts.php` audio.cpp payloads and fixes the cross-host issues automatically:

- Accepts CHIM's `"model": "pocket-tts"` (or the active model id) and always maps it to the running Cobalt audio.cpp model.
- Rewrites CHIM `voice_ref` paths such as `/var/www/html/HerikaServer/data/voices/malenord.wav` to Cobalt's local `~/cobalt-server/voices/malenord.wav` (case-insensitive), so CHIM and Cobalt do **not** need identical filesystem paths.
- Maps CHIM's `TheNarrator.wav` to Cobalt's `en_man.wav` narrator clip when missing.
- Falls back to the configured default voice if a referenced voice does not exist instead of returning 400/500.
- Serves the voices for CHIM hosts: `GET /chim/voices.txt`, `GET /chim/voices/<name>.wav`, and an installer script at `GET /chim/install-chim.sh`.

## CLI Usage

```bash
cobalt-server -a chim -install
cobalt-server -a chim -start
cobalt-server -a chim -status
cobalt-server -a chim -stop
cobalt-server -a '*' -stop   # stop all background addons
```

## Endpoints (port `8086`)

- `POST http://<lan-ip>:8086/v1/audio/speech` (CHIM PocketTTS audio.cpp protocol)
- `POST http://<lan-ip>:8086/tts` (alias)
- `GET  http://<lan-ip>:8086/v1/models`
- `GET  http://<lan-ip>:8086/v1/audio/voices`
- `GET  http://<lan-ip>:8086/health`
- `GET  http://<lan-ip>:8086/chim/voices.txt`
- `GET  http://<lan-ip>:8086/chim/voices/<name>.wav`
- `GET  http://<lan-ip>:8086/chim/install-chim.sh`

## CHIM `HerikaServer/conf/conf.php`

Point CHIM at this LAN box (use the numeric LAN IP, e.g. `192.168.12.67`, if CHIM runs inside Docker where mDNS may not resolve):

```php
$TTSFUNCTION="pockettts";

$TTS["POCKETTTS"]["endpoint"]='http://192.168.12.67:8086/v1/audio/speech';
$TTS["POCKETTTS"]["api_format"]='audio_cpp';
$TTS["POCKETTTS"]["model"]='pocket-tts';       // or PocketTTS-English
$TTS["POCKETTTS"]["language"]='en';
$TTS["POCKETTTS"]["voiceid"]='TheNarrator';    // fallback voice
$TTS["POCKETTTS"]["voicelogic"]='voicetype';   // uses <voicetype>.wav (malenord, femalenord, ...)
```

Keep `/v1/audio/speech` in the endpoint URL so CHIM's `tts-pockettts.php` uses the audio.cpp OpenAI-compatible protocol.

If UFW is enabled on the Cobalt host, allow CHIM's LAN port once:

```bash
sudo ufw allow 8086/tcp
```

## Sync voices to the CHIM host

CHIM looks for `<voicetype>.wav` in its own `HerikaServer/data/voices/`. On the CHIM host/container run:

```bash
curl -fsS http://192.168.12.67:8086/chim/install-chim.sh | bash -s -- http://192.168.12.67:8086 /var/www/html/HerikaServer/data/voices
```

Or download the script and run it with those two arguments. It downloads `TheNarrator.wav` plus all 134 Skyrim voice types from this addon. If CHIM is a Docker container, download into a host folder and `docker cp` it into `dwemerdistro-linux:/var/www/html/HerikaServer/data/voices/`.

## Verify manually

```bash
curl -s http://192.168.12.67:8086/v1/models

curl -sS -X POST http://192.168.12.67:8086/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -H 'Accept: audio/wav' \
  -d '{"model":"pocket-tts","input":"The streets of Whiterun are quiet tonight.","language":"en","voice_ref":"/var/www/html/HerikaServer/data/voices/malenord.wav"}' \
  -o /tmp/test_malenord.wav
file /tmp/test_malenord.wav
```

Expected: HTTP 200 RIFF/WAVE audio.

## Configuration

Edit `~/.config/cobalt-server/addons/chim.toml`, the Cobalt WebApp **Addons → CHIM** panel, or save from the CLI. Settings: `host`, `port`, `tts_model`, `tts_voice`, `language`, `threads`, `gpu_device`.
