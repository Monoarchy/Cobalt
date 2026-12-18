#!/usr/bin/env bash
# Sync Skyrim voice reference WAVs from a Cobalt CHIM addon into CHIM/HerikaServer.
# Usage: ./install-chim.sh [COBALT_CHIM_BASE_URL] [TARGET_VOICES_DIR]
set -euo pipefail

BASE="${1:-http://debian.local:8086}"
TARGET="${2:-/var/www/html/HerikaServer/data/voices}"
BASE="${BASE%/}"

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required" >&2
  exit 1
fi

mkdir -p "$TARGET"
chmod 755 "$TARGET" 2>/dev/null || true

echo "Fetching voice list from $BASE/chim/voices.txt ..."
mapfile -t NAMES < <(curl -fsS "$BASE/chim/voices.txt" | sed '/^[[:space:]]*$/d')

if [ "${#NAMES[@]}" -eq 0 ]; then
  echo "No voices listed by $BASE" >&2
  exit 1
fi

COUNT=0
for name in "${NAMES[@]}"; do
  case "$name" in
    *.wav|*.WAV) ;;
    *) name="${name}.wav" ;;
  esac
  tmp="$TARGET/.${name}.tmp"
  if curl -fsS "$BASE/chim/voices/$name" -o "$tmp"; then
    mv -f "$tmp" "$TARGET/$name"
    chmod 644 "$TARGET/$name" 2>/dev/null || true
    COUNT=$((COUNT + 1))
  else
    rm -f "$tmp"
    echo "WARNING: failed to download $name" >&2
  fi
done

echo "Installed $COUNT voice files into $TARGET"
echo
echo "CHIM conf.php (use the LAN IP if CHIM is in Docker):"
echo "  \$TTSFUNCTION=\"pockettts\";"
echo "  \$TTS[\"POCKETTTS\"][\"endpoint\"]='$BASE/v1/audio/speech';"
echo "  \$TTS[\"POCKETTTS\"][\"api_format\"]='audio_cpp';"
echo "  \$TTS[\"POCKETTTS\"][\"model\"]='pocket-tts';"
echo "  \$TTS[\"POCKETTTS\"][\"language\"]='en';"
echo "  \$TTS[\"POCKETTTS\"][\"voiceid\"]='TheNarrator';"
echo "  \$TTS[\"POCKETTTS\"][\"voicelogic\"]='voicetype';"
