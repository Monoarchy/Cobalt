#!/usr/bin/env bash
# Install the Cobalt PEMS v1 addon files into ~/cobalt-server/addons/pems/
# and initialize the default per-NPC memory directory.
# Usage: ./install-pems.sh [COBALT_SERVER_DIR]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COBALT_HOME="${1:-${COBALT_SERVER_DIR:-$HOME/cobalt-server}}"
ADDON_DEST="$COBALT_HOME/addons/pems"
DATA_DEST="$COBALT_HOME/pems"
NPC_DEST="$DATA_DEST/npcs"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required to run pems_bridge.py" >&2
  exit 1
fi

mkdir -p "$ADDON_DEST" "$NPC_DEST"

for asset in \
  addon.json \
  pems_bridge.py \
  install-pems.sh \
  pems_v1_output.schema.json \
  pems_v1_output.gbnf \
  system_prompt_tier0.txt \
  README.md; do
  if [ -f "$SCRIPT_DIR/$asset" ]; then
    cp -f "$SCRIPT_DIR/$asset" "$ADDON_DEST/$asset"
  fi
done

chmod 755 "$ADDON_DEST/pems_bridge.py" "$ADDON_DEST/install-pems.sh"

echo "Installed PEMS v1 addon into: $ADDON_DEST"
echo "Initialized NPC memory dir:   $NPC_DEST"
echo
echo "Start manually:"
echo "  python3 $ADDON_DEST/pems_bridge.py --host 0.0.0.0 --port 8087 --llm-url http://127.0.0.1:8080/v1"
echo
echo "Or via Cobalt CLI:"
echo "  cobalt-server -a pems -start"
echo "  cobalt-server -a pems -status"
echo "  cobalt-server -a pems -stop"
