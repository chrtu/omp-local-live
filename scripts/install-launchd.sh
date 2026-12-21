#!/bin/sh
# Installs and loads the socket-activated launchd agent: launchd listens on 127.0.0.1 at server.port from the
# config and starts the bridge on the first live call; the bridge exits again after 60 idle seconds. Stop a manually
# started bridge first.
set -eu
PROJECT=$(cd "$(dirname "$0")/.." && pwd)
VENV_BIN="$PROJECT/.venv/bin"
PLIST="$HOME/Library/LaunchAgents/dev.omp-local-live.plist"
[ -x "$VENV_BIN/omp-local-live" ] || { echo "no $VENV_BIN/omp-local-live; run uv sync first" >&2; exit 1; }
ENDPOINT=$("$VENV_BIN/omp-local-live" endpoint --launchd)
mkdir -p "$PROJECT/logs" "$HOME/Library/LaunchAgents"
chmod 700 "$PROJECT/logs"
touch "$PROJECT/logs/bridge.log"
chmod 600 "$PROJECT/logs/bridge.log"
TMP=$(mktemp "$PLIST.XXXXXX")
trap 'rm -f "$TMP"' EXIT
"$VENV_BIN/python" "$PROJECT/scripts/render_launchd.py" "$PROJECT" "$ENDPOINT" > "$TMP"
plutil -lint "$TMP"
chmod 644 "$TMP"
mv -f "$TMP" "$PLIST"
launchctl bootout "gui/$(id -u)/dev.omp-local-live" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "loaded $PLIST; live.endpoint is $ENDPOINT"
