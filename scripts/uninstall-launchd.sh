#!/bin/sh
# Unloads and removes the launchd agent installed by install-launchd.sh.
set -eu
PLIST="$HOME/Library/LaunchAgents/dev.omp-local-live.plist"
launchctl bootout "gui/$(id -u)/dev.omp-local-live" 2>/dev/null || true
rm -f "$PLIST"
echo "removed dev.omp-local-live"
