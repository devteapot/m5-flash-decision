#!/usr/bin/env bash
# alerts.sh — compatibility wrapper (deprecated name, kept for wiring).
# The implementation lives in alerts_mon.py (height-aware compact rendering,
# owned by obs-dashboard). This wrapper preserves the existing
# start-dashboard.sh wiring (`bash tools/monitor/alerts.sh`) and any external
# references: it execs python3, so the process, signals (Ctrl-C/SIGTERM exit
# cleanly), refresh rate (10 s) and read-only behavior are unchanged.
# Usage: tools/monitor/alerts.sh [--once] [--refresh S] [--width C] [--height R]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/alerts_mon.py" "$@"
