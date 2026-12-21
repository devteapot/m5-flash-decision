#!/usr/bin/env bash
# swarm.sh — compatibility wrapper (deprecated name, kept for wiring).
# The implementation lives in swarm_mon.py (height-aware compact rendering,
# owned by obs-dashboard). This wrapper preserves the existing
# start-dashboard.sh wiring (`bash tools/monitor/swarm.sh`) and any external
# references: it execs python3, so the process, signals (Ctrl-C/SIGTERM exit
# cleanly), refresh rate (15 s) and read-only behavior are unchanged.
# Usage: tools/monitor/swarm.sh [--once] [--refresh S] [--width C] [--height R]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "$SCRIPT_DIR/swarm_mon.py" "$@"
