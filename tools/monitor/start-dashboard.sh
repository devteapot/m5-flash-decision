#!/usr/bin/env bash
# start-dashboard.sh — create (or rebuild) the "m5-swarm-dashboard" Rex session
# for the m5-flash-decision research swarm.
#
# Idempotent: if the session already exists this script changes nothing and
# exits 0. Pass --rebuild to destroy the existing session and recreate it.
# Safe to run after a Rex server restart: it rebuilds the whole dashboard.
#
# Layout (session label: m5-swarm-dashboard):
#   window "monitors" (2x2 grid):
#     pool.sh   (top-left)     jobs.py (top-right, largest pane: 55% x 60%)
#     ledger.py (bottom-left)  swarm.sh (bottom-right)
#   window "alerts":
#     alerts.sh (top) + tail -f of the newest reviews/*-findings.md (bottom)
#
# Every monitor block runs a small wait-and-exec wrapper: while
# tools/monitor/<script> is missing the block prints
# "waiting for monitors: ..." and starts the script automatically (polling
# every 5s) as soon as the file appears. Blocks are created --keep-open so a
# crashed or exited monitor never closes its pane.
#
# Usage:
#   tools/monitor/start-dashboard.sh                # create; no-op if running
#   tools/monitor/start-dashboard.sh --rebuild      # destroy + recreate
#   tools/monitor/start-dashboard.sh --restart-pane LABEL
#       Close the pane labeled LABEL (pool|jobs|ledger|swarm|alerts|findings)
#       and recreate it in the same position with its monitor command — use
#       after a monitor script was fixed or replaced while its pane ran.
set -euo pipefail

ROOT="/home/carlid/dev/m5-flash-decision"
MON_DIR="$ROOT/tools/monitor"
LABEL="m5-swarm-dashboard"
REBUILD=0
RESTART_PANE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --rebuild) REBUILD=1 ;;
    --restart-pane)
      shift
      [ $# -gt 0 ] || { echo "error: --restart-pane needs a LABEL" >&2; exit 2; }
      RESTART_PANE="$1"
      ;;
    *) echo "error: unknown option '$1' (want --rebuild or --restart-pane LABEL)" >&2; exit 2 ;;
  esac
  shift
done

command -v rex >/dev/null 2>&1 || { echo "error: rex not found on PATH" >&2; exit 1; }
command -v jq  >/dev/null 2>&1 || { echo "error: jq not found on PATH" >&2; exit 1; }

# --- block commands ----------------------------------------------------------
# wait_exec RELPATH INTERP emits a shell command that waits for
# $MON_DIR/RELPATH (printing a placeholder line meanwhile) and then execs it.
wait_exec() {
  local rel="$1" interp="$2"
  cat <<EOF
cd '$ROOT' || exit 1
script='$MON_DIR/$rel'
if [ ! -f "\$script" ]; then
  echo "waiting for monitors: \$script not found yet (starts automatically when it appears)"
  while [ ! -f "\$script" ]; do sleep 5; done
  echo "--- \$script appeared; starting ---"
fi
exec $interp "\$script"
EOF
}

# findings_cmd emits a shell command that tails the newest reviews/*-findings.md,
# waiting while no findings file exists yet.
findings_cmd() {
  cat <<EOF
cd '$ROOT' || exit 1
while ! ls reviews/*-findings.md >/dev/null 2>&1; do
  echo "waiting for findings: no reviews/*-findings.md yet"
  sleep 5
done
f=\$(ls -t reviews/*-findings.md | head -1)
echo "=== following newest findings file: \$f ==="
exec tail -n 300 -f "\$f"
EOF
}

POOL_CMD=$(wait_exec pool.sh bash)
JOBS_CMD=$(wait_exec jobs.py python3)
LEDGER_CMD=$(wait_exec ledger.py python3)
SWARM_CMD=$(wait_exec swarm.sh bash)
ALERTS_CMD=$(wait_exec alerts.sh bash)
FINDINGS_CMD=$(findings_cmd)

# --- existing session? -------------------------------------------------------
existing=$(rex ls --json | jq -r --arg l "$LABEL" '.sessions[] | select(.label == $l) | .session_id' | head -1 || true)

# --- restart a single pane ---------------------------------------------------
if [ -n "$RESTART_PANE" ]; then
  [ -n "$existing" ] || { echo "error: session '$LABEL' does not exist — run $0 first" >&2; exit 1; }
  SESSION=$existing
  block_id_by_label() {
    rex block ls -s "$SESSION" --json | jq -r --arg l "$1" '.blocks[] | select(.label == $l) | .block_id' | head -1
  }
  BLOCK=$(block_id_by_label "$RESTART_PANE")
  [ -n "$BLOCK" ] || { echo "error: no block labeled '$RESTART_PANE' in '$LABEL'" >&2; exit 1; }
  # recipe: anchor pane, split direction, ratio = share for the NEW block.
  case "$RESTART_PANE" in
    pool)     anchor=ledger;   dir=above; ratio=50; cmd=$POOL_CMD ;;
    ledger)   anchor=pool;     dir=below; ratio=50; cmd=$LEDGER_CMD ;;
    jobs)     anchor=swarm;    dir=above; ratio=60; cmd=$JOBS_CMD ;;
    swarm)    anchor=jobs;     dir=below; ratio=40; cmd=$SWARM_CMD ;;
    alerts)   anchor=findings; dir=above; ratio=50; cmd=$ALERTS_CMD ;;
    findings) anchor=alerts;   dir=below; ratio=50; cmd=$FINDINGS_CMD ;;
    *) echo "error: unknown pane '$RESTART_PANE' (want pool|jobs|ledger|swarm|alerts|findings)" >&2; exit 2 ;;
  esac
  ANCHOR=$(block_id_by_label "$anchor")
  [ -n "$ANCHOR" ] || { echo "error: anchor pane '$anchor' not found" >&2; exit 1; }
  rex block close -s "$SESSION" "$BLOCK" >/dev/null
  rex split -s "$SESSION" -b "$ANCHOR" --split="$dir" --ratio "$ratio" --keep-open --focus=false --label "$RESTART_PANE" --json -- bash -c "$cmd" | jq -er '.block_ids[0]' >/dev/null
  echo "restarted pane '$RESTART_PANE' in session '$LABEL' ($SESSION)"
  exit 0
fi

# --- create or rebuild -------------------------------------------------------
if [ -n "$existing" ]; then
  if [ "$REBUILD" = 0 ]; then
    echo "session '$LABEL' already exists ($existing) — nothing to do."
    echo "attach: open Rex.app (connected to this server) and select '$LABEL',"
    echo "        or have an agent run: rex -C <client> do session.select session_id=$existing"
    echo "rebuild: $0 --rebuild"
    echo "restart one pane: $0 --restart-pane LABEL"
    exit 0
  fi
  echo "rebuilding: killing existing session $existing"
  rex kill "$existing" >/dev/null
fi

# --- session + window 1 "monitors": 2x2 grid ----------------------------------
# Create the session with no initial windows, then add every block with
# rex run/rex split. Blocks created that way carry no client ownership, whereas
# session.create's initial_windows blocks stay owned by the creating client —
# a dead CLI client would keep its pane at 80x24 and ignore the app's resizes.
SESSION=$(rex api call session.create "$(jq -n --arg l "$LABEL" '{label: $l}')" | jq -er '.session_id')
first=$(rex run -s "$SESSION" -c "$ROOT" --keep-open --focus=false --label pool --json -- bash -c "$POOL_CMD")
WIN_MON=$(printf '%s' "$first" | jq -er '.window_id')
POOL=$(printf '%s' "$first" | jq -er '.block_ids[0]')
rex window rename -s "$SESSION" "$WIN_MON" monitors >/dev/null

# right column gets 55% of the width; jobs keeps the top 60% of that column.
JOBS=$(rex split -s "$SESSION" -b "$POOL" --split=right --ratio 55 --keep-open --focus=false --label jobs --json -- bash -c "$JOBS_CMD" | jq -er '.block_ids[0]')
LEDGER=$(rex split -s "$SESSION" -b "$POOL" --split=below --ratio 50 --keep-open --focus=false --label ledger --json -- bash -c "$LEDGER_CMD" | jq -er '.block_ids[0]')
SWARM=$(rex split -s "$SESSION" -b "$JOBS" --split=below --ratio 40 --keep-open --focus=false --label swarm --json -- bash -c "$SWARM_CMD" | jq -er '.block_ids[0]')

# --- window 2 "alerts": alerts.sh above, newest findings tail below ----------
alerts_created=$(rex run -s "$SESSION" -c "$ROOT" --keep-open --focus=false --label alerts --json -- bash -c "$ALERTS_CMD")
WIN_ALERTS=$(printf '%s' "$alerts_created" | jq -er '.window_id')
ALERTS=$(printf '%s' "$alerts_created" | jq -er '.block_ids[0]')
rex window rename -s "$SESSION" "$WIN_ALERTS" alerts >/dev/null
FINDINGS=$(rex split -s "$SESSION" -b "$ALERTS" --split=below --ratio 50 --keep-open --focus=false --label findings --json -- bash -c "$FINDINGS_CMD" | jq -er '.block_ids[0]')

# --- finish ------------------------------------------------------------------
# Make "monitors" the active window, then warn if any block is still owned by
# a client (an owned pane ignores resize requests from other clients).
rex focus -s "$SESSION" "$WIN_MON" >/dev/null
owned=$(rex api call session.view "$(jq -n --arg s "$SESSION" '{session_id: $s}')" | jq -r '.. | .owner? // empty' | sort -u | tr '\n' ' ')
if [ -n "$owned" ]; then
  echo "warning: block(s) owned by client(s): $owned— those panes may not resize for the attaching app" >&2
fi

echo "created session '$LABEL' ($SESSION)"
echo "  window monitors ($WIN_MON): pool=$POOL jobs=$JOBS ledger=$LEDGER swarm=$SWARM"
echo "  window alerts   ($WIN_ALERTS): alerts=$ALERTS findings=$FINDINGS"
echo "attach: open Rex.app on your device (connected to this server) and select '$LABEL'."
echo "verify: rex capture -s '$LABEL' -b jobs --trim | head -20"

# Non-fatal convenience checks.
if rex actions 2>/dev/null | grep -q '^m5_status'; then
  echo -n "status action: "
  rex do m5_status 2>/dev/null || true
else
  echo "note: init.lua action 'm5_status' not loaded (see docs/observability.md)" >&2
fi
