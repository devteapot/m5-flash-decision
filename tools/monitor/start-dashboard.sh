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
#   window "experiments":  training.py (full window) — live training curves
#   window "topology":     topology.py (full window) — swarm topology map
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
#   tools/monitor/start-dashboard.sh --update       # add only MISSING new
#       windows/panes to the existing session (experiments + topology);
#       preserves the session ID and all current panes; safe to re-run;
#       never kills or rebuilds anything
#   tools/monitor/start-dashboard.sh --restart-pane LABEL
#       Close the pane labeled LABEL
#       (pool|jobs|ledger|swarm|alerts|findings|training|topology) and
#       recreate it in the same position with its monitor command — use
#       after a monitor script was fixed or replaced while its pane ran.
#       Preserves the old terminal columns/rows/cell geometry and clears the
#       replacement monitor's one-time startup frame (not the findings backlog).
set -euo pipefail

ROOT="/home/carlid/dev/m5-flash-decision"
MON_DIR="$ROOT/tools/monitor"
LABEL="m5-swarm-dashboard"
REBUILD=0
UPDATE=0
RESTART_PANE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --rebuild) REBUILD=1 ;;
    --update) UPDATE=1 ;;
    --restart-pane)
      shift
      [ $# -gt 0 ] || { echo "error: --restart-pane needs a LABEL" >&2; exit 2; }
      RESTART_PANE="$1"
      ;;
    *) echo "error: unknown option '$1' (want --rebuild, --update, or --restart-pane LABEL)" >&2; exit 2 ;;
  esac
  shift
done

if [ "$UPDATE" = 1 ] && [ "$REBUILD" = 1 ]; then
  echo "error: --update and --rebuild are mutually exclusive" >&2; exit 2
fi
if [ -n "$RESTART_PANE" ] && { [ "$UPDATE" = 1 ] || [ "$REBUILD" = 1 ]; }; then
  echo "error: --restart-pane cannot be combined with --update or --rebuild" >&2; exit 2
fi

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
TRAINING_CMD=$(wait_exec training.py python3)
TOPOLOGY_CMD=$(wait_exec topology.py python3)

# --- existing session? -------------------------------------------------------
existing=$(rex ls --json | jq -r --arg l "$LABEL" '.sessions[] | select(.label == $l) | .session_id' | head -1 || true)

# Lookup helpers (take the session ID as $1 so they work in every branch).
block_id_by_label() {
  rex block ls -s "$1" --json | jq -r --arg l "$2" '.blocks[] | select(.label == $l) | .block_id' | head -1
}
window_id_by_label() {
  rex window ls -s "$1" --json | jq -r --arg l "$2" '.windows[] | select(.label == $l) | .window_id' | head -1
}

# --- update an existing session: add only missing new windows/panes ----------
# Idempotent and non-destructive: the session ID and every current pane are
# preserved; nothing is killed or rebuilt. Safe to run repeatedly.
if [ "$UPDATE" = 1 ]; then
  [ -n "$existing" ] || { echo "error: session '$LABEL' does not exist — run $0 first" >&2; exit 1; }
  SESSION=$existing
  added=0
  # add_window WINNAME BLOCKLABEL CMD
  add_window() {
    local winname="$1" blocklabel="$2" cmd="$3" win anchor created
    if [ -n "$(block_id_by_label "$SESSION" "$blocklabel")" ]; then
      echo "  pane '$blocklabel' already present — skipping"
      return 0
    fi
    win=$(window_id_by_label "$SESSION" "$winname")
    if [ -z "$win" ]; then
      # Normal case: create the window + its full-window pane in one step.
      created=$(rex run -s "$SESSION" -c "$ROOT" --keep-open --focus=false --label "$blocklabel" --json -- bash -c "$cmd")
      win=$(printf '%s' "$created" | jq -er '.window_id')
      rex window rename -s "$SESSION" "$win" "$winname" >/dev/null
      echo "  added window '$winname' with pane '$blocklabel' ($win)"
      added=$((added + 1))
      return 0
    fi
    # Degraded case: window exists but the pane is missing — anchor on an
    # existing block in that window (the pane then shares the window).
    anchor=$(rex block ls -s "$SESSION" -w "$win" --json | jq -r '.blocks[0].block_id // empty')
    if [ -z "$anchor" ]; then
      echo "  warning: window '$winname' exists but has no block to anchor pane '$blocklabel' — skipping (use --rebuild)" >&2
      return 0
    fi
    rex split -s "$SESSION" -b "$anchor" --split=below --ratio 50 --keep-open --focus=false --label "$blocklabel" --json -- bash -c "$cmd" >/dev/null
    echo "  added pane '$blocklabel' to existing window '$winname' (shares the window; --rebuild gives the clean full-window layout)"
    added=$((added + 1))
  }
  echo "updating session '$LABEL' ($SESSION): adding only missing windows/panes —"
  echo "the session ID and all current panes are preserved."
  add_window experiments training "$TRAINING_CMD"
  add_window topology   topology "$TOPOLOGY_CMD"
  mon_win=$(window_id_by_label "$SESSION" monitors)
  if [ -n "$mon_win" ]; then
    rex focus -s "$SESSION" "$mon_win" >/dev/null
  fi
  echo "update complete: $added addition(s); session $SESSION and all existing panes unchanged"
  exit 0
fi

# --- restart a single pane ---------------------------------------------------
if [ -n "$RESTART_PANE" ]; then
  [ -n "$existing" ] || { echo "error: session '$LABEL' does not exist — run $0 first" >&2; exit 1; }
  SESSION=$existing

  # restore_geometry OLD_SIZE_JSON NEW_BLOCK LABEL CLEAR(0|1)
  # rex split/run creates an unowned 80x24 terminal until a client claims it.
  # Preserve the replaced pane's actual cell geometry immediately, then remove
  # the one-time startup frame so old 80-column lines cannot remain in scrollback.
  # Ownership itself can only be claimed by the connected client; the app normally
  # reclaims it on its next layout refresh. Never claim it on the user's behalf.
  restore_geometry() {
    local old_size="$1" new_block="$2" label="$3" clear="$4"
    local payload actual old_cols old_rows new_cols new_rows owner
    payload=$(printf '%s' "$old_size" | jq -c '{columns,rows,cell_width_px,cell_height_px}')
    rex block call -s "$SESSION" -b "$new_block" resize "$payload" >/dev/null
    if [ "$clear" = 1 ]; then
      sleep 1
      rex block call -s "$SESSION" -b "$new_block" clear '{}' >/dev/null
    fi
    actual=$(rex block call -s "$SESSION" -b "$new_block" size)
    old_cols=$(printf '%s' "$old_size" | jq -r '.columns')
    old_rows=$(printf '%s' "$old_size" | jq -r '.rows')
    new_cols=$(printf '%s' "$actual" | jq -r '.columns')
    new_rows=$(printf '%s' "$actual" | jq -r '.rows')
    if [ "$old_cols" != "$new_cols" ] || [ "$old_rows" != "$new_rows" ]; then
      echo "error: pane '$label' geometry was $old_cols x $old_rows, replacement is $new_cols x $new_rows" >&2
      return 1
    fi
    owner=$(printf '%s' "$actual" | jq -r '.owner // "unowned (app can claim on its next layout refresh)"')
    echo "preserved pane '$label' geometry ${new_cols}x${new_rows}; owner: $owner"
  }

  # restart_solo LABEL WINNAME CMD — for full-window panes (training,
  # topology): split a replacement off the old block, then close the old
  # block so the new pane keeps the window. Uses only rex split + rex block
  # close (the same primitives as the grid panes below).
  restart_solo() {
    local label="$1" winname="$2" cmd="$3" win block anchor old_size new_block size_source
    win=$(window_id_by_label "$SESSION" "$winname")
    [ -n "$win" ] || { echo "error: window '$winname' not found in '$LABEL'" >&2; exit 1; }
    block=$(block_id_by_label "$SESSION" "$label")
    if [ -n "$block" ]; then
      anchor=$block
    else
      anchor=$(rex block ls -s "$SESSION" -w "$win" --json | jq -r '.blocks[0].block_id // empty')
      [ -n "$anchor" ] || { echo "error: window '$winname' has no block to anchor on — use --rebuild" >&2; exit 1; }
      echo "note: pane '$label' was missing; recreating it in window '$winname'" >&2
    fi
    size_source=${block:-$anchor}
    old_size=$(rex block call -s "$SESSION" -b "$size_source" size)
    new_block=$(rex split -s "$SESSION" -b "$anchor" --split=below --ratio 50 --keep-open --focus=false --label "$label" --json -- bash -c "$cmd" | jq -er '.block_ids[0]')
    if [ -n "$block" ]; then
      rex block close -s "$SESSION" "$block" >/dev/null
    fi
    restore_geometry "$old_size" "$new_block" "$label" 1
    echo "restarted pane '$label' in session '$LABEL' ($SESSION, window '$winname')"
  }

  case "$RESTART_PANE" in
    training) restart_solo training experiments "$TRAINING_CMD"; exit 0 ;;
    topology) restart_solo topology topology "$TOPOLOGY_CMD"; exit 0 ;;
  esac

  BLOCK=$(block_id_by_label "$SESSION" "$RESTART_PANE")
  [ -n "$BLOCK" ] || { echo "error: no block labeled '$RESTART_PANE' in '$LABEL'" >&2; exit 1; }
  # recipe: anchor pane, split direction, ratio = share for the NEW block.
  case "$RESTART_PANE" in
    pool)     anchor=ledger;   dir=above; ratio=50; cmd=$POOL_CMD ;;
    ledger)   anchor=pool;     dir=below; ratio=50; cmd=$LEDGER_CMD ;;
    jobs)     anchor=swarm;    dir=above; ratio=60; cmd=$JOBS_CMD ;;
    swarm)    anchor=jobs;     dir=below; ratio=40; cmd=$SWARM_CMD ;;
    alerts)   anchor=findings; dir=above; ratio=50; cmd=$ALERTS_CMD ;;
    findings) anchor=alerts;   dir=below; ratio=50; cmd=$FINDINGS_CMD ;;
    *) echo "error: unknown pane '$RESTART_PANE' (want pool|jobs|ledger|swarm|alerts|findings|training|topology)" >&2; exit 2 ;;
  esac
  ANCHOR=$(block_id_by_label "$SESSION" "$anchor")
  [ -n "$ANCHOR" ] || { echo "error: anchor pane '$anchor' not found" >&2; exit 1; }
  OLD_SIZE=$(rex block call -s "$SESSION" -b "$BLOCK" size)
  rex block close -s "$SESSION" "$BLOCK" >/dev/null
  NEW_BLOCK=$(rex split -s "$SESSION" -b "$ANCHOR" --split="$dir" --ratio "$ratio" --keep-open --focus=false --label "$RESTART_PANE" --json -- bash -c "$cmd" | jq -er '.block_ids[0]')
  CLEAR=1
  if [ "$RESTART_PANE" = findings ]; then
    # tail -n 300 -f supplies its backlog immediately; clearing would discard it.
    CLEAR=0
  fi
  restore_geometry "$OLD_SIZE" "$NEW_BLOCK" "$RESTART_PANE" "$CLEAR"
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
    echo "add missing new windows/panes (keeps session + panes): $0 --update"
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

# --- window 3 "experiments": training.py, full window -------------------------
exp_created=$(rex run -s "$SESSION" -c "$ROOT" --keep-open --focus=false --label training --json -- bash -c "$TRAINING_CMD")
WIN_EXP=$(printf '%s' "$exp_created" | jq -er '.window_id')
TRAINING=$(printf '%s' "$exp_created" | jq -er '.block_ids[0]')
rex window rename -s "$SESSION" "$WIN_EXP" experiments >/dev/null

# --- window 4 "topology": topology.py, full window ----------------------------
topo_created=$(rex run -s "$SESSION" -c "$ROOT" --keep-open --focus=false --label topology --json -- bash -c "$TOPOLOGY_CMD")
WIN_TOPO=$(printf '%s' "$topo_created" | jq -er '.window_id')
TOPOLOGY=$(printf '%s' "$topo_created" | jq -er '.block_ids[0]')
rex window rename -s "$SESSION" "$WIN_TOPO" topology >/dev/null

# --- finish ------------------------------------------------------------------
# Make "monitors" the active window, then warn if any block is still owned by
# a client (an owned pane ignores resize requests from other clients).
rex focus -s "$SESSION" "$WIN_MON" >/dev/null
owned=$(rex api call session.view "$(jq -n --arg s "$SESSION" '{session_id: $s}')" | jq -r '.. | .owner? // empty' | sort -u | tr '\n' ' ')
if [ -n "$owned" ]; then
  echo "warning: block(s) owned by client(s): $owned— those panes may not resize for the attaching app" >&2
fi

echo "created session '$LABEL' ($SESSION)"
echo "  window monitors    ($WIN_MON): pool=$POOL jobs=$JOBS ledger=$LEDGER swarm=$SWARM"
echo "  window alerts      ($WIN_ALERTS): alerts=$ALERTS findings=$FINDINGS"
echo "  window experiments ($WIN_EXP): training=$TRAINING"
echo "  window topology    ($WIN_TOPO): topology=$TOPOLOGY"
echo "attach: open Rex.app on your device (connected to this server) and select '$LABEL'."
echo "verify: rex capture -s '$LABEL' -b jobs --trim | head -20"
echo "        rex capture -s '$LABEL' -b training --trim | head -20"
echo "        rex capture -s '$LABEL' -b topology --trim | head -20"

# Non-fatal convenience checks.
if rex actions 2>/dev/null | grep -q '^m5_status'; then
  echo -n "status action: "
  rex do m5_status 2>/dev/null || true
else
  echo "note: init.lua action 'm5_status' not loaded (see docs/observability.md)" >&2
fi
