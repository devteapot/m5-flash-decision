#!/usr/bin/env bash
# pool.sh — live pool status monitor for the m5-flash-decision research swarm.
# READ-ONLY: runs `python3 pool/pool.py status` and reads pool/{queue,claimed,done}.
# Auto-refreshes in place every 5 s. Ctrl-C exits cleanly.
#
# Usage: tools/monitor/pool.sh        (from anywhere; repo root is derived)

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
REFRESH=5

# ANSI
CLR=$'\033[2J\033[H'          # clear screen + cursor home
BOLD=$'\033[1m'; DIM=$'\033[2m'; RESET=$'\033[0m'
CYAN=$'\033[36m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; MAGENTA=$'\033[35m'

trap 'printf "%s\n" ""; printf "%s pool monitor stopped%s\n" "$DIM" "$RESET"; exit 0' INT TERM

count_json() { ls "$1" 2>/dev/null | grep -c '\.json$'; }

draw() {
    local now q done_n claimed_total parts w wname n pid daemon
    now=$(date '+%Y-%m-%d %H:%M:%S %Z')

    q=$(count_json "$REPO/pool/queue")
    done_n=$(count_json "$REPO/pool/done")
    claimed_total=0; parts=""
    for w in "$REPO"/pool/claimed/*/; do
        [ -d "$w" ] || continue
        wname=$(basename "$w")
        n=$(count_json "$w")
        claimed_total=$((claimed_total + n))
        parts="$parts ${wname}:${n}"
    done
    pid=$(cat "$REPO/pool/daemon.pid" 2>/dev/null)
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
        daemon="${GREEN}up (pid $pid)${RESET}"
    else
        daemon="${RED}DOWN${RESET}"
    fi

    printf "%s%s=== M5 POOL STATUS ===%s %s%s%s  %s(refresh %ss)%s\n" \
        "$BOLD" "$CYAN" "$RESET" "$DIM" "$now" "$RESET" "$DIM" "$REFRESH" "$RESET"
    printf "%squeue:%s %s%s%s  %sclaimed:%s %s%s%s (%s)%s  %sdone:%s %s%s%s  %sdaemon:%s %s\n" \
        "$DIM" "$RESET" "$YELLOW" "$q" "$RESET" \
        "$DIM" "$RESET" "$GREEN" "$claimed_total" "$RESET" "${parts# }" "$RESET" \
        "$DIM" "$RESET" "$CYAN" "$done_n" "$RESET" \
        "$DIM" "$RESET" "$daemon"
    printf "%s--------------------------------------------------------------%s\n" "$DIM" "$RESET"

    # Full `pool.py status`, with long sections capped so the frame fits a ~100x30 block.
    ( cd "$REPO" && python3 pool/pool.py status 2>&1 ) | awk -v C_Q="$CYAN" -v C_G="$GREEN" -v C_D="$DIM" -v C_R="$RESET" -v W=98 '
        /^QUEUE \(/   { sec="Q";  qn=0; print C_Q $0 C_R; next }
        /^CLAIMED by / { sec="C"; cn=0; print C_G $0 C_R; next }
        /^DONE \(/    { sec="D";  dn=0; print C_Q $0 C_R; next }
        {
            line = substr($0, 1, W)
            if (sec=="Q") { qn++; if (qn<=8) print line; else if (qn==9) print C_D "  ... (queue truncated)" C_R; next }
            if (sec=="C") { cn++; if (cn<=3) print line; else if (cn==4) print C_D "  ... (claimed truncated)" C_R; next }
            if (sec=="D") { dn++; if (dn<=4) print line; next }
            print line
        }
        END {
            if (dn>4) printf "%s  ... (%d done total, showing 4; full list: pool/done/)%s\n", C_D, dn, C_R
        }'

    printf "%s--------------------------------------------------------------%s\n" "$DIM" "$RESET"
    printf "%sread-only monitor · repo: %s · Ctrl-C to exit%s\n" "$DIM" "$REPO" "$RESET"
}

while true; do
    printf '%s' "$CLR"
    draw
    sleep "$REFRESH"
done
