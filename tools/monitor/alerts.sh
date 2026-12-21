#!/usr/bin/env bash
# alerts.sh — reviewer alert monitor for the m5-flash-decision swarm.
# READ-ONLY: cats reviews/ALERTS.md (capped to fit the block) and lists
# reviews/*findings.md newest-first with mtime + line count; files modified
# in the last 15 min are highlighted.
# Auto-refreshes in place every 10 s. Ctrl-C exits cleanly.
#
# Usage: tools/monitor/alerts.sh        (from anywhere; repo root is derived)

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
REFRESH=10
RECENT_MIN=15
ALERTS_HEAD=6     # lines shown from the top of ALERTS.md (header context)
ALERTS_TAIL=6     # lines shown from the bottom (newest appended alerts)

# ANSI
CLR=$'\033[2J\033[H'
BOLD=$'\033[1m'; DIM=$'\033[2m'; RESET=$'\033[0m'
CYAN=$'\033[36m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; MAGENTA=$'\033[35m'

trap 'printf "%s\n" ""; printf "%s alerts monitor stopped%s\n" "$DIM" "$RESET"; exit 0' INT TERM

draw() {
    local now alerts total_lines now_s cutoff f base mtime lines age_s age_txt recent
    now=$(date '+%Y-%m-%d %H:%M:%S %Z')
    now_s=$(date +%s); cutoff=$((now_s - RECENT_MIN*60))
    alerts="$REPO/reviews/ALERTS.md"

    printf "%s%s=== M5 REVIEWER ALERTS ===%s %s%s%s  %s(refresh %ss)%s\n" \
        "$BOLD" "$CYAN" "$RESET" "$DIM" "$now" "$RESET" "$DIM" "$REFRESH" "$RESET"
    printf "%s--------------------------------------------------------------%s\n" "$DIM" "$RESET"

    # --- ALERTS.md (capped: head + tail so the frame fits ~30 rows) ---
    if [ ! -s "$alerts" ]; then
        printf "%sNO ALERTS%s %s(reviews/ALERTS.md absent or empty)%s\n" \
            "$GREEN" "$RESET" "$DIM" "$RESET"
    else
        total_lines=$(wc -l < "$alerts")
        printf "%sALERTS.md%s %s(%s lines, mtime %s) — CRITICAL findings only:%s\n" \
            "$BOLD" "$RESET" "$DIM" "$total_lines" "$(date -r "$alerts" '+%H:%M:%S' 2>/dev/null)" "$RESET"
        if [ "$total_lines" -le $((ALERTS_HEAD + ALERTS_TAIL + 1)) ]; then
            cat "$alerts"
        else
            head -n "$ALERTS_HEAD" "$alerts"
            printf "%s  ... (%s lines omitted; full file: reviews/ALERTS.md) ...%s\n" \
                "$DIM" "$((total_lines - ALERTS_HEAD - ALERTS_TAIL))" "$RESET"
            tail -n "$ALERTS_TAIL" "$alerts"
        fi
    fi

    printf "%s--------------------------------------------------------------%s\n" "$DIM" "$RESET"
    printf "${DIM}reviewer findings (newest first; ${YELLOW}NEW${DIM} = modified < %smin ago):${RESET}\n" \
        "$RECENT_MIN"

    # --- findings files, newest first ---
    local list
    list=$(for f in "$REPO"/reviews/*findings.md; do
        [ -e "$f" ] || continue
        printf '%s\t%s\n' "$(stat -c %Y "$f" 2>/dev/null || echo 0)" "$f"
    done | sort -rn)

    if [ -z "$list" ]; then
        printf "  %s(no findings files)%s\n" "$DIM" "$RESET"
    else
        while IFS=$'\t' read -r mtime f; do
            [ -n "$f" ] || continue
            base=$(basename "$f")
            lines=$(wc -l < "$f")
            age_s=$((now_s - mtime))
            if [ "$age_s" -lt 60 ]; then age_txt="${age_s}s ago"
            elif [ "$age_s" -lt 3600 ]; then age_txt="$((age_s/60))m ago"
            elif [ "$age_s" -lt 86400 ]; then age_txt="$((age_s/3600))h$(( (age_s%3600)/60 ))m ago"
            else age_txt="$((age_s/86400))d ago"; fi
            ts=$(date -r "$f" '+%H:%M:%S' 2>/dev/null)
            if [ "$mtime" -ge "$cutoff" ]; then
                printf "  ${YELLOW}%s${RESET} ${DIM}%5s lines${RESET} ${BOLD}%-28s${RESET} ${DIM}%s${RESET} ${YELLOW}${BOLD}NEW${RESET}\n" \
                    "$ts" "$lines" "$base" "$age_txt"
            else
                printf "  ${DIM}%s %5s lines %-28s %s${RESET}\n" \
                    "$ts" "$lines" "$base" "$age_txt"
            fi
        done <<< "$list"
    fi

    printf "%s--------------------------------------------------------------%s\n" "$DIM" "$RESET"
    printf "%sread-only monitor · repo: %s · Ctrl-C to exit%s\n" "$DIM" "$REPO" "$RESET"
}

while true; do
    printf '%s' "$CLR"
    draw
    sleep "$REFRESH"
done
