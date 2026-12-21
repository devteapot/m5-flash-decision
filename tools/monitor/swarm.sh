#!/usr/bin/env bash
# swarm.sh — repo/swarm vitals monitor for the m5-flash-decision research swarm.
# READ-ONLY: git log/branch/worktree list, df, reviews/ findings count.
# Auto-refreshes in place every 15 s. Ctrl-C exits cleanly.
#
# Usage: tools/monitor/swarm.sh        (from anywhere; repo root is derived)

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/../.." && pwd)"
REFRESH=15
RECENT_MIN=15

# ANSI
CLR=$'\033[2J\033[H'
BOLD=$'\033[1m'; DIM=$'\033[2m'; RESET=$'\033[0m'
CYAN=$'\033[36m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'

trap 'printf "%s\n" ""; printf "%s swarm monitor stopped%s\n" "$DIM" "$RESET"; exit 0' INT TERM

draw() {
    local now branch wt_count disk findings_total findings_recent f mtime age
    now=$(date '+%Y-%m-%d %H:%M:%S %Z')
    branch=$(git -C "$REPO" branch --show-current 2>/dev/null || echo "?")
    wt_count=$(git -C "$REPO" worktree list 2>/dev/null | wc -l)
    disk=$(df -h / 2>/dev/null | tail -1)

    findings_total=0; findings_recent=0
    local now_s cutoff
    now_s=$(date +%s); cutoff=$((now_s - RECENT_MIN*60))
    for f in "$REPO"/reviews/*findings.md; do
        [ -e "$f" ] || continue
        findings_total=$((findings_total + 1))
        mtime=$(stat -c %Y "$f" 2>/dev/null || echo 0)
        [ "$mtime" -ge "$cutoff" ] && findings_recent=$((findings_recent + 1))
    done

    printf "%s%s=== M5 SWARM VITALS ===%s %s%s%s  %s(refresh %ss)%s\n" \
        "$BOLD" "$CYAN" "$RESET" "$DIM" "$now" "$RESET" "$DIM" "$REFRESH" "$RESET"
    printf "%s--------------------------------------------------------------%s\n" "$DIM" "$RESET"
    printf "%sbranch:%s   %s%s%s\n" "$DIM" "$RESET" "$GREEN" "$branch" "$RESET"
    printf "%sworktrees:%s %s%s%s\n" "$DIM" "$RESET" "$CYAN" "$wt_count" "$RESET"
    printf "%sdisk /:%s   %s\n" "$DIM" "$RESET" "$disk"
    printf "${DIM}reviewer findings files:${RESET} ${CYAN}%s${RESET} total, ${YELLOW}%s${RESET} modified in last %smin\n" \
        "$findings_total" "$findings_recent" "$RECENT_MIN"
    printf "%s--------------------------------------------------------------%s\n" "$DIM" "$RESET"
    printf "%srecent commits (git log --oneline -3):%s\n" "$DIM" "$RESET"
    git -C "$REPO" log --oneline -3 2>&1 | cut -c1-95 | sed 's/^/  /'
    printf "%s--------------------------------------------------------------%s\n" "$DIM" "$RESET"
    printf "%sread-only monitor · repo: %s · Ctrl-C to exit%s\n" "$DIM" "$REPO" "$RESET"
}

while true; do
    printf '%s' "$CLR"
    draw
    sleep "$REFRESH"
done
