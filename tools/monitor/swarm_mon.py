#!/usr/bin/env python3
"""swarm_mon.py — repo/swarm vitals monitor for m5-flash-decision (height-aware).

READ-ONLY: git branch/worktree/list/log, df -h /, and reviews/*findings.md
counts (same commands as the original swarm.sh; no writes). Implementation
behind the swarm.sh compatibility wrapper; owned by obs-dashboard.

Shows: branch, worktree count, disk usage (parsed as used/total + percent so
the values stay visible at narrow widths — the raw device path is not shown),
reviewer findings totals, and recent commits (3 by default, more when pane
height leaves useful rows available).

Height-aware compact rendering via monitor_kit: auto-detects the pane height
on a TTY and compacts to fit (--height ROWS forces it, --height 0 = full
output, --once = single frame). Priority rules:
  KEEP      title+timestamp and the branch/worktree/disk/findings vitals
  P_LOW     recent commit log (old commits collapse first)
  P_FOOTER  separators, read-only footer
If critical content cannot fit, a visible ⚠ HEIGHT OVERFLOW warning is shown
instead of silent clipping. Continuous TTY output appends no scrolling newline.

Auto-refreshes every 15 s (unchanged). Ctrl-C/SIGTERM exits cleanly.
Usage: tools/monitor/swarm_mon.py [--once] [--refresh S] [--width C] [--height R]
       tools/monitor/swarm.sh  ... (compatibility wrapper, identical behavior)
"""

import os
import subprocess
import sys
import time

import monitor_kit as kit
from monitor_kit import BOLD, CYAN, DIM, GREEN, YELLOW, Block, KEEP, P_FOOTER, P_LOW, Line

REPO = kit.default_repo()
REFRESH = 15.0
RECENT_MIN = 15


def _git(repo, *args):
    try:
        return subprocess.run(["git", "-C", repo] + list(args),
                              capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return ""


def _disk_usage():
    """Parse `df -h /` into (compact, full) usage strings.

    Returns e.g. ("878G/929G (95% used)", "878G/929G used (95%), 52G avail").
    The raw device path is deliberately NOT shown in KEEP vitals — at narrow
    widths it truncates away the actual usage values (live-review finding).
    Handles df wrapping long device names onto their own line.
    """
    try:
        out = subprocess.run(["df", "-h", "/"], capture_output=True, text=True,
                             timeout=10).stdout.strip().splitlines()
    except Exception:
        return "?", "?"
    if not out:
        return "?", "?"
    line = out[-1]
    if len(line.split()) < 5 and len(out) >= 2:
        line = out[-2] + " " + line  # device name wrapped onto its own line
    parts = line.split()
    if len(parts) >= 5 and parts[4].endswith("%"):
        _fs, size, used, avail, pct = parts[0], parts[1], parts[2], parts[3], parts[4]
        return f"{used}/{size} ({pct} used)", f"{used}/{size} used ({pct}), {avail} avail"
    return line, line  # unparseable: fall back to the raw line


def _findings_counts(repo, now):
    reviews = os.path.join(repo, "reviews")
    total = recent = 0
    cutoff = now - RECENT_MIN * 60
    try:
        names = os.listdir(reviews)
    except OSError:
        names = []
    for n in names:
        if not (n.endswith(".md") and "findings" in n):
            continue
        total += 1
        try:
            if os.path.getmtime(os.path.join(reviews, n)) >= cutoff:
                recent += 1
        except OSError:
            pass
    return total, recent


def build_frame(width, color_on, now=None, height=None, refresh=REFRESH, repo=REPO):
    now = now if now is not None else time.time()
    branch = _git(repo, "branch", "--show-current").strip() or "?"
    wt_lines = [l for l in _git(repo, "worktree", "list").splitlines() if l.strip()]
    wt_count = len(wt_lines)
    disk_compact, disk_full = _disk_usage()
    total, recent = _findings_counts(repo, now)
    # Three commits are the legacy full default.  When a pane reports its
    # height, use otherwise-empty rows for more real history (bounded to 50
    # commits); short panes still collapse this lower-priority block first.
    commit_limit = 3
    if height is not None and height > 0:
        commit_limit = max(3, min(50, height - 10))
    commits = [l for l in _git(repo, "log", "--oneline", f"-{commit_limit}").splitlines()
               if l.strip()]

    blocks = []
    blocks.append(Block(KEEP, [kit.title("=== M5 SWARM VITALS ===", now, refresh, color_on)]))
    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))

    # Vitals — KEEP (minimum preserved content). Disk is shown as parsed
    # used/total + percent so the values stay visible at narrow widths.
    full_vitals = [
        Line().add("branch: ", DIM).add(branch, GREEN),
        Line().add("worktrees: ", DIM).add(str(wt_count), CYAN),
        Line().add("disk /: ", DIM).add(disk_full),
        Line().add("reviewer findings files: ", DIM).add(str(total), CYAN)
        .add(" total, ").add(str(recent), YELLOW).add(f" modified in last {RECENT_MIN}min", DIM),
    ]
    compact_vitals = [
        Line().add("branch: ", DIM).add(branch, GREEN)
        .add(f" · worktrees: {wt_count}", CYAN),
        Line().add("disk: ", DIM).add(disk_compact, CYAN)
        .add(f" · findings: {total} total, {recent} recent", DIM),
    ]
    blocks.append(Block(KEEP, full_vitals, compact_vitals))
    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))

    # Recent commits — P_LOW (old commits collapse first)
    if commits:
        full_c = [Line().add(f"recent commits (git log --oneline -{commit_limit}):", DIM)]
        full_c += [Line().add("  " + kit.trunc(c, max(20, width - 4)), DIM) for c in commits]
        ln = Line().add("latest commit: ", DIM)
        suffix = f"  ({len(commits) - 1} older collapsed)" if len(commits) > 1 else ""
        budget = max(8, width - kit.vlen(ln) - len(suffix) - 1)
        ln.add(kit.trunc(commits[0], budget), DIM).add(suffix, DIM)
        blocks.append(Block(P_LOW, full_c, [ln]))

    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))
    blocks.append(Block(P_FOOTER, [Line().add(
        f"read-only monitor · repo: {repo} · Ctrl-C to exit", DIM)], []))
    return "\n".join(kit.fit_blocks(blocks, width, color_on, height))


def main(argv=None):
    return kit.run_monitor("swarm", build_frame, argv, default_refresh=REFRESH,
                           description="Repo/swarm vitals monitor (read-only, height-aware).")


if __name__ == "__main__":
    sys.exit(main())
