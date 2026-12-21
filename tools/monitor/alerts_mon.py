#!/usr/bin/env python3
"""alerts_mon.py — reviewer alert monitor for m5-flash-decision (height-aware).

READ-ONLY: parses reviews/ALERTS.md into `##`-headed entries and lists
reviews/*findings.md newest-first with mtime/line-count/age (same sources as
the original alerts.sh; no writes). Implementation behind the alerts.sh
compatibility wrapper; owned by obs-dashboard.

Shows: ALERTS.md status (lines/mtime/entry counts), the newest CRITICAL and
WARNING entries (headers + leading body lines in full mode), other entries,
and the reviewer findings file list with NEW highlights.

Height-aware compact rendering via monitor_kit: auto-detects the pane height
on a TTY and compacts to fit (--height ROWS forces it, --height 0 = full
output, --once = single frame). Priority rules:
  KEEP      title+timestamp, ALERTS.md status line, newest CRITICAL *and*
            newest WARNING entries (selected per severity, with explicit
            "older entries collapsed" markers)
  P_NORMAL  reviewer findings file list (newest first)
  P_LOW     other (non-CRITICAL/WARNING) entries
  P_FOOTER  separators, read-only footer
Lower tiers collapse first with explicit markers; if critical content cannot
fit, a visible ⚠ HEIGHT OVERFLOW warning is shown instead of silent clipping.
Continuous TTY output appends no scrolling newline.

Auto-refreshes every 10 s (unchanged). Ctrl-C/SIGTERM exits cleanly.
Usage: tools/monitor/alerts_mon.py [--once] [--refresh S] [--width C] [--height R]
       tools/monitor/alerts.sh  ... (compatibility wrapper, identical behavior)
"""

import os
import re
import sys
import textwrap
import time

import monitor_kit as kit
from monitor_kit import (BOLD, DIM, GREEN, RED, YELLOW, Block, KEEP, P_FOOTER,
                         P_LOW, P_NORMAL, Line)

REPO = kit.default_repo()
REFRESH = 10.0
RECENT_MIN = 15
ENTRY_RX = re.compile(r"^##\s+(.*)$")
SEV_RX = re.compile(r"^(CRITICAL|WARNING)\b", re.I)
FULL_PER_SEV = 2     # newest entries per severity (CRITICAL / WARNING) in full mode
COMPACT_PER_SEV = 1  # newest entry per severity in compact mode — guarantees both
                     # severities stay visible even when the newest entries share
                     # one severity (live-review finding)
FULL_FILES = 8
COMPACT_FILES = 3


def _parse_entries(text):
    """Split ALERTS.md into [(header, [body lines])] on `## ` headers."""
    entries = []
    cur = None
    for line in text.splitlines():
        m = ENTRY_RX.match(line)
        if m:
            cur = (m.group(1).strip(), [])
            entries.append(cur)
        elif cur is not None:
            cur[1].append(line)
    return entries


def _sev_color(header):
    return RED if header.upper().startswith("CRITICAL") else YELLOW


def _sev_of(header):
    return "CRITICAL" if header.upper().startswith("CRITICAL") else "WARNING"


def _pick_newest(entries, per_sev):
    """Newest `per_sev` entries per severity, newest-first overall (reverse
    file/append order). Guarantees both CRITICAL and WARNING surface even when
    the newest entries all share one severity."""
    picked = []
    counts = {"CRITICAL": 0, "WARNING": 0}
    for header, body in entries[::-1]:
        sev = _sev_of(header)
        if counts[sev] < per_sev:
            counts[sev] += 1
            picked.append((header, body))
    return picked


def build_frame(width, color_on, now=None, height=None, refresh=REFRESH, repo=REPO):
    now = now if now is not None else time.time()
    reviews = os.path.join(repo, "reviews")
    alerts_path = os.path.join(reviews, "ALERTS.md")
    narrow = width < 80

    blocks = []
    alerts_title = "=== M5 ALERTS ===" if narrow else "=== M5 REVIEWER ALERTS ==="
    blocks.append(Block(KEEP, [kit.title(alerts_title, now, refresh, color_on)]))
    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))

    # --- ALERTS.md -----------------------------------------------------------
    try:
        with open(alerts_path, errors="replace") as f:
            text = f.read()
        mtime = os.path.getmtime(alerts_path)
    except OSError:
        text, mtime = None, None

    if not text or not text.strip():
        blocks.append(Block(KEEP, [Line().add("NO ALERTS ", GREEN)
                                   .add("(reviews/ALERTS.md absent or empty)", DIM)]))
    else:
        entries = _parse_entries(text)
        crit_warn = [e for e in entries if SEV_RX.match(e[0])]
        others = [e for e in entries if not SEV_RX.match(e[0])]
        n_crit = sum(1 for e in crit_warn if e[0].upper().startswith("CRITICAL"))
        n_warn = sum(1 for e in crit_warn if e[0].upper().startswith("WARNING"))
        n_lines = text.count("\n") + (0 if text.endswith("\n") else 1)

        if narrow:
            # Two short KEEP lines keep the file age, entry total, and both
            # severity counts visible instead of truncating the counts at 57
            # columns.  They also leave the newest headings enough rows.
            status = [Line().add("ALERTS.md ", BOLD).add(
                f"{n_lines} lines · mtime {kit.fmt_age(now - mtime)} ago", DIM),
                      Line().add(f"{len(entries)} entries · ", DIM).add(
                          f"{n_crit} CRITICAL · {n_warn} WARNING",
                          RED if n_crit else (YELLOW if n_warn else DIM))]
        else:
            status_line = Line()
            status_line.add("ALERTS.md ", BOLD)
            status_line.add(f"({n_lines} lines, mtime {kit.fmt_age(now - mtime)} ago) · "
                            f"{len(entries)} entries ", DIM)
            status_line.add(f"({n_crit} CRITICAL, {n_warn} WARNING)",
                            RED if n_crit else (YELLOW if n_warn else DIM))
            status_line.add(" — newest CRITICAL/WARNING entries:", DIM)
            status = [status_line]
        blocks.append(Block(KEEP, status, status))

        # Newest CRITICAL/WARNING entries — KEEP (minimum preserved content).
        # Selected per severity so the newest WARNING survives even when the
        # newest entries are all CRITICAL (live-review finding).
        if not crit_warn:
            line = Line().add("(no CRITICAL/WARNING entries)", GREEN)
            blocks.append(Block(KEEP, [line], [line]))
        else:
            full_pick = _pick_newest(crit_warn, FULL_PER_SEV)
            compact_pick = _pick_newest(crit_warn, COMPACT_PER_SEV)
            def heading_parts(header):
                if not narrow:
                    return ["## " + kit.trunc(header, max(20, width - 6))]
                # Explicit word-aware wrapping preserves the complete heading
                # (including job IDs) without asking the terminal to wrap it.
                return textwrap.wrap(
                    "## " + header, width=max(20, width - 4),
                    subsequent_indent="    ", break_long_words=False,
                    break_on_hyphens=False) or ["## " + header]

            full = []
            for header, body in full_pick:
                for part in heading_parts(header):
                    full.append(Line().add(part, _sev_color(header)))
                for b in [b for b in body if b.strip()][:2]:
                    if narrow:
                        parts = textwrap.wrap(
                            "   " + b.strip(), width=width, subsequent_indent="     ",
                            break_long_words=False, break_on_hyphens=False)
                        full.extend(Line().add(part, DIM) for part in parts)
                    else:
                        full.append(Line().add(
                            "   " + kit.trunc(b.strip(), max(20, width - 8)), DIM))
            if len(crit_warn) > len(full_pick):
                marker = (f"  … {len(crit_warn) - len(full_pick)} older collapsed · "
                          "reviews/ALERTS.md" if narrow else
                          f"  … ({len(crit_warn) - len(full_pick)} older CRITICAL/WARNING entries "
                          f"collapsed; full file: reviews/ALERTS.md)")
                full.append(Line().add(marker, DIM))
            compact = []
            for header, _body in compact_pick:
                for part in heading_parts(header):
                    compact.append(Line().add(part, _sev_color(header)))
            if len(crit_warn) > len(compact_pick):
                marker = (f"  … {len(crit_warn) - len(compact_pick)} older collapsed · "
                          "reviews/ALERTS.md" if narrow else
                          f"  … ({len(crit_warn) - len(compact_pick)} older entries collapsed; "
                          f"full file: reviews/ALERTS.md)")
                compact.append(Line().add(marker, DIM))
            blocks.append(Block(KEEP, full, compact))

        # Other entries (integrator / manager notes) — P_LOW
        if others:
            o_full = [Line().add("other entries (newest first):", DIM)]
            for header, _body in others[::-1][:3]:
                o_full.append(Line().add("  " + kit.trunc(header, max(20, width - 6)), DIM))
            o_compact = [Line().add(f"other entries: {len(others)} (collapsed)", DIM)]
            blocks.append(Block(P_LOW, o_full, o_compact))

    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))

    # --- reviewer findings files, newest first — P_NORMAL ----------------------
    head = Line().add(f"reviewer findings (newest first; NEW = modified < {RECENT_MIN}min ago):",
                      DIM)
    files = []
    try:
        names = os.listdir(reviews)
    except OSError:
        names = []
    for n in names:
        if not n.endswith("findings.md"):
            continue
        p = os.path.join(reviews, n)
        try:
            files.append((os.path.getmtime(p), n, p))
        except OSError:
            pass
    files.sort(reverse=True)

    def file_line(mtime, name, path, recent):
        try:
            with open(path, errors="replace") as f:
                nlines = sum(1 for _ in f)
        except OSError:
            nlines = 0
        ln = Line()
        ln.add(f"  {name:30.30s} ", BOLD if recent else DIM)
        ln.add(f"{nlines:5d} lines ", DIM)
        ln.add(f"{kit.fmt_age(now - mtime)} ago", DIM)
        if recent:
            ln.add(" NEW", YELLOW + BOLD)
        return ln

    if not files:
        blocks.append(Block(P_NORMAL, [head, Line().add("  (no findings files)", DIM)], [head]))
    else:
        cutoff = now - RECENT_MIN * 60
        full = [head] + [file_line(m, n, p, m >= cutoff) for m, n, p in files[:FULL_FILES]]
        if len(files) > FULL_FILES:
            full.append(Line().add(f"  … (+{len(files) - FULL_FILES} more findings files)", DIM))
        compact = [head] + [file_line(m, n, p, m >= cutoff) for m, n, p in files[:COMPACT_FILES]]
        if len(files) > COMPACT_FILES:
            compact.append(Line().add(f"  … (+{len(files) - COMPACT_FILES} more findings files)",
                                      DIM))
        blocks.append(Block(P_NORMAL, full, compact))

    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))
    blocks.append(Block(P_FOOTER, [Line().add(
        f"read-only monitor · repo: {repo} · Ctrl-C to exit", DIM)], []))
    return "\n".join(kit.fit_blocks(blocks, width, color_on, height))


def main(argv=None):
    return kit.run_monitor("alerts", build_frame, argv, default_refresh=REFRESH,
                           description="Reviewer alert monitor (read-only, height-aware).")


if __name__ == "__main__":
    sys.exit(main())
