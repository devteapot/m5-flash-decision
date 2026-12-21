#!/usr/bin/env python3
"""pool_mon.py — job pool monitor for m5-flash-decision (height-aware).

READ-ONLY: reads pool/{queue,claimed,done}/*.json and pool/daemon.pid
directly (no subprocess, no writes; done rows are ordered by their
"finished" timestamp). Implementation behind the pool.sh compatibility
wrapper; owned by obs-dashboard.

Shows: queue/claimed/done counts + daemon state (all four on one short KEEP
line so no value is truncated at narrow widths), every claimed worker with
its claimed job IDs, the queued job ID list, and recent done history.

Height-aware compact rendering via monitor_kit: auto-detects the pane height
on a TTY and compacts to fit (--height ROWS forces it, --height 0 = full
output, --once = single frame). Priority rules:
  KEEP      title+timestamp, summary counts line (queue/claimed/done/daemon),
            every busy worker + its claimed job IDs
  P_NORMAL  per-worker claim detail, queued job ID list, idle-worker list
  P_LOW     done history (recent results)
  P_FOOTER  separators, read-only footer
Lower tiers collapse first with explicit "(collapsed)" markers; if critical
content cannot fit, a visible ⚠ HEIGHT OVERFLOW warning is shown instead of
silent clipping. Continuous TTY output appends no scrolling newline.

Auto-refreshes every 5 s (unchanged). Ctrl-C/SIGTERM exits cleanly.
Usage: tools/monitor/pool_mon.py [--once] [--refresh S] [--width C] [--height R]
       tools/monitor/pool.sh  ... (compatibility wrapper, identical behavior)
"""

import json
import os
import sys
import time

import monitor_kit as kit
from monitor_kit import (BOLD, CYAN, DIM, GREEN, RED, YELLOW, Block, KEEP,
                         P_FOOTER, P_LOW, P_NORMAL, Line)

REPO = kit.default_repo()
REFRESH = 5.0
QUEUE_SHOWN = 8
DONE_SHOWN = 4


def _load_jobs(dirpath):
    """Return [(job_id, job_dict)] sorted by id; unreadable entries skipped."""
    out = []
    try:
        names = sorted(os.listdir(dirpath))
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(dirpath, name)) as f:
                job = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        out.append((name[:-5], job))
    return out


def _daemon_state(pool_dir):
    """Return (text, color) for the pool daemon (signal-0 check, read-only)."""
    try:
        with open(os.path.join(pool_dir, "daemon.pid")) as f:
            pid = int(f.read().strip())
        os.kill(pid, 0)
        return f"up (pid {pid})", GREEN
    except (OSError, ValueError):
        return "DOWN", RED


def _metric_of(job):
    m = job.get("metrics") or {}
    for key in ("val_nll", "val_action_ce", "acc", "num_steps"):
        if m.get(key) is not None:
            return f"{key}={m[key]}"
    return ""


def build_frame(width, color_on, now=None, height=None, refresh=REFRESH, repo=REPO):
    now = now if now is not None else time.time()
    pool = os.path.join(repo, "pool")
    queue = _load_jobs(os.path.join(pool, "queue"))
    done = _load_jobs(os.path.join(pool, "done"))
    done.sort(key=lambda kv: kv[1].get("finished") or 0, reverse=True)  # newest first

    claimed = []  # [(worker, [(job_id, job)])]
    claimed_dir = os.path.join(pool, "claimed")
    try:
        workers = sorted(os.listdir(claimed_dir))
    except OSError:
        workers = []
    for w in workers:
        wdir = os.path.join(claimed_dir, w)
        if os.path.isdir(wdir):
            claimed.append((w, _load_jobs(wdir)))
    busy = [(w, jobs) for w, jobs in claimed if jobs]
    idle = [w for w, jobs in claimed if not jobs]
    n_claimed = sum(len(jobs) for _, jobs in claimed)
    daemon_txt, daemon_color = _daemon_state(pool)

    blocks = []
    blocks.append(Block(KEEP, [kit.title("=== M5 POOL STATUS ===", now, refresh, color_on)]))

    # Summary counts — KEEP. All four values on ONE short line so none of them
    # is truncated away at narrow quadrant widths (live-review finding: the
    # old combined line ended at "done:…" at 80 cols, hiding done/daemon).
    summary = Line()
    summary.add(f"queue: {len(queue)}", YELLOW)
    summary.add(f"  claimed: {n_claimed}", GREEN)
    summary.add(f"  done: {len(done)}", CYAN)
    summary.add("  daemon: ", DIM)
    summary.add(daemon_txt, daemon_color)
    blocks.append(Block(KEEP, [summary]))
    # Per-worker claim detail is lower priority (IDs themselves are KEEP in the
    # CLAIMED block below) and gets its own line so it cannot push done/daemon
    # off the summary line.
    if busy:
        detail = Line().add("workers: ", DIM)
        detail.add(" ".join(f"{w}:{len(jobs)}" for w, jobs in busy), DIM)
        blocks.append(Block(P_NORMAL, [detail], [detail]))
    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))

    # Claimed workers + job IDs — KEEP (minimum preserved content)
    if busy:
        full = [Line().add(f"CLAIMED ({n_claimed}):", BOLD)]
        compact = [Line().add(f"CLAIMED ({n_claimed}):", BOLD)]
        for w, jobs in busy:
            ids = ", ".join(jid for jid, _ in jobs)
            desc = str(jobs[0][1].get("desc", "") or "")
            full.append(Line().add(f"  {w}: ").add(ids, GREEN)
                        .add("  " + kit.trunc(desc, max(10, width - 40)), DIM))
            compact.append(Line().add(f"  {w}: ", DIM).add(ids, GREEN))
        blocks.append(Block(KEEP, full, compact))
    if idle:
        line = Line().add(f"  idle workers: {', '.join(idle)}", DIM)
        blocks.append(Block(P_NORMAL, [line], [line]))

    # Queued job IDs — P_NORMAL
    if queue:
        full = [Line().add(f"QUEUE ({len(queue)}):", BOLD)]
        for jid, job in queue[:QUEUE_SHOWN]:
            desc = str(job.get("desc", "") or "")
            full.append(Line().add(f"  {jid} ").add(kit.trunc(desc, max(10, width - 16)), DIM))
        if len(queue) > QUEUE_SHOWN:
            full.append(Line().add(f"  … (+{len(queue) - QUEUE_SHOWN} more queued)", DIM))
        ids = [jid for jid, _ in queue]
        shown = ids[:6]
        compact = [Line().add(f"QUEUE ({len(queue)}): ", BOLD)
                   .add(", ".join(shown) + (" …" if len(ids) > 6 else ""), DIM)]
        blocks.append(Block(P_NORMAL, full, compact))
    else:
        line = Line().add("QUEUE (0): (empty)", DIM)
        blocks.append(Block(P_NORMAL, [line], [line]))

    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))

    # Done history — P_LOW (collapses first)
    if done:
        full = [Line().add(f"DONE ({len(done)}) — newest first:", BOLD)]
        for jid, job in done[:DONE_SHOWN]:
            full.append(Line().add(f"  {jid} ")
                        .add(f"[{job.get('worker', '?')}] ", DIM)
                        .add(_metric_of(job) + "  ", GREEN)
                        .add(kit.trunc(str(job.get("desc", "") or ""), max(10, width - 44)), DIM))
        if len(done) > DONE_SHOWN:
            full.append(Line().add(f"  … ({len(done) - DONE_SHOWN} older results collapsed)", DIM))
        jid, job = done[0]
        ln = Line().add(f"DONE ({len(done)}): ", BOLD).add(f"latest {jid} ", GREEN)
        ln.add(_metric_of(job) + "  ", DIM)
        suffix = " (history collapsed)"
        # measured budget so the description never double-truncates ("……")
        budget = max(8, width - kit.vlen(ln) - len(suffix) - 1)
        ln.add(kit.trunc(str(job.get("desc", "") or ""), budget), DIM).add(suffix, DIM)
        blocks.append(Block(P_LOW, full, [ln]))
    else:
        blocks.append(Block(P_LOW, [Line().add("DONE (0): (empty)", DIM)], []))

    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))
    blocks.append(Block(P_FOOTER, [Line().add(
        f"read-only monitor · repo: {repo} · Ctrl-C to exit", DIM)], []))
    return "\n".join(kit.fit_blocks(blocks, width, color_on, height))


def main(argv=None):
    return kit.run_monitor("pool", build_frame, argv, default_refresh=REFRESH,
                           description="Job pool monitor (read-only, height-aware).")


if __name__ == "__main__":
    sys.exit(main())
