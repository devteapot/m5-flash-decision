#!/usr/bin/env python3
"""jobs.py — experiment-progress board for the m5-flash-decision pool.

READ-ONLY: reads pool/claimed/<worker>/<id>.json, pool/logs/<id>.log, and
pool/done/<id>.json. For every claimed (active) job it shows: job id, worker,
short desc, step/max-steps, progress %, current-attempt train time, wall
elapsed since job start, projected total at current pace, and preemption count.
A small latest-completed summary adds the completed count, newest finished
job's steps and current-v2 validation metrics strictly as descriptive data,
not a cross-run ranking. Non-v2 records show no quality metric.

Notes on semantics (verified against pool logs + reviews/ALERTS.md):
  * A Modal preemption restarts training FROM STEP 0 (checkpoint holds model
    params only). The log appends all attempts; the LATEST "step N (X.Xs)"
    line is the current attempt's progress, and (X.Xs) is that attempt's
    cumulative train time.
  * projected total = (X.Xs / N) * max_steps  — the same pace math
    reviews/ALERTS.md uses ("124.4 ms/step -> projects ~4778 s").
  * max_steps is parsed from the job's --extra ("--max-steps N"), falling
    back to the log's command line, then to the canonical 38400.
  * Wall elapsed is measured from the log's run_tag header (UTC) / file
    birth time, so queue wait is NOT counted as job elapsed.

Auto-refreshes in place every 5 s. Ctrl-C (or SIGTERM) exits cleanly.
Usage: tools/monitor/jobs.py [--once] [--refresh S] [--width C] [--height R]
       (from anywhere; repo root is derived, M5_MONITOR_REPO overrides it for tests)
"""

import argparse
import json
import math
import os
import re
import shutil
import signal
import sys
import time
from datetime import datetime, timezone

import monitor_kit as kit
from monitor_kit import Block, KEEP, P_FOOTER, P_NORMAL, Line

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Test/pty hook; normal dashboard use derives the repo from this file.
REPO = os.environ.get("M5_MONITOR_REPO") or os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", ".."))
POOL = os.path.join(REPO, "pool")
CLAIMED = os.path.join(POOL, "claimed")
QUEUE = os.path.join(POOL, "queue")
LOGS = os.path.join(POOL, "logs")

REFRESH = 5
DEFAULT_MAX_STEPS = 38400
DONE_V2_METRICS = ("val_nll", "val_brier", "val_kl", "val_acc", "val_ece")

STEP_RX = re.compile(r"step (\d+) \(([\d.]+)s\)")
CMD_RX = re.compile(r"^(?:\[modal\] )?command: cmake.*$", re.M)
RUNTAG_RX = re.compile(r"^run_tag: (\d{8})-(\d{6})-", re.M)
MAXSTEPS_RX = re.compile(r"--max-steps\s+(\d+)")

# ANSI
CLR = "\033[2J\033[H"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"


def fmt_dur(seconds):
    """Format seconds as a compact duration string."""
    if seconds is None:
        return "-"
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


def job_start_epoch(log_path, job):
    """Best-effort epoch of when the job actually started running.

    Priority: run_tag header in the log (UTC) -> log file birth time
    (stat %W) -> job 'submitted' (includes queue wait; last resort).
    """
    try:
        with open(log_path, errors="replace") as f:
            head = f.read(4096)
        m = RUNTAG_RX.search(head)
        if m:
            dt = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
            return dt.replace(tzinfo=timezone.utc).timestamp()
    except (OSError, ValueError):
        pass
    try:
        with open(os.devnull, "w") as devnull:
            import subprocess
            out = subprocess.run(["stat", "-c", "%W", log_path],
                                 capture_output=True, text=True,
                                 stdout=subprocess.PIPE, stderr=devnull,
                                 timeout=5).stdout.strip()
        birth = float(out)
        if birth > 0:
            return birth
    except Exception:
        pass
    try:
        return float(job.get("submitted"))
    except (TypeError, ValueError):
        return None


def parse_job_log(log_path):
    """Read one job log; return latest-step / attempt / preemption info."""
    info = {
        "exists": False, "step": None, "step_train_s": None,
        "attempts": 0, "preemptions": 0, "max_steps_cmd": None,
        "restarting": False,
    }
    try:
        with open(log_path, errors="replace") as f:
            text = f.read()
    except OSError:
        return info
    info["exists"] = True
    info["preemptions"] = sum(1 for line in text.splitlines()
                              if "preemption" in line.lower())

    cmds = list(CMD_RX.finditer(text))
    # Attempt 1 logs the command twice (local echo + "[modal]" remote echo),
    # so counting command lines overcounts; each preemption implies exactly
    # one restart instead.
    info["attempts"] = info["preemptions"] + 1
    last_cmd_pos = cmds[-1].start() if cmds else -1
    if cmds:
        m = MAXSTEPS_RX.search(cmds[-1].group(0))
        if m:
            info["max_steps_cmd"] = int(m.group(1))

    steps = list(STEP_RX.finditer(text))
    if steps:
        last = steps[-1]
        info["step"] = int(last.group(1))
        info["step_train_s"] = float(last.group(2))
        # A fresh "command: cmake" line after the last step line means a new
        # attempt is building and the step counter has reset to 0.
        info["restarting"] = last_cmd_pos > last.start()
    elif cmds:
        info["restarting"] = True  # building first attempt, no steps yet
    return info


def load_claimed(claimed_dir=CLAIMED):
    """Return [(worker, job_dict), ...] for every claimed job, sorted."""
    out = []
    if not os.path.isdir(claimed_dir):
        return out
    for worker in sorted(os.listdir(claimed_dir)):
        wdir = os.path.join(claimed_dir, worker)
        if not os.path.isdir(wdir):
            continue
        for fname in sorted(os.listdir(wdir)):
            if not fname.endswith(".json"):
                continue
            try:
                with open(os.path.join(wdir, fname)) as f:
                    job = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            out.append((worker, job))
    return out


def load_done(done_dir):
    """Return [(job_id, job_dict), ...] newest finished first.

    Unreadable/malformed entries are skipped.  A missing or invalid finished
    timestamp sorts as zero rather than hiding an otherwise valid result.
    """
    out = []
    try:
        names = sorted(os.listdir(done_dir))
    except OSError:
        return out
    for name in names:
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(done_dir, name)) as f:
                job = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(job, dict):
            continue
        try:
            finished = float(job.get("finished") or 0)
        except (TypeError, ValueError):
            finished = 0.0
        if not math.isfinite(finished):
            finished = 0.0
        out.append((finished, name[:-5], job))
    out.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(jid, job) for _finished, jid, job in out]


def _done_metric(job, key):
    """Return a finite numeric done metric, or None for missing/bad values."""
    metrics = job.get("metrics") or {}
    if not isinstance(metrics, dict):
        return None
    value = metrics.get(key)
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def done_summary_lines(done):
    """Return descriptive latest-completed lines; never rank across runs."""
    if not done:
        return [Line().add("DONE 0 · no completed jobs", DIM)]

    latest_id, latest = done[0]
    latest_id = str(latest.get("id") or latest_id)
    steps = _done_metric(latest, "num_steps")
    head = Line().add(f"DONE {len(done)} · LATEST {latest_id}", BOLD)
    details = [f"{steps:g} steps" if steps is not None else "steps=?", "not ranked"]
    if latest.get("status"):
        details.append(f"status={latest['status']}")
    head.add(" · " + " · ".join(details), DIM)

    metrics = []
    for key in DONE_V2_METRICS:
        value = _done_metric(latest, key)
        if value is not None:
            metrics.append(f"{key}={value:.6f}")
    if metrics:
        detail = Line().add("  descriptive current-v2: ", DIM).add(" · ".join(metrics))
    else:
        detail = Line().add("  descriptive: no current-v2 quality metrics", DIM)
    return [head, detail]


def trunc(s, n):
    s = s or ""
    if n <= 0:
        return ""
    return s if len(s) <= n else s[: max(0, n - 1)] + "…"


def build_frame(width, color_on=True, now=None, height=None, refresh=REFRESH, repo=REPO):
    """Build one bounded frame, with an explicit narrow layout below 80 cols.

    The wide layout retains the original single-row active-job table.  At
    narrow pane widths each active job uses two KEEP rows (identity/progress
    and timing/preemptions), plus an optional lower-priority description row;
    no fixed-width table is allowed to wrap in the terminal.
    """
    now = time.time() if now is None else now
    pool = os.path.join(repo, "pool")
    claimed_dir = os.path.join(pool, "claimed")
    queue_dir = os.path.join(pool, "queue")
    logs_dir = os.path.join(pool, "logs")
    claimed = load_claimed(claimed_dir)
    done = load_done(os.path.join(pool, "done"))
    try:
        q_count = len([f for f in os.listdir(queue_dir) if f.endswith(".json")])
    except OSError:
        q_count = 0

    narrow = width < 80
    title_text = ("=== M5 ACTIVE JOBS ===" if narrow else
                  "=== M5 POOL — ACTIVE JOB PROGRESS ===")
    blocks = [Block(KEEP, [kit.title(title_text, now, refresh, color_on)])]
    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))

    # Fixed columns in the original wide table; DESC takes the remainder.
    header_plain = (f"{'JOB':8s} {'WORKER':7s} {'STEP/MAX':13s} {'%':>5s} "
                    f"{'TRAIN':>7s} {'ELAPSED':>7s} {'PROJ':>7s} {'PRE':>3s}  DESC")
    fixed_w = len(header_plain) - len("DESC")
    if narrow:
        blocks.append(Block(P_NORMAL, [
            Line().add(f"{'JOB':8s} {'WORKER':7s} {'STEP/MAX':13s} {'%':>5s} STATE", BOLD),
            Line().add("  TRAIN   ELAPSED     PROJ PRE", DIM),
        ], [
            Line().add(f"{'JOB':8s} {'WORKER':7s} {'STEP/MAX':13s} {'%':>5s} STATE", BOLD),
        ]))
    else:
        blocks.append(Block(P_NORMAL, [Line().add(header_plain, BOLD)],
                            [Line().add(header_plain, BOLD)]))

    if not claimed:
        blocks.append(Block(KEEP, [Line().add("(no claimed jobs — all workers idle)", DIM)]))
    else:
        workers_busy = set()
        for worker, job in claimed:
            workers_busy.add(worker)
            jid = str(job.get("id", "?"))
            desc = str(job.get("desc", "") or "")
            extra = str(job.get("extra", "") or "")
            log_path = os.path.join(logs_dir, jid + ".log")
            info = parse_job_log(log_path)

            max_steps = DEFAULT_MAX_STEPS
            m = MAXSTEPS_RX.search(extra)
            if m:
                max_steps = int(m.group(1))
            elif info["max_steps_cmd"]:
                max_steps = info["max_steps_cmd"]

            start = job_start_epoch(log_path, job)
            wall = (now - start) if start else None
            state_plain = ""
            if not info["exists"]:
                state_plain = "[no log]"
                step_s, pct_plain, train_s, proj_plain = "-", "-", "-", "-"
                pre_plain = "0"
            elif info["step"] is None:
                state_plain = "[build]"
                step_s, pct_plain, train_s, proj_plain = f"-/{max_steps}", "-", "-", "-"
                pre_plain = str(info["preemptions"])
            elif info["restarting"]:
                state_plain = "[restart]"
                step_s, pct_plain, train_s, proj_plain = f"0/{max_steps}", "0.0%", "-", "-"
                pre_plain = str(info["preemptions"])
            else:
                step = info["step"]
                train = info["step_train_s"]
                pct = 100.0 * step / max_steps if max_steps else 0.0
                proj = (train / step) * max_steps if step else None
                step_s = f"{step}/{max_steps}"
                pct_plain = f"{pct:.1f}%"
                train_s = fmt_dur(train)
                proj_plain = fmt_dur(proj) + ("*" if info["preemptions"] else "")
                pre_plain = str(info["preemptions"])
            elapsed_s = fmt_dur(wall)

            if narrow:
                # Every original active-row value remains visible: identity,
                # step/max, %, train, elapsed, projected total and preemptions.
                first = Line().add(f"{jid:8.8s} {worker:7.7s} {step_s:13.13s} ")
                first.add(f"{pct_plain:>5.5s}", GREEN if pct_plain.endswith("%") and
                          float(pct_plain.rstrip("%")) >= 90.0 else None)
                if state_plain:
                    first.add(" " + state_plain, YELLOW if state_plain != "[restart]" else RED)
                second = Line().add(
                    f"  train {train_s:>7.7s} elapsed {elapsed_s:>7.7s} "
                    f"proj {proj_plain:>7.7s} pre ", DIM)
                second.add(f"{pre_plain:>3.3s}", RED if pre_plain not in ("0", "-") else None)
                full = [first, second]
                if desc:
                    full.append(Line().add("  desc: ", DIM).add(
                        kit.trunc(desc, max(0, width - 8)), DIM))
                blocks.append(Block(KEEP, full, [first, second]))
            else:
                # Pad plain text before adding color so ANSI never disturbs
                # the original wide table's alignment.
                row = Line().add(f"{jid:8.8s} {worker:7.7s} {step_s:13.13s} ")
                row.add(f"{pct_plain:>5.5s} ", GREEN if pct_plain.endswith("%") and
                        float(pct_plain.rstrip("%")) >= 90.0 else None)
                row.add(f"{train_s:>7.7s} {elapsed_s:>7.7s} {proj_plain:>7.7s} ")
                row.add(f"{pre_plain:>3.3s}  ", RED if pre_plain not in ("0", "-") else None)
                if state_plain:
                    row.add(state_plain + " ", YELLOW if state_plain != "[restart]" else RED)
                desc_w = max(0, width - fixed_w - len(state_plain) - 1)
                row.add(kit.trunc(desc, desc_w), DIM)
                blocks.append(Block(KEEP, [row], [row]))

        idle = []
        if os.path.isdir(claimed_dir):
            for worker in sorted(os.listdir(claimed_dir)):
                if (os.path.isdir(os.path.join(claimed_dir, worker))
                        and worker not in workers_busy):
                    idle.append(worker)
        foot = Line().add(f"queue: {q_count} waiting · active: {len(claimed)}", DIM)
        foot.add(f" · idle workers: {', '.join(idle) if idle else 'none'}", DIM)
        compact_foot = Line().add(f"queue: {q_count} · active: {len(claimed)}", DIM)
        blocks.append(Block(P_NORMAL, [Line(), foot], [compact_foot]))

    # Completed experiments are lower priority than every active row.  The
    # existing fitter drops this small summary before active progress when a
    # pane is short; no pane wiring or layout code changes are needed.
    blocks.append(Block(P_NORMAL, done_summary_lines(done)))

    blocks.append(Block(P_FOOTER, [
        Line().add("TRAIN/PROJ = current attempt (a preemption restarts from step 0); "
                   "PROJ = pace × max_steps", DIM),
        Line().add("* = preemptions so far · ELAPSED = wall since job start "
                   "(incl. build + stalls)", DIM),
        Line().add(f"read-only monitor · repo: {repo} · Ctrl-C to exit", DIM),
    ], []))
    return "\n".join(kit.fit_blocks(blocks, width, color_on, height))


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Active-job progress monitor for the m5 pool (read-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--once", action="store_true", help="print one frame and exit")
    p.add_argument("--refresh", type=float, default=REFRESH, metavar="SECONDS",
                   help="auto-refresh interval")
    p.add_argument("--width", type=int, default=None, metavar="COLUMNS",
                   help="override terminal width (default: detected, clamped 40–140)")
    p.add_argument("--height", type=int, default=None, metavar="ROWS",
                   help="compact output to ROWS rows; 0 = full output")
    args = p.parse_args(argv)
    if args.refresh <= 0:
        p.error("--refresh must be > 0")
    if args.width is not None and args.width < 40:
        p.error("--width must be >= 40")
    if args.height is not None and args.height < 0:
        p.error("--height must be >= 0 (0 = full output)")
    return args


# Keep the same writer semantics as the shared monitors, while retaining a
# module-level name for focused tests and callers.
write_frame = kit.write_frame


def main(argv=None):
    args = parse_args(argv)

    def _term(_sig, _frm):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    color_on = sys.stdout.isatty()

    def cur_width():
        if args.width is not None:
            return args.width
        try:
            return max(40, min(shutil.get_terminal_size((100, 30)).columns, 140))
        except Exception:
            return 100

    def cur_height():
        if args.height is not None:
            return args.height if args.height > 0 else None
        if not color_on:
            return None
        try:
            return shutil.get_terminal_size((100, 30)).lines
        except Exception:
            return None

    try:
        while True:
            frame = build_frame(cur_width(), color_on, refresh=args.refresh,
                                height=cur_height())
            if args.once:
                write_frame(sys.stdout, frame, color_on, once=True)
                return 0
            write_frame(sys.stdout, frame, color_on, once=False)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        sys.stdout.write(f"\n{DIM if color_on else ''}jobs monitor stopped"
                         f"{RESET if color_on else ''}\n")
        sys.stdout.flush()
        return 0


if __name__ == "__main__":
    sys.exit(main())
