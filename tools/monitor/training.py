#!/usr/bin/env python3
"""training.py — live training-curve monitor for the m5-flash-decision pool.

READ-ONLY: reads pool/claimed/<worker>/<id>.json and pool/logs/<id>.log.
For every claimed (active) job it shows: job/worker, step/max and progress,
latest train_nll / train_brier, recent-window mean NLL and trend (both over
the last WINDOW=10 current-attempt samples), a compact sparkline of the last
N NLL samples (N = the spark column width, 6–24 depending on terminal width;
newest sample at the right, dim · pads missing samples), current-attempt
pace and ETA, and the preemption count. The footer states these window sizes
exactly and shows the queued count and idle workers; jobs with no log yet,
still building, or restarting after a preemption are tagged in STATE.

Current-attempt semantics (verified against real pool logs):
  * A Modal preemption restarts training FROM STEP 0 and appends to the same
    log. A new attempt is announced by a "command: cmake ..." line (local
    echo and/or "[modal] command: ..." remote echo); a step counter that
    decreases without a command marker also starts a new attempt.
  * Sparklines, "latest" values, mean, trend, pace and ETA are computed from
    the CURRENT attempt only — pre-preemption losses are never mixed in.
  * Only fully-formed metric lines are parsed:
        step 3000 (376.3s): train_nll=0.5695 train_brier=0.0294
    Torn/half-written or malformed lines are skipped (the whole log is
    re-read every refresh, so a torn line heals itself on the next pass).
  * A restart with no new samples yet shows STATE=restart with an empty
    curve; a first attempt with no samples yet shows STATE=build.

Auto-refreshes in place every 5 s. Ctrl-C (or SIGTERM) exits cleanly.
Color is used only when stdout is a TTY, so piped/--once output is plain.
In continuous TTY mode each frame is written as CLR + frame with no trailing
newline, so an exact-terminal-height frame cannot scroll old titles into
scrollback; --once and piped output keep the trailing newline.

Usage:
  tools/monitor/training.py                      # live monitor (from anywhere)
  tools/monitor/training.py --once               # single frame, then exit
  tools/monitor/training.py --once --width 120   # fixed-width single frame
  tools/monitor/training.py --refresh 2          # faster refresh
"""

import argparse
import json
import os
import re
import shutil
import signal
import sys
import time
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# M5_MONITOR_REPO overrides the repo root (testing hook for pty integration
# tests); defaults to the repo containing this script.
REPO = os.environ.get("M5_MONITOR_REPO") or os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", ".."))
POOL = os.path.join(REPO, "pool")
CLAIMED = os.path.join(POOL, "claimed")
QUEUE = os.path.join(POOL, "queue")
LOGS = os.path.join(POOL, "logs")

DEFAULT_REFRESH = 5.0
DEFAULT_MAX_STEPS = 38400
WINDOW = 10          # recent-window size for MEAN / TREND
SPARK_MIN = 6
SPARK_MAX = 24
TREND_EPS = 0.005    # |delta| below this renders as "→"

# A valid metric line, anchored at both ends so torn lines never match.
METRIC_RX = re.compile(
    r"^\s*step (\d+) \((\d+(?:\.\d+)?)s\):\s*"
    r"train_nll=(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s+"
    r"train_brier=(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$")
# Attempt restart marker: local echo ("command: cmake ...") or Modal remote
# echo ("[modal] command: cmake ...").
CMD_RX = re.compile(r"^\s*(?:\[modal\]\s+)?command:\s+cmake\b")
MAXSTEPS_RX = re.compile(r"--max-steps\s+(\d+)")

# ANSI (only emitted when color is enabled)
CLR = "\033[2J\033[H"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"

SPARK_CHARS = "▁▂▃▄▅▆▇█"


def write_frame(stream, frame, color_on, once):
    """Emit one frame to `stream`.

    Continuous TTY mode writes CLR + frame with NO trailing newline: when the
    frame is exactly the terminal height, a trailing newline would scroll the
    bottom row and push one old title line into scrollback every refresh
    cycle. `--once` and non-TTY streams keep the trailing newline (it is the
    frame separator there and nothing can scroll).
    """
    if once or not color_on:
        stream.write(frame + "\n")
    else:
        stream.write(CLR + frame)
    stream.flush()


class Line:
    """One output line built from (text, color) segments.

    Truncation happens on the PLAIN text, so ANSI codes never disturb
    visible alignment and one long field cannot break the row layout.
    """

    def __init__(self):
        self.segs = []

    def add(self, text, color=None):
        self.segs.append((str(text), color))
        return self

    def visible_len(self):
        return sum(len(t) for t, _ in self.segs)

    def render(self, width, color_on):
        out = []
        remaining = width
        for text, color in self.segs:
            if remaining <= 0:
                break
            if len(text) > remaining:
                text = text[: max(0, remaining - 1)] + "…"
            remaining -= len(text)
            if color and color_on:
                out.append(color + text + RESET)
            else:
                out.append(text)
        return "".join(out)


def fit(s, w):
    """Truncate/pad plain text to exactly w visible characters."""
    s = str(s)
    return s[:w].ljust(w) if len(s) > w else s.ljust(w)


def fmt_dur(seconds):
    """Format seconds as a compact duration string (max ~6 chars)."""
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


def parse_log(log_path):
    """Read one job log; return current-attempt curve + attempt metadata.

    Returns a dict with:
      exists        log file readable
      preemptions   lines mentioning "preemption" (Modal restart notices)
      samples       [(step, train_s, nll, brier), ...] CURRENT attempt only
      ever_samples  valid metric lines seen across ALL attempts
      attempts      1 + number of detected attempt boundaries
      restarting    a command marker appears after the last metric sample
      max_steps_cmd --max-steps parsed from the last command line (or None)
    """
    info = {"exists": False, "preemptions": 0, "samples": [], "ever_samples": 0,
            "attempts": 1, "restarting": False, "max_steps_cmd": None}
    try:
        with open(log_path, errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return info
    info["exists"] = True

    samples = []
    prev_step = None
    last_cmd_idx = -1
    last_sample_idx = -1
    for idx, line in enumerate(lines):
        if "preemption" in line.lower():
            info["preemptions"] += 1
        if CMD_RX.match(line):
            last_cmd_idx = idx
            m = MAXSTEPS_RX.search(line)
            if m:
                info["max_steps_cmd"] = int(m.group(1))
            # A command marker starts a new attempt. The first attempt echoes
            # the command twice (local + [modal]) BEFORE any steps, so only
            # count a boundary when a curve is actually in progress.
            if samples or prev_step is not None:
                samples = []
                prev_step = None
                info["attempts"] += 1
            continue
        m = METRIC_RX.match(line)
        if not m:
            continue  # torn / malformed / unrelated line — skip
        step = int(m.group(1))
        train_s = float(m.group(2))
        nll = float(m.group(3))
        brier = float(m.group(4))
        if prev_step is not None and step < prev_step:
            # Step counter reset without a command marker → new attempt.
            samples = []
            info["attempts"] += 1
        samples.append((step, train_s, nll, brier))
        prev_step = step
        last_sample_idx = idx
        info["ever_samples"] += 1

    info["samples"] = samples
    info["restarting"] = last_cmd_idx > last_sample_idx
    return info


def classify_state(info):
    """Return 'no-log' | 'build' | 'restart' | 'running'."""
    if not info["exists"]:
        return "no-log"
    if info["samples"]:
        return "running"
    if info["ever_samples"] or info["preemptions"]:
        return "restart"   # prior attempt(s) existed; new one has no samples yet
    return "build"         # first attempt still starting up


def sparkline(values, width):
    """Render up to `width` recent values as a Unicode sparkline.

    Right-aligned: the most recent sample is the last character; missing
    samples on the left are padded with dim dots by the caller.
    """
    if not values or width <= 0:
        return ""
    vals = values[-width:]
    lo, hi = min(vals), max(vals)
    if hi <= lo:
        return SPARK_CHARS[3] * len(vals)  # flat line → mid block
    span = hi - lo
    out = []
    for v in vals:
        idx = int((v - lo) / span * (len(SPARK_CHARS) - 1) + 0.5)
        out.append(SPARK_CHARS[max(0, min(len(SPARK_CHARS) - 1, idx))])
    return "".join(out)


def trend_of(samples, window=WINDOW):
    """Return (arrow, delta) comparing the two halves of the recent window.

    arrow is '↓' (improving), '↑' (worsening) or '→' (flat); delta is the
    mean-NLL change (second half minus first half). Returns (None, None)
    when there are too few samples.
    """
    vals = [s[2] for s in samples[-window:]]
    if len(vals) < 4:
        return None, None
    half = len(vals) // 2
    first, second = vals[:half], vals[half:]
    delta = (sum(second) / len(second)) - (sum(first) / len(first))
    if delta <= -TREND_EPS:
        return "↓", delta
    if delta >= TREND_EPS:
        return "↑", delta
    return "→", delta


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


def count_queue(queue_dir=QUEUE):
    try:
        return len([f for f in os.listdir(queue_dir) if f.endswith(".json")])
    except OSError:
        return 0


# Column layout: (header, visible width). SPARK width is computed per frame;
# DESC takes whatever remains (dropped when narrower than 8 columns).
COLS_LEFT = [("JOB", 8), ("WORKER", 7), ("STEP/MAX", 12), ("%", 5),
             ("NLL", 6), ("BRIER", 6), ("MEAN", 6), ("TREND", 6)]
COLS_RIGHT = [("PACE", 6), ("ETA", 6), ("PRE", 3), ("STATE", 8)]
DESC_MIN = 8


def layout_widths(width):
    """Return (spark_w, desc_w) for the given terminal width."""
    fixed = (sum(w for _, w in COLS_LEFT) + sum(w for _, w in COLS_RIGHT)
             + len(COLS_LEFT) + len(COLS_RIGHT) + 1)  # +1: extra gap before DESC
    remaining = width - fixed
    # Reserve ~16 columns for DESC when width allows; SPARK absorbs the rest.
    spark_w = min(SPARK_MAX, max(SPARK_MIN, remaining - 17))
    desc_w = remaining - spark_w - 1
    if desc_w < DESC_MIN:
        desc_w = 0
        spark_w = min(SPARK_MAX, max(SPARK_MIN, remaining - 1))
    return max(0, spark_w), max(0, desc_w)


def build_frame(width, color_on, now=None, refresh=DEFAULT_REFRESH, repo=REPO):
    """Build one full frame (string) for the given visible width."""
    now = now if now is not None else time.time()
    pool = os.path.join(repo, "pool")
    claimed_dir = os.path.join(pool, "claimed")
    queue_dir = os.path.join(pool, "queue")
    logs_dir = os.path.join(pool, "logs")
    spark_w, desc_w = layout_widths(width)

    def paint(line):
        return line.render(width, color_on)

    lines = []
    head = Line()
    head.add("=== M5 POOL — TRAINING CURVES (current attempt) ===", BOLD + CYAN if color_on else None)
    head.add(f"  {datetime.fromtimestamp(now).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}")
    head.add(f" (refresh {refresh:g}s)", DIM)
    lines.append(paint(head))
    lines.append(paint(Line().add("─" * min(width, 100), DIM)))

    # Header row (plain text padded to the same widths as data rows).
    header = Line()
    for name, w in COLS_LEFT:
        header.add(f"{name:>{w}} " if name == "%" else f"{name:{w}} ")
    if spark_w:
        header.add(f"{'SPARK':{spark_w}} ")
    for name, w in COLS_RIGHT:
        header.add(f"{name:>{w}} " if name == "PRE" else f"{name:{w}} ")
    if desc_w:
        header.add(" DESC")
    lines.append(paint(Line().add(header.render(width, False), BOLD)))

    claimed = load_claimed(claimed_dir)
    q_count = count_queue(queue_dir)

    if not claimed:
        lines.append(paint(Line().add("(no claimed jobs — all workers idle)", DIM)))
    else:
        workers_busy = set()
        for worker, job in claimed:
            workers_busy.add(worker)
            jid = str(job.get("id", "?"))
            desc = str(job.get("desc", "") or "")
            extra = str(job.get("extra", "") or "")
            info = parse_log(os.path.join(logs_dir, jid + ".log"))
            state = classify_state(info)

            max_steps = DEFAULT_MAX_STEPS
            m = MAXSTEPS_RX.search(extra)
            if m:
                max_steps = int(m.group(1))
            elif info["max_steps_cmd"]:
                max_steps = info["max_steps_cmd"]

            samples = info["samples"]
            row = Line()
            row.add(f"{jid:8.8s} ")
            row.add(f"{worker:7.7s} ")

            if state == "running":
                step, train_s, nll, brier = samples[-1]
                pct = 100.0 * step / max_steps if max_steps else 0.0
                pace_ms = (train_s / step * 1000.0) if step else None
                eta = ((max_steps - step) * (train_s / step)) if step else None
                mean_vals = [s[2] for s in samples[-WINDOW:]]
                mean_nll = sum(mean_vals) / len(mean_vals)
                arrow, delta = trend_of(samples)

                row.add(fit(f"{step}/{max_steps}", 12) + " ")
                pct_s = f"{pct:.1f}"
                row.add(f"{pct_s:>5.5s} ", GREEN if pct >= 90.0 else None)
                row.add(fit(f"{nll:.4f}", 6) + " ")
                row.add(fit(f"{brier:.4f}", 6) + " ")
                row.add(fit(f"{mean_nll:.4f}", 6) + " ")
                if arrow:
                    tcolor = GREEN if arrow == "↓" else (RED if arrow == "↑" else DIM)
                    row.add(f"{arrow}{abs(delta):.3f}"[:6].ljust(6) + " ", tcolor)
                else:
                    row.add(f"{'-':>6} ")
                spark = sparkline([s[2] for s in samples], spark_w)
                pad = spark_w - len(spark)
                if pad > 0:
                    row.add("·" * pad, DIM)
                row.add(spark, CYAN)
                row.add(" ")
                row.add(f"{f'{pace_ms:.0f}ms' if pace_ms is not None else '-':>6.6s} ")
                row.add(f"{fmt_dur(eta):>6.6s} ")
                row.add(f"{info['preemptions']:>3d} ", RED if info["preemptions"] else None)
                row.add(f"{'a' + str(info['attempts']):8.8s} ", DIM)
            else:
                tag, tcolor = {"no-log": ("no-log", YELLOW),
                               "build": ("build", YELLOW),
                               "restart": ("restart", RED)}[state]
                step_s = f"0/{max_steps}" if state == "restart" else f"-/{max_steps}"
                row.add(fit(step_s, 12) + " ")
                row.add(f"{'-':>5} ")
                row.add(f"{'-':>6} ")
                row.add(f"{'-':>6} ")
                row.add(f"{'-':>6} ")
                row.add(f"{'-':>6} ")
                if spark_w:
                    row.add(" " * spark_w)
                    row.add(" ")
                row.add(f"{'-':>6} ")
                row.add(f"{'-':>6} ")
                row.add(f"{info['preemptions']:>3d} ", RED if info["preemptions"] else None)
                row.add(f"{tag:8.8s} ", tcolor)

            if desc_w:
                row.add(" ")
                if len(desc) > desc_w:
                    desc = desc[: max(0, desc_w - 1)] + "…"
                row.add(desc)
            lines.append(paint(row))

        idle = []
        if os.path.isdir(claimed_dir):
            for worker in sorted(os.listdir(claimed_dir)):
                if os.path.isdir(os.path.join(claimed_dir, worker)) and worker not in workers_busy:
                    idle.append(worker)
        lines.append("")
        foot = Line()
        foot.add(f"queue: {q_count} waiting · active: {len(claimed)}", DIM)
        foot.add(f" · idle workers: {', '.join(idle) if idle else 'none'}", DIM)
        lines.append(paint(foot))

    lines.append(paint(Line().add(
        f"MEAN/TREND = last {WINDOW} current-attempt NLL samples · "
        f"↓ improving · ↑ worsening · → flat", DIM)))
    lines.append(paint(Line().add(
        f"SPARK = last {spark_w} NLL samples at this width "
        f"(newest at right; · = no sample yet)", DIM)))
    lines.append(paint(Line().add(
        "PACE = ms/step this attempt · ETA = (max−step) × pace · "
        "PRE = preemptions (restart from step 0)", DIM)))
    lines.append(paint(Line().add(
        "STATE: aN = attempt N · build/no-log/restart = no current-attempt samples yet", DIM)))
    lines.append(paint(Line().add(f"read-only monitor · repo: {repo} · Ctrl-C to exit", DIM)))
    return "\n".join(lines)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Live training-curve monitor for the m5 pool (read-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--once", action="store_true",
                   help="print a single frame and exit (no refresh loop)")
    p.add_argument("--refresh", type=float, default=DEFAULT_REFRESH, metavar="SECONDS",
                   help="auto-refresh interval")
    p.add_argument("--width", type=int, default=None, metavar="COLUMNS",
                   help="override terminal width (default: detected, clamped 80–200)")
    args = p.parse_args(argv)
    if args.refresh <= 0:
        p.error("--refresh must be > 0")
    if args.width is not None and args.width < 40:
        p.error("--width must be >= 40")
    return args


def main(argv=None):
    args = parse_args(argv)

    def _term(_sig, _frm):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

    color_on = sys.stdout.isatty()
    if args.width is not None:
        width = args.width
    else:
        try:
            width = max(80, min(shutil.get_terminal_size((120, 30)).columns, 200))
        except Exception:
            width = 120

    try:
        while True:
            frame = build_frame(width, color_on, refresh=args.refresh)
            if args.once:
                write_frame(sys.stdout, frame, color_on, once=True)
                return 0
            write_frame(sys.stdout, frame, color_on, once=False)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        sys.stdout.write(f"\n{DIM if color_on else ''}training monitor stopped"
                         f"{RESET if color_on else ''}\n")
        sys.stdout.flush()
        return 0


if __name__ == "__main__":
    sys.exit(main())
