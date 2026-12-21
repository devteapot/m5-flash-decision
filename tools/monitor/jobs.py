#!/usr/bin/env python3
"""jobs.py — per-ACTIVE-job progress board for the m5-flash-decision pool.

READ-ONLY: reads pool/claimed/<worker>/<id>.json and pool/logs/<id>.log.
For every claimed (active) job it shows: job id, worker, short desc,
step/max-steps, progress %, current-attempt train time, wall elapsed since
job start, projected total at current pace, and preemption count.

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
Usage: tools/monitor/jobs.py   (from anywhere; repo root is derived)
"""

import json
import os
import re
import shutil
import signal
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
POOL = os.path.join(REPO, "pool")
CLAIMED = os.path.join(POOL, "claimed")
QUEUE = os.path.join(POOL, "queue")
LOGS = os.path.join(POOL, "logs")

REFRESH = 5
DEFAULT_MAX_STEPS = 38400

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


def load_claimed():
    """Return [(worker, job_dict), ...] for every claimed job, sorted."""
    out = []
    if not os.path.isdir(CLAIMED):
        return out
    for worker in sorted(os.listdir(CLAIMED)):
        wdir = os.path.join(CLAIMED, worker)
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


def trunc(s, n):
    s = s or ""
    if n <= 0:
        return ""
    return s if len(s) <= n else s[: max(0, n - 1)] + "…"


def build_frame(width):
    now = datetime.now().astimezone()
    now_s = time.time()
    lines = []

    title = f"{BOLD}{CYAN}=== M5 POOL — ACTIVE JOB PROGRESS ==={RESET}"
    stamp = f"{DIM}{now.strftime('%Y-%m-%d %H:%M:%S %Z')} (refresh {REFRESH}s){RESET}"
    lines.append(f"{title} {stamp}")
    lines.append(f"{DIM}{'─' * min(width, 78)}{RESET}")

    claimed = load_claimed()
    try:
        q_count = len([f for f in os.listdir(QUEUE) if f.endswith(".json")])
    except OSError:
        q_count = 0

    # Fixed columns; DESC takes the remaining width. Widths below are the
    # VISIBLE widths (ANSI codes are added around already-padded plain text).
    header_plain = (f"{'JOB':8s} {'WORKER':7s} {'STEP/MAX':13s} {'%':>5s} "
                    f"{'TRAIN':>7s} {'ELAPSED':>7s} {'PROJ':>7s} {'PRE':>3s}  DESC")
    fixed_w = len(header_plain) - len("DESC")  # visible width before DESC text
    lines.append(f"{BOLD}{header_plain}{RESET}")

    if not claimed:
        lines.append(f"{DIM}(no claimed jobs — all workers idle){RESET}")
    else:
        workers_busy = set()
        for worker, job in claimed:
            workers_busy.add(worker)
            jid = str(job.get("id", "?"))
            desc = str(job.get("desc", ""))
            extra = str(job.get("extra", "") or "")
            log_path = os.path.join(LOGS, jid + ".log")
            info = parse_job_log(log_path)

            max_steps = DEFAULT_MAX_STEPS
            m = MAXSTEPS_RX.search(extra)
            if m:
                max_steps = int(m.group(1))
            elif info["max_steps_cmd"]:
                max_steps = info["max_steps_cmd"]

            start = job_start_epoch(log_path, job)
            wall = (now_s - start) if start else None

            state_plain = ""
            state_colored = ""
            if not info["exists"]:
                state_plain, state_colored = "[no log yet] ", f"{YELLOW}[no log yet]{RESET} "
                step_s, pct_plain, train_s, proj_plain = "-", "-", "-", "-"
                pre_plain = "0"
            elif info["step"] is None:
                state_plain = "[build] "
                state_colored = f"{YELLOW}[build]{RESET} "
                step_s, pct_plain, train_s, proj_plain = f"-/{max_steps}", "-", "-", "-"
                pre_plain = str(info["preemptions"])
            elif info["restarting"]:
                state_plain = "[restart] "
                state_colored = f"{RED}[restart]{RESET} "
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

            # Pad the PLAIN text first, then wrap in color, so ANSI codes
            # never disturb visible column alignment.
            pct_field = f"{pct_plain:>5s}"
            if pct_plain.endswith("%") and float(pct_plain.rstrip("%")) >= 90.0:
                pct_field = f"{GREEN}{pct_field}{RESET}"
            pre_field = f"{pre_plain:>3s}"
            if pre_plain not in ("0", "-"):
                pre_field = f"{RED}{pre_field}{RESET}"
            elapsed_s = fmt_dur(wall)

            desc_w = width - fixed_w - len(state_plain) - 1
            short = trunc(desc, max(0, desc_w))
            row = (f"{jid:8.8s} {worker:7.7s} {step_s:13.13s} {pct_field} "
                   f"{train_s:>7.7s} {elapsed_s:>7.7s} {proj_plain:>7.7s} {pre_field}  "
                   f"{state_colored}{short}")
            lines.append(row)

        idle = []
        if os.path.isdir(CLAIMED):
            for worker in sorted(os.listdir(CLAIMED)):
                if os.path.isdir(os.path.join(CLAIMED, worker)) and worker not in workers_busy:
                    idle.append(worker)
        lines.append("")
        foot = (f"{DIM}queue: {q_count} waiting · active: {len(claimed)}"
                f" · idle workers: {', '.join(idle) if idle else 'none'}{RESET}")
        lines.append(foot)

    lines.append(f"{DIM}TRAIN/PROJ = current attempt (a preemption restarts from step 0); "
                 f"PROJ = pace × max_steps{RESET}")
    lines.append(f"{DIM}* = preemptions so far · ELAPSED = wall since job start "
                 f"(incl. build + stalls){RESET}")
    lines.append(f"{DIM}read-only monitor · repo: {REPO} · Ctrl-C to exit{RESET}")
    return "\n".join(lines)


def main():
    def _term(_sig, _frm):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

    try:
        size = shutil.get_terminal_size((100, 30))
        width = max(80, min(size.columns, 140))
    except Exception:
        width = 100
    try:
        while True:
            sys.stdout.write(CLR + build_frame(width) + "\n")
            sys.stdout.flush()
            time.sleep(REFRESH)
    except KeyboardInterrupt:
        sys.stdout.write(f"\n{DIM}jobs monitor stopped{RESET}\n")
        sys.stdout.flush()
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
