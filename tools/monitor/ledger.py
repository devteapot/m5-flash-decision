#!/usr/bin/env python3
"""ledger.py — experiment ledger monitor for m5-flash-decision (results-jev.tsv).

READ-ONLY: parses results-jev.tsv (tab-separated: commit, val_nll, val_brier,
val_kl, val_acc, val_ece, latency_ms, steps, status, description) and shows:
  * best val_nll row overall
  * best row per metric (min; val_acc = max)
  * counts by status (keep / discard / diagnostic / inconclusive / crash)
  * the canonical 3-seed reference rows (seed42 / seed123 / seed456 on the
    muon_lr 0.00125 base at 38400 steps) + their mean
  * the last 5 rows, truncated

3-seed reference detection: a row qualifies when steps==38400 and its
description mentions the muon_lr 0.00125 canonical base, is not a
VERDICT/COMBO/weight-decay row, and its OWN seed (first "seed N" mention in
the description — later mentions are cross-references to other rows) is
42/123/456. Verified against the current ledger: picks 3758bb1 seed42
(0.712889), 3758bb1 seed123 (0.731565), f345465 seed456 (0.738213).

Auto-refreshes in place every 10 s. Ctrl-C exits cleanly.
Usage: tools/monitor/ledger.py   (from anywhere; repo root is derived)
"""

import os
import re
import shutil
import signal
import sys
import time
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
TSV = os.path.join(REPO, "results-jev.tsv")

REFRESH = 10
CANONICAL_STEPS = 38400
SEEDS = ("42", "123", "456")

# ANSI
CLR = "\033[2J\033[H"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"

METRICS = [  # (column, better direction)
    ("val_nll", "min"),
    ("val_brier", "min"),
    ("val_kl", "min"),
    ("val_acc", "max"),
    ("val_ece", "min"),
    ("latency_ms", "min"),
]
STATUS_ORDER = ["keep", "discard", "diagnostic", "inconclusive", "crash"]

OWN_SEED_RX = re.compile(r"\bseed[\s-]?(42|123|456)\b", re.I)
VERDICT_RX = re.compile(r"\bverdict\b", re.I)
WD_RX = re.compile(r"\bwd\b", re.I)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_rows():
    rows = []
    try:
        with open(TSV, errors="replace") as f:
            header = f.readline().rstrip("\n").split("\t")
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) != len(header):
                    continue
                rows.append(dict(zip(header, parts)))
    except OSError:
        pass
    return rows


def ref_seed_of(row):
    """Return the row's own reference seed ('42'/'123'/'456') or None."""
    if num(row.get("steps")) != CANONICAL_STEPS:
        return None
    d = (row.get("description") or "").lower()
    if "muon_lr" not in d or "0.00125" not in d or "canonical" not in d:
        return None
    if VERDICT_RX.search(d) or "combo" in d or WD_RX.search(d):
        return None
    m = OWN_SEED_RX.search(row.get("description") or "")
    return m.group(1) if m else None


def pick_reference_rows(rows):
    """First row per seed (deduped by commit+val_nll) among reference rows."""
    picks = {}
    for row in rows:
        seed = ref_seed_of(row)
        if not seed:
            continue
        key = (row.get("commit"), row.get("val_nll"))
        bucket = picks.setdefault(seed, [])
        if key not in [(r.get("commit"), r.get("val_nll")) for r in bucket]:
            bucket.append(row)
    return {s: b[0] for s, b in picks.items() if b}


def best_row(rows, metric, direction):
    best = None
    for row in rows:
        v = num(row.get(metric))
        if v is None:
            continue
        if best is None:
            best = (v, row)
        elif direction == "min" and v < best[0]:
            best = (v, row)
        elif direction == "max" and v > best[0]:
            best = (v, row)
    return best


def trunc(s, n):
    s = s or ""
    return s if len(s) <= n else s[: n - 1] + "…"


def status_tag(status, width=0):
    """Colored status; padding is applied to the PLAIN text before coloring
    so visible column alignment is preserved."""
    plain = f"{status:{width}s}" if width else status
    color = {"keep": GREEN, "discard": RED, "diagnostic": CYAN,
             "inconclusive": YELLOW, "crash": MAGENTA}.get(status, "")
    return f"{color}{plain}{RESET}" if color else plain


def build_frame(width):
    now = datetime.now().astimezone()
    rows = load_rows()
    lines = []

    title = f"{BOLD}{CYAN}=== M5 EXPERIMENT LEDGER — results-jev.tsv ==={RESET}"
    stamp = f"{DIM}{now.strftime('%Y-%m-%d %H:%M:%S %Z')} (refresh {REFRESH}s, {len(rows)} rows){RESET}"
    lines.append(f"{title} {stamp}")
    lines.append(f"{DIM}{'─' * min(width, 78)}{RESET}")

    if not rows:
        lines.append(f"{RED}(cannot read {TSV}){RESET}")
        return "\n".join(lines)

    desc_w = max(20, min(width, 100) - 58)

    # --- best val_nll overall ---
    lines.append(f"{BOLD}BEST val_nll OVERALL:{RESET}")
    b = best_row(rows, "val_nll", "min")
    if b:
        v, r = b
        lines.append(f"  {GREEN}{v:.6f}{RESET}  commit {r.get('commit','?'):8s} "
                     f"steps {r.get('steps','?'):>6s}  {status_tag(r.get('status','?'), 11)}  "
                     f"{DIM}{trunc(r.get('description'), desc_w)}{RESET}")
    else:
        lines.append(f"  {DIM}(no numeric val_nll rows){RESET}")
    lines.append("")

    # --- best per metric ---
    lines.append(f"{BOLD}BEST PER METRIC{RESET} {DIM}(min; val_acc = max){RESET}")
    for metric, direction in METRICS:
        b = best_row(rows, metric, direction)
        if not b:
            lines.append(f"  {metric:11s} {DIM}(no data){RESET}")
            continue
        v, r = b
        arrow = "▲max" if direction == "max" else "▼min"
        lines.append(f"  {metric:11s} {GREEN}{v:<10.6f}{RESET} {arrow} "
                     f"commit {r.get('commit','?'):8s} steps {r.get('steps','?'):>6s}  "
                     f"{status_tag(r.get('status','?'))}")
    lines.append("")

    # --- status counts ---
    counts = {}
    for r in rows:
        st = r.get("status", "?")
        counts[st] = counts.get(st, 0) + 1
    parts = []
    for st in STATUS_ORDER:
        c = counts.get(st, 0)
        col = {"keep": GREEN, "discard": RED, "diagnostic": CYAN,
               "inconclusive": YELLOW, "crash": MAGENTA}.get(st, "")
        parts.append(f"{col}{st}={c}{RESET}")
    for st in sorted(counts):
        if st not in STATUS_ORDER:
            parts.append(f"{st}={counts[st]}")
    lines.append(f"{BOLD}STATUS COUNTS:{RESET} " + "  ".join(parts) +
                 f"  {DIM}(total {len(rows)}){RESET}")
    lines.append("")

    # --- canonical 3-seed reference ---
    lines.append(f"{BOLD}CANONICAL 3-SEED REFERENCE @{CANONICAL_STEPS} "
                 f"(muon_lr 0.00125 base):{RESET}")
    picks = pick_reference_rows(rows)
    nlls = []
    for seed in SEEDS:
        r = picks.get(seed)
        if not r:
            lines.append(f"  seed{seed:4s} {DIM}(not found){RESET}")
            continue
        v = num(r.get("val_nll"))
        if v is not None:
            nlls.append(v)
        acc = num(r.get("val_acc"))
        acc_s = f"{acc:.4f}" if acc is not None else "-"
        lines.append(f"  seed{seed:4s} commit {r.get('commit','?'):8s} "
                     f"nll {GREEN}{r.get('val_nll','?'):>9s}{RESET}  acc {acc_s:7s}  "
                     f"{status_tag(r.get('status','?'), 11)}  "
                     f"{DIM}{trunc(r.get('description'), max(10, desc_w - 30))}{RESET}")
    if len(nlls) == len(SEEDS):
        mean = sum(nlls) / len(nlls)
        spread = max(nlls) - min(nlls)
        lines.append(f"  {DIM}3-seed mean nll{RESET} {BOLD}{mean:.6f}{RESET} "
                     f"{DIM}(spread {spread:.6f}){RESET}")
    lines.append("")

    # --- last 5 rows ---
    lines.append(f"{BOLD}LAST 5 ROWS:{RESET}")
    for r in rows[-5:]:
        v = r.get("val_nll", "?")
        lines.append(f"  {r.get('commit','?'):8s} {v:>9s}  "
                     f"{status_tag(r.get('status','?'), 12)}  "
                     f"{DIM}{trunc(r.get('description'), desc_w)}{RESET}")

    lines.append(f"{DIM}read-only monitor · file: {TSV} · Ctrl-C to exit{RESET}")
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
        sys.stdout.write(f"\n{DIM}ledger monitor stopped{RESET}\n")
        sys.stdout.flush()
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
