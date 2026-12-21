#!/usr/bin/env python3
"""ledger.py — experiment ledger monitor for m5-flash-decision (results-jev.tsv).

READ-ONLY: parses results-jev.tsv (tab-separated: commit, val_nll, val_brier,
val_kl, val_acc, val_ece, latency_ms, steps, status, description) and shows:
  * best val_nll row overall
  * the latest result rows
  * best row per metric (min; val_acc = max)
  * counts by status (keep / discard / diagnostic / inconclusive / crash)
  * the canonical 3-seed reference rows (seed42 / seed123 / seed456 on the
    muon_lr 0.00125 base at 38400 steps) + their mean

3-seed reference detection: a row qualifies when steps==38400 and its
description mentions the muon_lr 0.00125 canonical base, is not a
VERDICT/COMBO/weight-decay row, and its OWN seed (first "seed N" mention in
the description — later mentions are cross-references to other rows) is
42/123/456. Verified against the current ledger: picks 3758bb1 seed42
(0.712889), 3758bb1 seed123 (0.731565), f345465 seed456 (0.738213).

Height-aware compact rendering via monitor_kit (owned by obs-dashboard):
auto-detects the pane height on a TTY and compacts to fit (--height ROWS
forces it, --height 0 = full output, --once = single frame). Priority rules:
  KEEP      title+timestamp+row count, BEST val_nll OVERALL row, latest rows
  P_NORMAL  best-per-metric table, status counts
  P_LOW     canonical 3-seed reference detail
  P_FOOTER  separators, blank lines, read-only footer
Lower tiers collapse first with explicit "(collapsed)" markers; if critical
content cannot fit, a visible ⚠ HEIGHT OVERFLOW warning is shown instead of
silent clipping. Continuous TTY output appends no scrolling newline; color is
emitted only on a TTY (piped/--once output is plain).

Auto-refreshes every 10 s (unchanged). Ctrl-C/SIGTERM exits cleanly.
Usage: tools/monitor/ledger.py [--once] [--refresh S] [--width C] [--height R]
"""

import os
import re
import sys
import time

import monitor_kit as kit
from monitor_kit import (BOLD, CYAN, DIM, GREEN, MAGENTA, RED, YELLOW, Block,
                         KEEP, P_FOOTER, P_LOW, P_NORMAL, Line)

REPO = kit.default_repo()
REFRESH = 10.0
CANONICAL_STEPS = 38400
SEEDS = ("42", "123", "456")

METRICS = [  # (column, better direction)
    ("val_nll", "min"),
    ("val_brier", "min"),
    ("val_kl", "min"),
    ("val_acc", "max"),
    ("val_ece", "min"),
    ("latency_ms", "min"),
]
STATUS_ORDER = ["keep", "discard", "diagnostic", "inconclusive", "crash"]
STATUS_COLORS = {"keep": GREEN, "discard": RED, "diagnostic": CYAN,
                 "inconclusive": YELLOW, "crash": MAGENTA}

OWN_SEED_RX = re.compile(r"\bseed[\s-]?(42|123|456)\b", re.I)
VERDICT_RX = re.compile(r"\bverdict\b", re.I)
WD_RX = re.compile(r"\bwd\b", re.I)


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def load_rows(tsv):
    rows = []
    try:
        with open(tsv, errors="replace") as f:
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


def _status_seg(line, status, width=0):
    """Append a colored status segment (padding applied to the plain text)."""
    plain = f"{status:{width}s}" if width else status
    return line.add(plain, STATUS_COLORS.get(status))


def _row_line(row, desc_w):
    ln = Line()
    ln.add(f"  {row.get('commit', '?'):8s} {row.get('val_nll', '?'):>9s}  ")
    _status_seg(ln, row.get("status", "?"), 12)
    ln.add("  ").add(kit.trunc(row.get("description"), desc_w), DIM)
    return ln


def build_frame(width, color_on, now=None, height=None, refresh=REFRESH, repo=REPO):
    now = now if now is not None else time.time()
    tsv = os.path.join(repo, "results-jev.tsv")
    rows = load_rows(tsv)

    blocks = []
    # Keep the timestamp and row count visible in narrow quadrants; the long
    # results-jev.tsv subtitle is retained on wide frames.
    ledger_title = ("=== M5 LEDGER ===" if width < 80 else
                    "=== M5 EXPERIMENT LEDGER — results-jev.tsv ===")
    blocks.append(Block(KEEP, [kit.title(ledger_title, now, refresh, color_on,
                                        extra=f" · {len(rows)} rows")]))
    blocks.append(Block(P_FOOTER, [kit.hr(width)], []))

    if not rows:
        blocks.append(Block(KEEP, [Line().add(f"(cannot read {tsv})", RED)]))
        return "\n".join(kit.fit_blocks(blocks, width, color_on, height))

    desc_w = max(20, min(width, 100) - 58)

    # --- BEST val_nll OVERALL — KEEP (minimum preserved content) --------------
    best_lines = [Line().add("BEST val_nll OVERALL:", BOLD)]
    b = best_row(rows, "val_nll", "min")
    if b:
        v, r = b
        ln = Line()
        ln.add(f"  {v:.6f}  ", GREEN)
        ln.add(f"commit {r.get('commit', '?'):8s} steps {r.get('steps', '?'):>6s}  ")
        _status_seg(ln, r.get("status", "?"), 11)
        ln.add("  ").add(kit.trunc(r.get("description"), desc_w), DIM)
        best_lines.append(ln)
    else:
        best_lines.append(Line().add("  (no numeric val_nll rows)", DIM))
    blocks.append(Block(KEEP, best_lines))

    # --- latest result rows — KEEP ---------------------------------------------
    full_last = [Line().add("LAST 5 ROWS:", BOLD)]
    full_last += [_row_line(r, desc_w) for r in rows[-5:]]
    n_latest = min(2, len(rows))
    compact_last = [Line().add(f"LAST ROWS (latest {n_latest} of {len(rows)}):", BOLD)]
    compact_last += [_row_line(r, desc_w) for r in rows[-n_latest:]]
    if len(rows) > n_latest:
        compact_last.append(Line().add(f"  … ({len(rows) - n_latest} older rows collapsed)", DIM))
    blocks.append(Block(KEEP, full_last, compact_last))
    blocks.append(Block(P_FOOTER, [Line()], []))

    # --- best per metric — P_NORMAL ---------------------------------------------
    pm_full = [Line().add("BEST PER METRIC ", BOLD).add("(min; val_acc = max)", DIM)]
    for metric, direction in METRICS:
        b = best_row(rows, metric, direction)
        if not b:
            pm_full.append(Line().add(f"  {metric:11s} ", DIM).add("(no data)", DIM))
            continue
        v, r = b
        arrow = "▲max" if direction == "max" else "▼min"
        pm_full.append(Line().add(f"  {metric:11s} ").add(f"{v:<10.6f}", GREEN)
                       .add(f" {arrow} commit {r.get('commit', '?'):8s} "
                            f"steps {r.get('steps', '?'):>6s}  "))
        _status_seg(pm_full[-1], r.get("status", "?"))
    pm_compact = pm_full[:3]  # header + val_nll + val_brier
    if len(METRICS) > 2:
        pm_compact = pm_compact + [Line().add(f"  … ({len(METRICS) - 2} more metrics collapsed)",
                                             DIM)]
    blocks.append(Block(P_NORMAL, pm_full, pm_compact))

    # --- status counts — P_NORMAL (single line) ----------------------------------
    counts = {}
    for r in rows:
        st = r.get("status", "?")
        counts[st] = counts.get(st, 0) + 1
    parts = []
    for st in STATUS_ORDER:
        if counts.get(st):
            parts.append((f"{st}={counts[st]}", STATUS_COLORS.get(st)))
    for st in sorted(counts):
        if st not in STATUS_ORDER:
            parts.append((f"{st}={counts[st]}", None))
    sc = Line().add("STATUS COUNTS: ", BOLD)
    for i, (txt, col) in enumerate(parts):
        if i:
            sc.add("  ")
        sc.add(txt, col)
    sc.add(f"  (total {len(rows)})", DIM)
    blocks.append(Block(P_NORMAL, [sc], [sc]))
    blocks.append(Block(P_FOOTER, [Line()], []))

    # --- canonical 3-seed reference — P_LOW ---------------------------------------
    picks = pick_reference_rows(rows)
    ref_full = [Line().add(f"CANONICAL 3-SEED REFERENCE @{CANONICAL_STEPS} "
                           f"(muon_lr 0.00125 base):", BOLD)]
    nlls = []
    for seed in SEEDS:
        r = picks.get(seed)
        if not r:
            ref_full.append(Line().add(f"  seed{seed:4s} ", DIM).add("(not found)", DIM))
            continue
        v = num(r.get("val_nll"))
        if v is not None:
            nlls.append(v)
        acc = num(r.get("val_acc"))
        acc_s = f"{acc:.4f}" if acc is not None else "-"
        ln = Line()
        ln.add(f"  seed{seed:4s} commit {r.get('commit', '?'):8s} nll ")
        ln.add(f"{r.get('val_nll', '?'):>9s}", GREEN)
        ln.add(f"  acc {acc_s:7s}  ")
        _status_seg(ln, r.get("status", "?"), 11)
        ln.add("  ").add(kit.trunc(r.get("description"), max(10, desc_w - 30)), DIM)
        ref_full.append(ln)
    if len(nlls) == len(SEEDS):
        mean = sum(nlls) / len(nlls)
        spread = max(nlls) - min(nlls)
        ref_full.append(Line().add("  3-seed mean nll ", DIM).add(f"{mean:.6f}", BOLD)
                        .add(f" (spread {spread:.6f})", DIM))
        ref_compact = [Line().add("3-seed mean nll ", DIM).add(f"{mean:.6f}", BOLD)
                       .add(f" (spread {spread:.6f}) · reference rows collapsed", DIM)]
    else:
        ref_compact = [Line().add("canonical 3-seed reference: incomplete (collapsed)", DIM)]
    blocks.append(Block(P_LOW, ref_full, ref_compact))

    blocks.append(Block(P_FOOTER, [Line().add(
        f"read-only monitor · file: {tsv} · Ctrl-C to exit", DIM)], []))
    return "\n".join(kit.fit_blocks(blocks, width, color_on, height))


def main(argv=None):
    return kit.run_monitor("ledger", build_frame, argv, default_refresh=REFRESH,
                           description="Experiment ledger monitor (read-only, height-aware).")


if __name__ == "__main__":
    sys.exit(main())
