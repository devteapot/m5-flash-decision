#!/usr/bin/env python3
"""monitor_kit.py — shared helpers for the m5 dashboard monitors (obs-dashboard).

Common machinery for height-aware, read-only terminal monitors:

  - Line / Block primitives: ANSI-safe segment rendering with plain-text
    truncation (long content can never break alignment), and priority-tagged
    blocks carrying a full and a compact variant.
  - fit_blocks(): renders blocks to lines and, when a height limit is given,
    compacts to fit by dropping sub-KEEP blocks (lowest priority first,
    bottom-most first), then restores useful detail into spare rows. KEEP
    blocks are never dropped; if even they exceed the height, a visible
    ⚠ HEIGHT OVERFLOW warning is inserted directly under the title — content
    is never silently clipped. Compact variants carry explicit markers.
  - write_frame(): continuous TTY output writes CLR + frame with NO trailing
    newline, so an exact-terminal-height frame cannot scroll old titles into
    scrollback; --once and non-TTY streams keep the trailing newline.
  - default_repo(), title(), hr(), trunc(), fmt_age(): shared repo resolution
    (M5_MONITOR_REPO env override for tests), timestamped titles, separators,
    truncation and age formatting.
  - add_common_args() / run_monitor(): shared CLI (--once, --refresh SECONDS,
    --width COLUMNS, --height ROWS; --height 0 means full output, default is
    the detected TTY height and unlimited when piped) and the standard
    refresh loop with clean SIGTERM/Ctrl-C.

Priority scale (higher = more critical, dropped last):
  KEEP=100  P_HIGH=70  P_NORMAL=50  P_LOW=30  P_DETAIL=20  P_FOOTER=10

Read-only by convention: nothing in this module writes to the repo.
"""

import argparse
import os
import shutil
import signal
import sys
import time
from datetime import datetime

# ANSI (only emitted when color is enabled)
CLR = "\033[2J\033[H"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
MAGENTA = "\033[35m"

# Priority scale for fit_blocks (higher = more critical, dropped last)
KEEP = 100
P_HIGH = 70
P_NORMAL = 50
P_LOW = 30
P_DETAIL = 20
P_FOOTER = 10


class Line:
    """One output line built from (text, color) segments.

    Truncation happens on the PLAIN text, so ANSI codes never disturb
    visible alignment and long content cannot break the layout.
    """

    def __init__(self):
        self.segs = []

    def add(self, text, color=None):
        self.segs.append((str(text), color))
        return self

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


class Block:
    """A renderable section with a full and a compact variant.

    compact=None means "same as full"; compact=[] means "dropped in compact
    mode". priority < KEEP blocks may be dropped (lowest first) when the
    frame must fit a height limit.
    """

    __slots__ = ("priority", "full", "compact")

    def __init__(self, priority, full, compact=None):
        self.priority = priority
        self.full = list(full)
        self.compact = list(compact) if compact is not None else None


def fit_blocks(blocks, width, color_on, height=None):
    """Render blocks to lines, compacting to `height` rows if needed.

    height None or <= 0 renders the full frame. Otherwise compact variants are
    used and sub-KEEP blocks are dropped (lowest priority first, bottom-most
    first) until the critical frame fits.  A second pass then restores
    sub-KEEP detail/upgrades compact variants while rows remain, so a compact
    frame does not needlessly leave a tall pane mostly blank.  KEEP blocks are
    never dropped; if they still exceed the height, all of them are emitted
    with a visible HEIGHT OVERFLOW warning under the first line — never a
    silent slice.  Compact variants carry explicit collapse markers.
    """
    def render(block_list, use_compact):
        out = []
        for b in block_list:
            lines = b.compact if (use_compact and b.compact is not None) else b.full
            for ln in lines:
                out.append(ln.render(width, color_on))
        return out

    full = render(blocks, use_compact=False)
    if height is None or height <= 0 or len(full) <= height:
        return full

    # Entries are mutable [priority, lines, original block index, compact?].
    # Keep the original block index so restored detail renders in diagram/order
    # position rather than being appended after the footer.
    cur = []
    for idx, b in enumerate(blocks):
        lines = b.compact if b.compact is not None else b.full
        if lines:
            cur.append([b.priority, list(lines), idx, b.compact is not None])

    def count():
        return sum(len(entry[1]) for entry in cur)

    while count() > height:
        droppable = [i for i, entry in enumerate(cur) if entry[0] < KEEP]
        if not droppable:
            break
        min_p = min(cur[i][0] for i in droppable)
        idx = max(i for i in droppable if cur[i][0] == min_p)  # bottom-most
        del cur[idx]

    # Use spare rows for real content, highest priority first.  KEEP variants
    # stay compact: their short forms are the guaranteed critical representation
    # and often carry the explicit "older rows collapsed" marker.  Sub-KEEP
    # blocks may be restored or upgraded, including blocks whose compact form
    # is empty, but only when the complete candidate fits the remaining rows.
    while True:
        remaining = height - count()
        if remaining <= 0:
            break
        candidates = []
        for idx, b in enumerate(blocks):
            if b.priority >= KEEP:
                continue
            entry = next((e for e in cur if e[2] == idx), None)
            if entry is not None:
                if b.compact is None or entry[1] == b.full:
                    continue
                delta = len(b.full) - len(entry[1])
                if delta > 0 and delta <= remaining:
                    candidates.append((b.priority, delta, idx, "upgrade", b.full))
            else:
                # Prefer the compact representation when restoring a dropped
                # block; an empty compact variant falls back to its full detail.
                lines = b.compact if b.compact else b.full
                delta = len(lines)
                if lines and delta <= remaining:
                    candidates.append((b.priority, delta, idx, "restore", lines))
        if not candidates:
            break
        # Priority dominates; within one tier take the largest fitting candidate
        # (best use of the remaining rows), then the earliest diagram block.
        priority, delta, idx, action, lines = max(
            candidates, key=lambda c: (c[0], c[1], -c[2]))
        if action == "upgrade":
            entry = next(e for e in cur if e[2] == idx)
            entry[1] = list(lines)
            entry[3] = False
        else:
            cur.append([priority, list(lines), idx, True])

    cur.sort(key=lambda entry: entry[2])
    rendered = [ln.render(width, color_on) for _, lines, _, _ in cur for ln in lines]
    if len(rendered) > height:
        warn = Line().add(
            f"⚠ HEIGHT OVERFLOW — {len(rendered)} critical lines > {height} rows; "
            f"nothing dropped silently (enlarge the pane or pass --height 0)", RED)
        rendered = [rendered[0], warn.render(width, color_on)] + rendered[1:]
    return rendered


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


def default_repo():
    """Repo root: M5_MONITOR_REPO override (testing hook) or the repo that
    contains this module (tools/monitor/ -> ../..)."""
    return os.environ.get("M5_MONITOR_REPO") or os.path.abspath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def title(text, now, refresh, color_on, extra=""):
    """Standard timestamped monitor title line."""
    ln = Line()
    ln.add(text, BOLD + CYAN if color_on else None)
    ln.add(f"  {datetime.fromtimestamp(now).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}")
    if extra:
        ln.add(extra, DIM)
    ln.add(f" (refresh {refresh:g}s)", DIM)
    return ln


def hr(width, char="─", maxlen=78):
    """Horizontal separator line."""
    return Line().add(char * min(width, maxlen), DIM)


def vlen(line):
    """Visible (plain-text) length of a Line's segments so far."""
    return sum(len(t) for t, _ in line.segs)


def trunc(s, n):
    s = s or ""
    if n <= 0:
        return ""
    return s if len(s) <= n else s[: max(0, n - 1)] + "…"


def fmt_age(seconds):
    """Compact age/duration: 64s, 5m, 1h04m, 2d03h; None → '-'."""
    if seconds is None:
        return "-"
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m{s:02d}s" if s else f"{m}m"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h{m:02d}m" if m else f"{h}h"
    d, h = divmod(h, 24)
    return f"{d}d{h:02d}h"


def add_common_args(parser, default_refresh):
    """Add the shared monitor CLI options to an ArgumentParser."""
    parser.add_argument("--once", action="store_true",
                        help="print a single frame and exit (no refresh loop)")
    parser.add_argument("--refresh", type=float, default=default_refresh, metavar="SECONDS",
                        help="auto-refresh interval")
    parser.add_argument("--width", type=int, default=None, metavar="COLUMNS",
                        help="override terminal width (default: detected, clamped 40–200)")
    parser.add_argument("--height", type=int, default=None, metavar="ROWS",
                        help="compact output to ROWS rows (default: detected terminal height "
                             "on a TTY; unlimited when piped). 0 = full output, never compact")
    return parser


def parse_common_args(parser, argv=None):
    args = parser.parse_args(argv)
    if args.refresh <= 0:
        parser.error("--refresh must be > 0")
    if args.width is not None and args.width < 40:
        parser.error("--width must be >= 40")
    if args.height is not None and args.height < 0:
        parser.error("--height must be >= 0 (0 = full output)")
    return args


def run_monitor(name, build_frame, argv=None, default_refresh=5.0, description=None):
    """Standard monitor main loop.

    build_frame is called as
        build_frame(width=..., color_on=..., now=..., height=..., refresh=...)
    and must return the frame text (monitors use fit_blocks internally).
    Handles --once/--refresh/--width/--height, TTY size auto-detection, the
    refresh loop, write_frame semantics, and clean SIGTERM/Ctrl-C (exit 0).
    """
    parser = argparse.ArgumentParser(
        prog=f"{name}.py",
        description=description or f"{name} monitor (read-only, height-aware).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_common_args(parser, default_refresh)
    args = parse_common_args(parser, argv)

    def _term(_sig, _frm):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

    color_on = sys.stdout.isatty()

    def cur_width():
        if args.width is not None:
            return args.width
        try:
            return max(40, min(shutil.get_terminal_size((120, 30)).columns, 200))
        except Exception:
            return 120

    def cur_height():
        if args.height is not None:
            return args.height if args.height > 0 else None  # 0 = full output
        if not color_on:
            return None  # piped: no terminal to fit — full frame
        try:
            return shutil.get_terminal_size((120, 30)).lines
        except Exception:
            return None

    try:
        while True:
            frame = build_frame(width=cur_width(), color_on=color_on, now=time.time(),
                                height=cur_height(), refresh=args.refresh)
            if args.once:
                write_frame(sys.stdout, frame, color_on, once=True)
                return 0
            write_frame(sys.stdout, frame, color_on, once=False)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        sys.stdout.write(f"\n{DIM if color_on else ''}{name} monitor stopped"
                         f"{RESET if color_on else ''}\n")
        sys.stdout.flush()
        return 0
