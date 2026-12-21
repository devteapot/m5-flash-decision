#!/usr/bin/env python3
"""topology.py — live swarm topology map for the m5-flash-decision dashboard.

READ-ONLY: renders an ASCII/Unicode topology of the research swarm, not a
table. Nodes and enabled/retired state come from swarm/roster.json (owned by
the manager); running/idle state comes from pool/agent-census.json (a
manager-refreshed snapshot of tools.agents.list). No job IDs or agent
statuses are hardcoded — everything is derived from those files plus the
live pool directories on every refresh.

Rendered edges:
  USER ⇄ Rex dashboard ⇄ observability ⇄ MANAGER (/root)
  MANAGER ─► experiment / reviewer / integration / research groups
  experiments ─► pool queue ─► live GPU workers ─► logs / results
  reviewers ─► findings + ALERTS ─► back to MANAGER
  integrator ─► results ledger ─► back to MANAGER

State semantics:
  ● running      census says "running" (green)
  ○ idle/other   census says anything else (yellow)
  ?              roster-enabled but absent from the census snapshot
  ✓              retired/complete per roster (dimmed, collapsed with counts)
  ⚠ UNCLASSIFIED present in census but absent from roster — a warning so the
                 roster evolves with the swarm; always listed in full
  ⚠ STATE CONFLICT  roster says retired/disabled but the census says the agent
                 is RUNNING — surfaced prominently, always by name, never
                 hidden inside a collapsed retired line
  STALE          census captured_at older than 15 minutes: every census-derived
                 status is suffixed with "?" and a banner is shown
  Long idle/retired lists are collapsed with counts; every running or
  unclassified agent stays visible.

Overlays: queue depth + each known worker's claimed job id(s) from
pool/queue and pool/claimed; reviewer/integrator heartbeat age from
reviews/*-findings.md and reviews/integrator-state.md. Missing optional
files never crash the panel — they render as "-".

Height-aware compact rendering: when the frame would exceed the available
rows (--height ROWS; default = detected terminal height on a TTY, unlimited
when piped; --height 0 disables compaction), nonessential blocks are
collapsed or dropped lowest-priority-first until the frame fits, then useful
detail is restored into spare rows. Width and height are re-detected every
cycle; below 80 columns explicit short title/census/chain layouts prevent
wrapping. NEVER dropped: the top chain, census staleness, every running agent,
the live queue/workers, unclassified and state-conflict warnings, and a short
legend.
If even those exceed the height, all of them are emitted with a visible
HEIGHT OVERFLOW warning at the top — warnings are never silently sliced off.

Auto-refreshes in place every 10 s. Ctrl-C (or SIGTERM) exits cleanly.
Color is used only when stdout is a TTY, so piped/--once output is plain.
In continuous TTY mode each frame is written as CLR + frame with no trailing
newline, so an exact-terminal-height frame cannot scroll old titles into
scrollback; --once and piped output keep the trailing newline.

Usage:
  tools/monitor/topology.py                      # live monitor (from anywhere)
  tools/monitor/topology.py --once               # single frame, then exit
  tools/monitor/topology.py --once --width 120   # fixed-width single frame
  tools/monitor/topology.py --height 40          # compact to 40 rows
  tools/monitor/topology.py --height 0           # never compact
  tools/monitor/topology.py --refresh 5          # faster refresh
"""

import argparse
import glob
import json
import os
import shutil
import signal
import sys
import time
from datetime import datetime, timezone

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# M5_MONITOR_REPO overrides the repo root (testing hook for pty integration
# tests); defaults to the repo containing this script.
REPO = os.environ.get("M5_MONITOR_REPO") or os.path.abspath(
    os.path.join(SCRIPT_DIR, "..", ".."))

DEFAULT_REFRESH = 10.0
STALE_AFTER = 15 * 60          # census older than this is STALE
IDLE_COLLAPSE = 8              # show at most this many idle/no-census names
RETIRED_NAMES = 3              # names shown on a collapsed retired line
SESSION_LABEL = "m5-swarm-dashboard"

# Block priorities for height-aware compaction. KEEP blocks are never
# dropped; lower tiers are dropped lowest-first when the frame must fit.
KEEP = 100      # chain, census/staleness, running agents, live queue/workers,
                # unclassified + state-conflict warnings, short legend
P_IDLE = 50     # idle agents, idle workers
P_NOCENSUS = 40 # enabled-but-not-in-census agents
P_RETIRED = 30  # retired lines, retired-only groups
P_DETAIL = 20   # output edges (findings/ledger/research), descriptions
P_FOOTER = 10   # spacers, bars, roster line, read-only footer

# ANSI (only emitted when color is enabled)
CLR = "\033[2J\033[H"
BOLD = "\033[1m"
DIM = "\033[2m"
RESET = "\033[0m"
CYAN = "\033[36m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"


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
    visible alignment and long names cannot break the diagram layout.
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


def parse_iso_epoch(value):
    """Parse an ISO-8601 timestamp (incl. trailing 'Z') to epoch, or None."""
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def load_roster(path):
    """Return the roster dict, or None if missing/unreadable."""
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def load_census(path, now):
    """Return census info: {ok, agents{name:status}, captured_epoch, age_s, stale, source}."""
    out = {"ok": False, "agents": {}, "captured_epoch": None, "captured_raw": None,
           "age_s": None, "stale": True, "source": None}
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return out
    agents = {}
    for entry in data.get("agents") or []:
        if isinstance(entry, dict) and entry.get("name"):
            agents[str(entry["name"])] = str(entry.get("status", "unknown"))
    out["ok"] = True
    out["agents"] = agents
    out["source"] = data.get("source")
    out["captured_raw"] = data.get("captured_at")
    epoch = parse_iso_epoch(data.get("captured_at"))
    out["captured_epoch"] = epoch
    if epoch is not None:
        out["age_s"] = max(0.0, now - epoch)
        out["stale"] = out["age_s"] > STALE_AFTER
    # Unreadable/missing timestamp → treated as stale (unknown freshness).
    return out


def classify_agents(roster, census):
    """Bucket agents by state.

    Returns (groups, unclassified, conflicts):
      groups       {group: {"running": [(name, status)], "idle": [(name, status)],
                            "no_census": [name], "retired": [(name, disposition)]}}
      unclassified [(name, status)] — in census but absent from roster
      conflicts    [(name, status, disposition, group)] — roster says
                   retired/disabled but census says RUNNING (state conflict;
                   never hidden inside a collapsed retired line)
    """
    agents = (roster or {}).get("agents") or {}
    census_agents = census["agents"] if census.get("ok") else {}
    groups = {}
    conflicts = []
    for name, meta in agents.items():
        meta = meta or {}
        group = str(meta.get("group", "?"))
        bucket = groups.setdefault(group, {"running": [], "idle": [],
                                           "no_census": [], "retired": []})
        disposition = str(meta.get("disposition", "retired"))
        if not meta.get("enabled", False):
            if census_agents.get(name) == "running":
                conflicts.append((name, "running", disposition, group))
            else:
                bucket["retired"].append((name, disposition))
        elif name in census_agents:
            status = census_agents[name]
            if status == "running":
                bucket["running"].append((name, status))
            else:
                bucket["idle"].append((name, status))
        else:
            bucket["no_census"].append(name)
    for bucket in groups.values():
        for key in bucket:
            bucket[key].sort()
    conflicts.sort()
    unclassified = sorted((n, s) for n, s in census_agents.items() if n not in agents)
    return groups, unclassified, conflicts


def findings_file_for(agent_name, findings_files):
    """Map a reviewer agent name to its reviews/*-findings.md file (or None).

    Exact "<suffix>-findings.md" wins; otherwise the shortest basename
    containing the suffix (or its singular, e.g. kernels → kernel).
    """
    if not findings_files:
        return None
    suffix = agent_name
    if suffix.startswith("reviewer-"):
        suffix = suffix[len("reviewer-"):]
    by_base = {os.path.basename(f): f for f in findings_files}
    exact = suffix + "-findings.md"
    if exact in by_base:
        return by_base[exact]
    cands = []
    for base, path in by_base.items():
        if suffix and (suffix in base or suffix.rstrip("s") in base):
            cands.append((len(base), base, path))
    if not cands:
        return None
    cands.sort()
    return cands[0][2]


def file_age_s(path, now):
    try:
        return max(0.0, now - os.path.getmtime(path))
    except OSError:
        return None


def load_pool_state(repo):
    """Return (queued_job_ids, [(worker, [claimed_job_ids]), ...])."""
    pool = os.path.join(repo, "pool")
    q_ids = []
    try:
        q_ids = sorted(f[:-5] for f in os.listdir(os.path.join(pool, "queue"))
                       if f.endswith(".json"))
    except OSError:
        pass
    workers = []
    claimed_dir = os.path.join(pool, "claimed")
    try:
        names = sorted(os.listdir(claimed_dir))
    except OSError:
        names = []
    for name in names:
        wdir = os.path.join(claimed_dir, name)
        if not os.path.isdir(wdir):
            continue
        try:
            ids = sorted(f[:-5] for f in os.listdir(wdir) if f.endswith(".json"))
        except OSError:
            ids = []
        workers.append((name, ids))
    return q_ids, workers


def pack_entries(entries, width, prefix, cont_prefix, sep=" · "):
    """Greedily pack entries into lines of at most `width` visible chars.

    Each entry stays intact on one line; lines after the first start with
    cont_prefix. Returns a list of plain strings (at least one).
    """
    lines = []
    cur = prefix
    first_on_line = True
    for entry in entries:
        piece = entry if first_on_line else sep + entry
        if not first_on_line and len(cur) + len(piece) > width:
            lines.append(cur)
            cur = cont_prefix + entry
        else:
            cur += piece
        first_on_line = False
    lines.append(cur)
    return lines


def build_frame(width, color_on, now=None, refresh=DEFAULT_REFRESH, repo=REPO,
                height=None):
    """Build one topology frame (string).

    height=None (or <= 0) renders the full frame. When height is given and
    the full frame would exceed it, compact variants are used and blocks
    below KEEP priority are dropped (lowest priority first, bottom-most
    first) until the frame fits. KEEP blocks — top chain, census staleness,
    every running agent, live queue/workers, unclassified and state-conflict
    warnings, short legend — are never dropped. If even those exceed the
    height, all of them are emitted with a visible HEIGHT OVERFLOW warning
    directly under the title; warnings are never silently sliced off.
    """
    now = now if now is not None else time.time()
    roster = load_roster(os.path.join(repo, "swarm", "roster.json"))
    census = load_census(os.path.join(repo, "pool", "agent-census.json"), now)
    groups, unclassified, conflicts = classify_agents(roster, census)
    q_ids, workers = load_pool_state(repo)
    reviews_dir = os.path.join(repo, "reviews")
    findings_files = sorted(glob.glob(os.path.join(reviews_dir, "*findings.md")))
    stale = census["ok"] and census["stale"]
    manager = (roster or {}).get("manager", "/root")
    # Below 80 columns the wide diagram's merged title/census and long chain
    # would hide critical fields.  Narrow mode uses explicit short lines;
    # the existing >=80-column rendering remains byte-for-byte compatible.
    narrow = width < 80

    def status_word(word):
        return word + ("?" if stale else "")

    blocks = []

    # --- title ---------------------------------------------------------------
    # Full mode: standalone title line. Compact mode: the title is merged into
    # the (KEEP) census line below to save a row — its identity and timestamp
    # are preserved there.
    stamp = datetime.fromtimestamp(now).astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')
    head = Line()
    head.add("=== M5 SWARM TOPOLOGY ===", BOLD + CYAN if color_on else None)
    head.add(f"  {stamp}")
    if not narrow or width >= 64:
        head.add(f" (refresh {refresh:g}s)", DIM)
    # In narrow mode the title stays on its own line unless a later
    # width-checked merge can preserve both title and census freshness.
    head_block = Block(KEEP, [head], [head] if narrow else [])
    blocks.append(head_block)

    # --- census / roster freshness ---------------------------------------------
    census_line = Line()
    census_line.add("census: ", DIM)
    if census["ok"]:
        census_line.add(f"captured {census['captured_raw']} · age {fmt_age(census['age_s'])} · ")
        if stale:
            census_line.add("STALE (>15m)", RED)
        else:
            census_line.add("fresh", GREEN)
        if census.get("source"):
            census_line.add(f" · source: {census['source']}", DIM)
    else:
        census_line.add("MISSING (pool/agent-census.json unreadable)", RED)

    roster_line = Line()
    roster_line.add("roster: ", DIM)
    if roster:
        agents = roster.get("agents") or {}
        enabled_n = sum(1 for m in agents.values() if (m or {}).get("enabled"))
        roster_line.add(f"swarm/roster.json updated {roster.get('updated_at', '?')} · "
                        f"{len(agents)} agents ({enabled_n} enabled) · "
                        f"manager: {roster.get('manager', '?')}")
    else:
        roster_line.add("MISSING (swarm/roster.json unreadable)", RED)

    full_fresh = [census_line, roster_line]
    if census["ok"] and stale:
        full_fresh.append(Line().add(
            f"⚠ CENSUS STALE — age {fmt_age(census['age_s'])} exceeds 15m; running/idle "
            f"states below are suffixed '?' and may be outdated "
            f"(manager refreshes pool/agent-census.json)", RED))
    elif not census["ok"]:
        full_fresh.append(Line().add(
            "⚠ CENSUS MISSING — showing roster state only; running/idle unknown", RED))
    if not roster:
        full_fresh.append(Line().add(
            "⚠ ROSTER MISSING — every census agent is UNCLASSIFIED until the roster "
            "is restored", RED))

    # Compact: one combined line, with any STALE/MISSING marker FIRST so it
    # survives width truncation.
    if census["ok"]:
        if stale:
            combined = (f"⚠ census STALE (>15m, age {fmt_age(census['age_s'])}) — "
                        f"statuses suffixed '?' · captured {census['captured_raw']}")
        else:
            # age/freshness first so it survives width truncation
            combined = (f"census age {fmt_age(census['age_s'])} fresh · "
                        f"captured {census['captured_raw']}")
    else:
        combined = "⚠ census MISSING — running/idle unknown"
    if roster:
        agents = roster.get("agents") or {}
        enabled_n = sum(1 for m in agents.values() if (m or {}).get("enabled"))
        combined += (f" · roster {roster.get('updated_at', '?')} · "
                     f"{len(agents)} agents ({enabled_n} enabled)")
    else:
        combined += " · ⚠ roster MISSING"
    bad_freshness = stale or not census["ok"] or not roster
    compact_fresh = Line()
    if not narrow:
        compact_fresh.add(f"=== M5 SWARM TOPOLOGY === {stamp} · ",
                          BOLD + CYAN if color_on else None)
    compact_fresh.add(combined, RED if bad_freshness else None)
    if narrow:
        # Unlimited narrow output still uses the short freshness-first line,
        # but retains all full banners/detail below it (height=0 is FULL).
        full_fresh = [compact_fresh] + full_fresh[2:]
        # At 70 columns a carefully shortened merge can save a row without
        # hiding either the title/timestamp or census state.  Never merge if
        # the complete candidate would be truncated (notably at 57 columns).
        if census["ok"]:
            short_census = (f"⚠ census STALE {fmt_age(census['age_s'])}" if stale else
                            f"census {fmt_age(census['age_s'])} fresh")
        else:
            short_census = "⚠ census MISSING"
        short_stamp = datetime.fromtimestamp(now).astimezone().strftime("%Y-%m-%d %H:%M:%S")
        for candidate_stamp in (stamp, short_stamp):
            merged = Line()
            merged.add(f"=== M5 SWARM TOPOLOGY === {candidate_stamp} · ",
                       BOLD + CYAN if color_on else None)
            merged.add(short_census, RED if bad_freshness else None)
            if sum(len(text) for text, _ in merged.segs) <= width:
                head_block.compact = []
                compact_fresh = merged
                break
    blocks.append(Block(KEEP, full_fresh, [compact_fresh]))

    blocks.append(Block(P_FOOTER, [Line()], []))  # blank spacer

    # --- top chain: USER ⇄ dashboard ⇄ observability ⇄ MANAGER -----------------
    chain = Line()
    chain.add("USER", BOLD)
    chain.add(" ⇄ ")
    chain.add(f"REX DASHBOARD [{SESSION_LABEL}]", CYAN)
    chain.add(" ⇄ ")
    chain.add("OBSERVABILITY", CYAN)
    chain.add(" ⇄ ")
    chain.add(f"MANAGER ({manager})", BOLD)
    if narrow:
        # Keep every node visible instead of letting the session label or
        # manager disappear off the right edge of a 57/70-column pane.
        chain_a = Line().add("USER", BOLD).add(" ⇄ ")
        chain_a.add("REX DASHBOARD", CYAN).add(" ⇄ ")
        chain_a.add("OBSERVABILITY", CYAN)
        chain_b = Line().add("⇄ ", DIM).add(f"MANAGER ({manager})", BOLD)
        blocks.append(Block(KEEP, [chain_a, chain_b], [chain_a, chain_b]))
    else:
        blocks.append(Block(KEEP, [chain, Line().add(" │", DIM)], [chain]))

    # --- group sections --------------------------------------------------------
    roster_groups = (roster or {}).get("groups") or {}
    group_keys = list(roster_groups)
    for g in sorted(groups):
        if g not in group_keys:
            group_keys.append(g)
    conflicts_by_group = {}
    for _n, _s, _d, g in conflicts:
        conflicts_by_group[g] = conflicts_by_group.get(g, 0) + 1

    def agent_line(sub, marker, mcolor, name, status, hb=None):
        ln = Line()
        ln.add(sub, DIM)
        ln.add(marker + " ", mcolor)
        # Narrow mode must not silently shorten a running agent's name just
        # to preserve the wide table's fixed 24-column field.
        ln.add(f"{name:24.24s} " if not narrow else f"{name:24s} ")
        ln.add(status, mcolor)
        if hb:
            ln.add(f"   hb {hb}", DIM)
        return ln

    def heartbeat_for(gkey, name):
        if gkey == "reviewers":
            path = findings_file_for(name, findings_files)
        elif gkey == "integration" and name == "integrator":
            path = os.path.join(reviews_dir, "integrator-state.md")
            if not os.path.exists(path):
                path = None
        else:
            path = None
        if not path:
            return None
        age = file_age_s(path, now)
        return f"{os.path.basename(path)} {fmt_age(age)}" if age is not None else None

    for gi, gkey in enumerate(group_keys):
        last = gi == len(group_keys) - 1
        bar = " " if last else "│"
        head_prefix = f" {'└─' if last else '├─'}► "
        sub = f" {bar}   "
        meta = roster_groups.get(gkey) or {}
        label = meta.get("label", gkey.upper())
        desc = meta.get("description", "")
        bucket = groups.get(gkey, {"running": [], "idle": [], "no_census": [], "retired": []})
        n_running = len(bucket["running"])
        n_idle = len(bucket["idle"])
        n_nocensus = len(bucket["no_census"])
        n_retired = len(bucket["retired"])
        n_conflict = conflicts_by_group.get(gkey, 0)
        n_enabled = n_running + n_idle + n_nocensus
        retired_only = n_enabled == 0 and n_conflict == 0 and n_retired > 0

        def header_line(with_desc):
            gh = Line()
            gh.add(head_prefix, DIM)
            gh.add(label, BOLD)
            if with_desc and desc:
                gh.add(f" — {desc}", DIM)
            gh.add(f"  [{n_enabled} enabled / {n_retired} retired/complete]", DIM)
            if n_conflict:
                gh.add(f"  ⚠{n_conflict} STATE CONFLICT", RED)
            return gh

        def retired_line():
            names = [n for n, _ in bucket["retired"]]
            if len(names) <= RETIRED_NAMES + 1:
                shown = ", ".join(names)
            else:
                shown = (", ".join(names[:RETIRED_NAMES])
                         + f" … (+{len(names) - RETIRED_NAMES} more)")
            dispositions = sorted({d for _, d in bucket["retired"]})
            return Line().add(
                f"{sub}✓ {n_retired} retired/complete ({'/'.join(dispositions)}): {shown}",
                DIM)

        if retired_only:
            # Full: header + retired line. Compact: a single collapsed line.
            summary = Line()
            summary.add(head_prefix, DIM)
            summary.add(label, DIM)
            summary.add(f"  [0 enabled / {n_retired} retired/complete] ✓ collapsed", DIM)
            blocks.append(Block(P_RETIRED, [header_line(True), retired_line()], [summary]))
        else:
            if n_running or n_conflict:
                prio = KEEP
            elif n_idle or n_nocensus:
                prio = P_IDLE
            else:
                prio = P_RETIRED
            blocks.append(Block(prio, [header_line(True)], [header_line(False)]))

            # running agents — always visible, one per line (heartbeat detail
            # is dropped in compact mode)
            if bucket["running"]:
                full_agents = [agent_line(sub, "●", GREEN, n, status_word(s),
                                          heartbeat_for(gkey, n))
                               for n, s in bucket["running"]]
                if narrow:
                    # Compact narrow panes keep every running name but do not
                    # spend one row per agent.  ● carries the running state;
                    # the stale '?' suffix and legend remain explicit.
                    entries = [f"● {n}{status_word('')}" for n, _s in bucket["running"]]
                    packed = pack_entries(entries, width, prefix="  ",
                                          cont_prefix="  ", sep=" · ")
                    compact_agents = [Line().add(p, GREEN) for p in packed]
                else:
                    compact_agents = [agent_line(sub, "●", GREEN, n, status_word(s))
                                      for n, s in bucket["running"]]
                blocks.append(Block(KEEP, full_agents, compact_agents))
            # idle agents
            if bucket["idle"]:
                idle = bucket["idle"]
                if len(idle) <= IDLE_COLLAPSE:
                    full_idle = [agent_line(sub, "○", YELLOW, n, status_word(s),
                                            heartbeat_for(gkey, n)) for n, s in idle]
                else:
                    full_idle = [agent_line(sub, "○", YELLOW, n, status_word(s),
                                            heartbeat_for(gkey, n)) for n, s in idle[:4]]
                    full_idle.append(Line().add(
                        f"{sub}○ … (+{len(idle) - 4} more idle, collapsed)", DIM))
                compact_idle = [Line().add(f"{sub}○ {n_idle} idle (collapsed)", DIM)]
                blocks.append(Block(P_IDLE, full_idle, compact_idle))
            # enabled but not in census
            if bucket["no_census"]:
                full_nc = [agent_line(sub, "?", DIM, n, "enabled, not in census")
                           for n in bucket["no_census"][:IDLE_COLLAPSE]]
                if n_nocensus > IDLE_COLLAPSE:
                    full_nc.append(Line().add(
                        f"{sub}? … (+{n_nocensus - IDLE_COLLAPSE} more not in census, collapsed)",
                        DIM))
                compact_nc = [Line().add(
                    f"{sub}? {n_nocensus} enabled but not in census (collapsed)", DIM)]
                blocks.append(Block(P_NOCENSUS, full_nc, compact_nc))
            # retired agents inside a mixed group (counts stay in the header)
            if bucket["retired"]:
                blocks.append(Block(P_RETIRED, [retired_line()], []))

        # --- group output edges -------------------------------------------------
        if gkey == "experiments":
            blocks.append(Block(P_FOOTER, [Line().add(f"{sub}│", DIM)], []))
            q_full = Line()
            q_full.add(f"{sub}└─► ", DIM)
            qtext = f"pool/queue: {len(q_ids)} waiting"
            if q_ids:
                shown = q_ids[:4]
                qtext += " [" + ", ".join(shown) + ("…" if len(q_ids) > 4 else "") + "]"
            q_full.add(f"{qtext} ──► GPU workers ──► logs/results (pool/logs → pool/done)")
            q_compact = Line()
            q_compact.add(f"{sub}└─► ", DIM)
            if narrow:
                q_compact.add(f"pool/queue: {len(q_ids)} waiting → GPU → logs/results")
            else:
                q_compact.add(f"pool/queue: {len(q_ids)} waiting ──► GPU workers ──► logs/results")
            blocks.append(Block(KEEP, [q_full], [q_compact]))

            busy = [(w, ids) for w, ids in workers if ids]
            idle_w = [(w, ids) for w, ids in workers if not ids]
            if busy:
                full_busy = []
                for wi, (wname, ids) in enumerate(workers):
                    if not ids:
                        continue
                    wbar = "└─" if wi == len(workers) - 1 else "├─"
                    ln = Line()
                    ln.add(f"{sub}   {wbar} ", DIM)
                    ln.add(f"{wname}  busy · claimed: {', '.join(ids)}", GREEN)
                    full_busy.append(ln)
                entries = [f"{w}→{','.join(ids)}" for w, ids in busy]
                packed = pack_entries(entries, width,
                                      prefix=f"{sub}   workers: ",
                                      cont_prefix=f"{sub}     ")
                compact_busy = [Line().add(p) for p in packed]
                blocks.append(Block(KEEP, full_busy, compact_busy))
            if idle_w:
                full_idle_w = []
                for wi, (wname, ids) in enumerate(workers):
                    if ids:
                        continue
                    wbar = "└─" if wi == len(workers) - 1 else "├─"
                    full_idle_w.append(Line().add(
                        f"{sub}   {wbar} {wname}  idle (no claimed job)", DIM))
                blocks.append(Block(P_IDLE, full_idle_w, []))
            if not workers:
                blocks.append(Block(P_DETAIL, [Line().add(
                    f"{sub}   (no workers under pool/claimed)", DIM)], []))
        elif gkey == "reviewers":
            blocks.append(Block(P_FOOTER, [Line().add(f"{sub}│", DIM)], []))
            ages = [file_age_s(f, now) for f in findings_files]
            ages = [a for a in ages if a is not None]
            newest = fmt_age(min(ages)) if ages else "-"
            alerts_age = file_age_s(os.path.join(reviews_dir, "ALERTS.md"), now)
            text = f"reviews/*-findings.md ({len(findings_files)} files · newest {newest})"
            if alerts_age is not None:
                text += f" + ALERTS.md ({fmt_age(alerts_age)})"
            ln = Line()
            ln.add(f"{sub}└─► ", DIM)
            ln.add(text + " ──► MANAGER (findings/alerts feedback)")
            blocks.append(Block(P_DETAIL, [ln], []))
        elif gkey == "integration":
            blocks.append(Block(P_FOOTER, [Line().add(f"{sub}│", DIM)], []))
            ledger_age = file_age_s(os.path.join(repo, "results-jev.tsv"), now)
            ledger = (f"results-jev.tsv (results ledger · updated {fmt_age(ledger_age)})"
                      if ledger_age is not None else "results-jev.tsv (results ledger · missing)")
            ln = Line()
            ln.add(f"{sub}└─► ", DIM)
            ln.add(ledger + " ──► MANAGER (landings/verdicts feedback)")
            blocks.append(Block(P_DETAIL, [ln], []))
        elif gkey == "research":
            blocks.append(Block(P_FOOTER, [Line().add(f"{sub}│", DIM)], []))
            research_dir = os.path.join(repo, "docs", "research")
            try:
                n_briefs = len([f for f in os.listdir(research_dir) if f.endswith(".md")])
                text = f"docs/research/ ({n_briefs} briefs)"
            except OSError:
                text = "docs/research/ (missing)"
            ln = Line()
            ln.add(f"{sub}└─► ", DIM)
            ln.add(text + " ──► MANAGER (research briefs)")
            blocks.append(Block(P_DETAIL, [ln], []))
        if not last:
            blocks.append(Block(P_FOOTER, [Line().add(f" {bar}", DIM)], []))

    # --- unclassified warning (always fully visible when present) ---------------
    if unclassified:
        ulines = [Line().add("⚠ UNCLASSIFIED", RED).add(
            " — in census but absent from roster (roster needs updating):", DIM)]
        for name, status in unclassified:
            ln = Line()
            ln.add("   ⚠ ", RED)
            ln.add(f"{name:24.24s} " if not narrow else f"{name:24s} ")
            ln.add(status_word(status), RED)
            ulines.append(ln)
        blocks.append(Block(KEEP, ulines, ulines))
    else:
        blocks.append(Block(P_FOOTER, [Line().add("⚠ UNCLASSIFIED", DIM).add(
            " — in census but absent from roster (roster needs updating): none", DIM)], []))

    # --- state conflicts: roster disabled/retired but census RUNNING -------------
    # Prominent, always by name, never collapsed into a retired line.
    if conflicts:
        clines = [Line().add("⚠ STATE CONFLICT", RED).add(
            " — roster says retired/disabled but census says RUNNING"
            " (roster or census is wrong):", DIM)]
        for name, status, disposition, group in conflicts:
            ln = Line()
            ln.add("   ⚠ ", RED)
            ln.add(f"{name:24.24s} " if not narrow else f"{name:24s} ")
            ln.add(status_word(status), RED)
            ln.add(f"  (roster: {disposition} · group: {group})", DIM)
            clines.append(ln)
        blocks.append(Block(KEEP, clines, clines))

    blocks.append(Block(P_FOOTER, [Line()], []))  # blank spacer

    # --- legend -------------------------------------------------------------------
    full_legend = [
        Line().add("legend: ● running · ○ idle/other (from census) · ? enabled but not in "
                   "census · ✓ retired/complete (roster)", DIM),
        Line().add("       ⚠ unclassified (census, not in roster) · ⚠ STATE CONFLICT "
                   "(roster disabled, census running)", DIM),
        Line().add("       status suffixed '?' = census STALE · hb = heartbeat file age", DIM),
        Line().add("workers from pool/claimed (busy = holds claimed jobs) · "
                   "queue depth from pool/queue", DIM),
        Line().add("sources: swarm/roster.json + pool/agent-census.json (both manager-owned; "
                   "this monitor never writes them)", DIM),
    ]
    short_legend = [Line().add(
        ("legend: ●run ○idle ?no-census ✓retired ⚠warn · '?'=STALE" if narrow else
         "legend: ● running ○ idle ? no-census ✓ retired ⚠ unclass/conflict · '?'=STALE"),
        DIM)]
    blocks.append(Block(KEEP, full_legend, short_legend))

    blocks.append(Block(P_FOOTER, [Line().add(
        f"read-only monitor · repo: {repo} · Ctrl-C to exit", DIM)], []))

    # --- assemble ------------------------------------------------------------------
    def render(block_list, use_compact):
        out = []
        for b in block_list:
            lines = b.compact if (use_compact and b.compact is not None) else b.full
            for ln in lines:
                out.append(ln.render(width, color_on))
        return out

    # Positive heights use the explicit narrow compact variants below;
    # unlimited output takes the full variants above.
    if height is None or height <= 0:
        # Width-specific short lines are used where needed, but no blocks are
        # compacted away: --height 0 and piped output remain FULL output.
        return "\n".join(render(blocks, use_compact=False))
    full_rendered = render(blocks, use_compact=narrow)
    if not narrow and len(full_rendered) <= height:
        return "\n".join(full_rendered)

    # Compact pass: swap in compact variants, then drop sub-KEEP blocks
    # (lowest priority first, bottom-most first) until the frame fits.
    # Entries retain their original block index and whether they are compact.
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
        idx = max(i for i in droppable if cur[i][0] == min_p)
        del cur[idx]

    # Reclaim unused rows with real detail rather than leaving a tall pane
    # blank.  KEEP blocks retain their guaranteed compact representation;
    # lower-priority blocks are restored/upgraded only when they fit whole.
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
                if not entry[3] or b.compact is None:
                    continue
                delta = len(b.full) - len(entry[1])
                if delta > 0 and delta <= remaining:
                    candidates.append((b.priority, delta, idx, "upgrade", b.full))
            else:
                lines = b.compact if b.compact else b.full
                if lines and len(lines) <= remaining:
                    candidates.append((b.priority, len(lines), idx, "restore", lines))
        if not candidates:
            break
        priority, delta, idx, action, lines = max(
            candidates, key=lambda c: (c[0], c[1], -c[2]))
        if action == "upgrade":
            entry = next(e for e in cur if e[2] == idx)
            entry[1] = list(lines)
            entry[3] = False
        else:
            b = blocks[idx]
            cur.append([priority, list(lines), idx, bool(b.compact)])

    cur.sort(key=lambda entry: entry[2])
    rendered = [ln.render(width, color_on) for _, lines, _, _ in cur for ln in lines]
    if len(rendered) > height:
        # Last resort: only KEEP blocks remain and they still exceed the
        # height. Emit ALL of them plus a visible warning under the title —
        # never silently slice off warnings.
        warn = Line().add(
            f"⚠ HEIGHT OVERFLOW — {len(rendered)} critical lines > {height} rows; "
            f"nothing dropped silently (enlarge the pane or pass --height 0)", RED)
        rendered = [rendered[0], warn.render(width, color_on)] + rendered[1:]
    return "\n".join(rendered)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Live swarm topology map for the m5 dashboard (read-only).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--once", action="store_true",
                   help="print a single frame and exit (no refresh loop)")
    p.add_argument("--refresh", type=float, default=DEFAULT_REFRESH, metavar="SECONDS",
                   help="auto-refresh interval")
    p.add_argument("--width", type=int, default=None, metavar="COLUMNS",
                   help="override terminal width (default: detected, clamped 40–200)")
    p.add_argument("--height", type=int, default=None, metavar="ROWS",
                   help="compact output to ROWS rows (default: detected terminal height "
                        "on a TTY; unlimited when piped). 0 = never compact")
    args = p.parse_args(argv)
    if args.refresh <= 0:
        p.error("--refresh must be > 0")
    if args.width is not None and args.width < 40:
        p.error("--width must be >= 40")
    if args.height is not None and args.height < 0:
        p.error("--height must be >= 0 (0 = unlimited)")
    return args


def main(argv=None):
    args = parse_args(argv)

    def _term(_sig, _frm):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)

    color_on = sys.stdout.isatty()

    def detect_width():
        if args.width is not None:
            return args.width
        try:
            return max(40, min(shutil.get_terminal_size((120, 30)).columns, 200))
        except Exception:
            return 120

    def detect_height():
        if args.height is not None:
            return args.height if args.height > 0 else None
        if not sys.stdout.isatty():
            return None  # piped: no terminal to fit — full frame
        try:
            return shutil.get_terminal_size((120, 30)).lines
        except Exception:
            return None

    try:
        while True:
            frame = build_frame(detect_width(), color_on, refresh=args.refresh,
                                height=detect_height())
            if args.once:
                write_frame(sys.stdout, frame, color_on, once=True)
                return 0
            write_frame(sys.stdout, frame, color_on, once=False)
            time.sleep(args.refresh)
    except KeyboardInterrupt:
        sys.stdout.write(f"\n{DIM if color_on else ''}topology monitor stopped"
                         f"{RESET if color_on else ''}\n")
        sys.stdout.flush()
        return 0


if __name__ == "__main__":
    sys.exit(main())
