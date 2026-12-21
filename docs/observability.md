# Observability — Rex swarm dashboard

The m5-flash-decision swarm is monitored through a [Rex](https://www.superlogical.com/rex/docs) session
named **`m5-swarm-dashboard`** running on the Rex server (this machine). Rex is a
client-server terminal multiplexer: the session and its terminal panes ("blocks")
live on the server, and you view them from a Rex client app.

Built by the observability team (Rex-platform agent). **All monitor scripts in
`tools/monitor/` are now owned by obs-dashboard** (the original panels were
built by the obs-monitors agent; ownership transferred with the height-aware
compact-rendering mandate). Shared rendering/loop machinery lives in
`tools/monitor/monitor_kit.py`; tests are in `tools/monitor/test_monitors.py`;
the session wiring is `tools/monitor/start-dashboard.sh`.

## What the dashboard shows

Session label: **`m5-swarm-dashboard`** (label is stable; the session ID changes on every rebuild).

**Window `monitors`** — 2×2 grid:

| Pane | Block label | What it shows | Position / size |
| --- | --- | --- | --- |
| Pool | `pool` | `tools/monitor/pool.sh` (wrapper) → `pool_mon.py` — job pool state (queue / claimed / done), height-aware | top-left, 45% × 50% |
| Jobs | `jobs` | `tools/monitor/jobs.py` — active jobs detail (the big pane; unchanged, verified clean) | top-right, 55% × 60% (largest) |
| Ledger | `ledger` | `tools/monitor/ledger.py` — results ledger (results-jev.tsv), height-aware | bottom-left, 45% × 50% |
| Swarm | `swarm` | `tools/monitor/swarm.sh` (wrapper) → `swarm_mon.py` — reviewer-swarm vitals, height-aware | bottom-right, 55% × 40% |

**Window `alerts`**:

| Pane | Block label | What it shows | Position / size |
| --- | --- | --- | --- |
| Alerts | `alerts` | `tools/monitor/alerts.sh` (wrapper) → `alerts_mon.py` — CRITICAL/WARNING alerts (reviews/ALERTS.md), height-aware | top, 100% × 50% |
| Findings | `findings` | `tail -n 300 -f` of the newest `reviews/*-findings.md` (picked when the block starts) | bottom, 100% × 50% |

**Window `experiments`** (full window, single pane):

| Pane | Block label | What it shows | Position / size |
| --- | --- | --- | --- |
| Training | `training` | `tools/monitor/training.py` — live training curves for every claimed job (5 s refresh) | full window |

**Window `topology`** (full window, single pane):

| Pane | Block label | What it shows | Position / size |
| --- | --- | --- | --- |
| Topology | `topology` | `tools/monitor/topology.py` — ASCII swarm topology: roster/census state, pool overlay, heartbeats (10 s refresh) | full window |

All monitor blocks are created `--keep-open`, so a crashed or exited monitor
never closes its pane. Each monitor block runs a small wait-and-exec wrapper:
while its script is missing from `tools/monitor/` the pane prints
`waiting for monitors: <path> not found yet (starts automatically when it
appears)` and **starts the script automatically within ~5 seconds of the file
appearing** (polls every 5 s, then `exec`s it — `bash` for `.sh`, `python3` for
`.py`). No manual rewiring is needed when obs-monitors delivers the scripts.

## Window `experiments` — training curves (`tools/monitor/training.py`)

Read-only, auto-refreshes every 5 s, clean Ctrl-C/SIGTERM. For every claimed job
(`pool/claimed/<worker>/<id>.json` + `pool/logs/<id>.log`) it shows one row:
job/worker, step/max and progress %, latest `train_nll`/`train_brier`, recent-window
mean NLL and trend (both computed over exactly the **last 10** current-attempt
samples; trend = half-split delta, ↓/↑/→), a compact Unicode sparkline of the
**last N** NLL samples where **N = the spark column width (6–24, depends on pane
width**; newest sample at the right, dim `·` pads missing samples), current-attempt
pace (ms/step) and ETA, preemption count, and a STATE column (`aN` = attempt N, or
`build` / `no-log` / `restart`). The footer states both window sizes exactly
(`MEAN/TREND = last 10 …`, `SPARK = last N …` with the live N) and shows the queued
count and idle workers. Layout adapts to 100–140+ columns; long descriptions are
truncated with `…` and never break alignment.

**Current-attempt semantics** (Modal preemptions restart from step 0 and append to
the same log): a new attempt is detected by a `command: cmake …` restart marker
(local or `[modal]` echo) *or* by a decreasing step counter. Sparklines, "latest"
values, mean, trend, pace and ETA are computed from the **current attempt only** —
pre-preemption losses are never mixed into the curve. Only fully-formed metric
lines (`step 3000 (376.3s): train_nll=0.5695 train_brier=0.0294`) are parsed;
torn/half-written lines are skipped (the whole log is re-read each refresh, so a
torn line heals itself). A restart with no new samples yet shows `STATE=restart`
with an empty curve.

Manual/non-interactive use (also handy for testing):

```sh
tools/monitor/training.py --once --width 120   # single plain frame, then exit
tools/monitor/training.py --refresh 2          # faster refresh
tools/monitor/training.py --once --refresh 5 --width 140
```

Color is emitted only when stdout is a TTY, so piped/`--once` output is plain text.

## Window `topology` — swarm map (`tools/monitor/topology.py`)

Read-only, auto-refreshes every 10 s, clean Ctrl-C/SIGTERM; same
`--once` / `--refresh SECONDS` / `--width COLUMNS` options, plus `--height ROWS`
(see *Compact mode* below). Renders an ASCII/Unicode topology (not a table):
`USER ⇄ REX DASHBOARD ⇄ OBSERVABILITY ⇄ MANAGER (/root)`, the manager's fan-out
to the experiment / reviewer / integration / research groups (any group present
in the roster appears automatically), experiments → pool queue → live GPU
workers → logs/results, reviewers → findings + ALERTS → back to manager, and
integrator → results ledger → back to manager.

**Sources of truth (both manager-owned; monitors never write them):**

- **`swarm/roster.json`** — nodes, groups, and enabled/retired state
  (`agents.<name>.enabled` / `.disposition`). The manager edits this as the
  swarm evolves.
- **`pool/agent-census.json`** — running/idle state: a manager-refreshed
  snapshot (`captured_at` ISO timestamp, `agents[{name,status}]`,
  `source: tools.agents.list`). **Manager refresh routine:** the manager
  periodically re-runs its agent-list tool and rewrites this file (bumping
  `captured_at`); the panel reads it live every 10 s. If the census is not
  refreshed, the panel says so — see below.

**State semantics:**

- `● running` / `○ idle` — from the census; `? enabled, not in census` — roster
  says enabled but the snapshot lacks the agent; `✓ retired/complete` — from the
  roster (collapsed with counts when long).
- **STALE**: when `captured_at` is older than **15 minutes**, the header shows
  `STALE (>15m)`, a red banner appears, and every census-derived status is
  suffixed with `?`. Refresh routine: manager rewrites
  `pool/agent-census.json`; the banner clears on the next frame.
- **UNCLASSIFIED**: agents present in the census but absent from the roster are
  listed in a red `⚠ UNCLASSIFIED` section — always in full, never collapsed —
  as a warning so the roster evolves with the swarm (manager adds them to
  `swarm/roster.json` or retires them).
- **STATE CONFLICT**: a roster-retired/disabled agent that the census reports
  as **running** is *not* hidden in a collapsed retired line — it is surfaced
  in a red `⚠ STATE CONFLICT` section, always by name (with its roster
  disposition and group), plus a `⚠N STATE CONFLICT` marker on its group
  header. Investigate: either the roster disposition is stale or the census is.
- Long idle/retired lists are collapsed with counts; **every running or
  unclassified agent stays visible**.

**Compact mode (`--height ROWS`)**: when the frame would exceed the available
rows, nonessential content is collapsed or dropped lowest-priority-first until
it fits — retired-only groups collapse to one line, idle/no-census lists become
count lines, group descriptions, heartbeat details, output-edge lines
(findings/ledger/research), the long legend and footers are dropped, and busy
workers pack into a wrapped paragraph. **Never dropped**: the top chain, census
staleness, every running agent, the live queue/workers, unclassified and
state-conflict warnings, and a short one-line legend. If even those exceed the
height, all of them are emitted with a visible `⚠ HEIGHT OVERFLOW` warning
directly under the title — warnings are never silently sliced off. Defaults:
`--height` not given → detected terminal height on a TTY (so a Rex pane
auto-compacts to its size), unlimited when piped; `--height 0` disables
compaction entirely. `build_frame(..., height=N)` exposes the same behavior
programmatically.
- **Pool overlay** (live, from `pool/queue` + `pool/claimed`): queue depth with
  job ids and each known worker's claimed job id(s) (`busy` vs `idle`).
  Nothing is hardcoded — job ids and statuses are re-derived every frame.
- **Heartbeats**: reviewer rows show the age of their `reviews/*-findings.md`
  file (name-matched, e.g. `reviewer-kernels` → `kernel-findings.md`); the
  integrator row shows `reviews/integrator-state.md` age. Missing optional
  files render as `-` and never crash the panel.

## Height-aware compact rendering (all monitors)

Every monitor except `jobs.py` (verified clean; its 15-line frame fits its large
pane with margin, so it was intentionally left unchanged) and the `findings`
tail shares the same machinery in **`tools/monitor/monitor_kit.py`**
(owned by obs-dashboard): priority-tagged blocks with full + compact variants,
a fitting engine, and a standard refresh loop.

**Options (all monitors):** `--once` (single frame, then exit), `--refresh
SECONDS`, `--width COLUMNS`, `--height ROWS`. Height default: detected terminal
height on a TTY (a Rex pane auto-compacts to its size), unlimited when piped;
`--height 0` means full output, never compact. Refresh rates are unchanged
(pool 5 s, jobs 5 s, ledger 10 s, alerts 10 s, swarm 15 s, training 5 s,
topology 10 s). All monitors are read-only and exit cleanly on Ctrl-C/SIGTERM.

**No silent clipping.** When a frame exceeds the available rows, sub-critical
blocks are dropped lowest-priority-first (bottom-most first) and compact
variants carry explicit `(collapsed)` / `(+N more)` markers. Critical blocks are
never dropped; if even they cannot fit, a visible `⚠ HEIGHT OVERFLOW` warning
is inserted under the title. In continuous TTY mode each frame is written as
CLR + frame with **no trailing newline**, so an exact-height frame cannot scroll
old titles into scrollback (`--once`/piped output keeps the newline).

**Per-monitor priority rules** (KEEP = never dropped):

| Monitor | KEEP (always preserved) | Collapses first |
| --- | --- | --- |
| `pool_mon.py` (via `pool.sh`) | title+timestamp, queue/claimed/done counts + daemon, every busy worker + claimed job IDs | queued ID list, idle workers, done history, separators/footer |
| `ledger.py` | title+timestamp+row count, BEST val_nll OVERALL row, latest result rows | best-per-metric table, status counts, canonical 3-seed detail, footer |
| `alerts_mon.py` (via `alerts.sh`) | title+timestamp, ALERTS.md status, newest CRITICAL/WARNING entries (explicit older-entries markers) | findings file list, other entries, separators/footer |
| `swarm_mon.py` (via `swarm.sh`) | title+timestamp, branch/worktree/disk/findings vitals | recent commit log, separators/footer |
| `training.py` / `topology.py` | see their sections above | see their sections above |

**Wrappers:** `pool.sh`, `swarm.sh`, `alerts.sh` are now thin compatibility
wrappers that `exec python3` the corresponding `*_mon.py` implementation, so
the existing `start-dashboard.sh` wiring (`bash tools/monitor/<name>.sh`) and
any external references keep working unchanged — no wiring change was required.
`ledger.py` was refactored in place. `jobs.py` and the `findings` tail were not
modified.

## Current session ID (verified 2026-12-21 ~13:11 UTC):
`session:01a29878-03b6-70c1-9e4d-f0c05e204d01`

The session ID above changes only on `--rebuild` (or a server restart).
**`--update` preserves the session ID and all current panes** — it only adds
missing windows/panes (see below). The IDs below were read back from Rex after
the live update and pane restarts; use `rex block ls`/`rex window ls` for the
authoritative current IDs after any later restart.

- window `monitors`: `window:01a29878-03c6-712a-832c-a55a84f4d174`
  - `pool` `block:01a298b9-b766-788c-bf7f-bbef6dc18c81`
  - `jobs` `block:01a2987f-061d-7af6-a0de-389a68dcb8a5`
  - `ledger` `block:01a298b9-b7b8-773c-90e6-4e15aef388f3`
  - `swarm` `block:01a298b9-b85c-7c2d-aa5f-0acc9c28842d`
- window `alerts`: `window:01a29878-041d-7807-97ac-80eeec5926b1`
  - `alerts` `block:01a298b9-b80a-7abb-9066-1436362321c2`
  - `findings` `block:01a29878-0440-760b-a5f8-e620270526f4`
- window `experiments`: `window:01a298a6-f812-703e-9687-54fe67ba444c`
  - `training` `block:01a298aa-7c98-7f0b-9407-0b3fd4e16ceb`
- window `topology`: `window:01a298a6-f850-794b-8551-37e19b5f2ed0`
  - `topology` `block:01a298aa-7cf5-7d53-85d2-a2b1138016d2`

Live verification on 2026-12-21: `--update` retained the session, all six
original blocks, and both original windows; a second update added nothing.
Both new blocks report `rect=[0,0,1,1]` (full window). After compacting the
four original monitors, repeated captures of pool/ledger/alerts/swarm showed
exactly one title per pane, advancing timestamps, and no scrollback growth;
all eight panes have nonzero layout rectangles and remain live. The monitor
suite passes 54/54 tests, including real pseudo-terminal exact-height refresh
tests and live-frame critical-value checks.

## How to attach (user)

There is no `rex attach` CLI command — viewing a session happens in the Rex
client app. Your MacBook ("Diego's MacBook Pro", Rex 1.0.2) is already connected
to this server over Tailscale (`rex.taila4270b.ts.net`):

1. Open **Rex.app** on your Mac (it reconnects to this server automatically).
2. Select the session **`m5-swarm-dashboard`** in the session list/switcher.
   The `monitors` window is the active one. Switch to `experiments` for live
   training loss/Brier curves, `topology` for the current swarm map, or
   `alerts` for alerts + findings.

An agent can also switch your app to the dashboard for you (the app must have
Remote Control enabled — it currently does):

```sh
rex client list                      # find your app's client ID (currently 2352dd)
rex -C 2352dd do session.select session_id=session:01a29878-03b6-70c1-9e4d-f0c05e204d01
```

Read-only inspection without attaching (from any shell on this machine):

```sh
rex ls                                                    # list sessions
rex capture -s m5-swarm-dashboard -b jobs --trim          # read one pane
rex capture -s m5-swarm-dashboard -b findings --trim | tail -30
rex session inspect m5-swarm-dashboard --json             # layout + IDs
```

## Key binding and status action

**`Ctrl+B`, then `S`** runs the `m5_status` action: a one-line swarm summary.

```
m5 swarm: best val_nll=0.709035 | active jobs=3 | alerts=2
```

- **best val_nll** — lowest `val_nll` over all rows of `results-jev.tsv` with a
  numeric value (the same "best overall" the `ledger` pane shows; diagnostic
  and discard rows are included — see the status column for context, e.g.
  0.709035 is a diagnostic row, best `keep` row is 0.722227).
- **active jobs** — job files claimed by workers under `pool/claimed/<worker>/`.
- **alerts** — `## ` entries in `reviews/ALERTS.md`.

Also available from the command palette ("M5 Swarm Status") and the CLI:

```sh
rex do m5_status
```

Notes:

- The action is named **`m5_status`**, not `m5.status`: Rex reserves dotted
  action names for client and block-type actions and rejects dots in
  `rex.action` names (verified: `rex config check` errors with
  `a dotted name belongs to a client or a block type`).
- `Ctrl+B` was free (no prior `init.lua` existed, keymap was empty). Caveat:
  once `Ctrl+B` starts a sequence it no longer reaches the terminal by itself;
  programs that need a literal `Ctrl+B` must receive it another way.
- The action is deliberately robust: every file read and the job-count command
  are wrapped in `pcall`; missing files render as `?` instead of failing.

### Where the action lives

- Live config: `~/.config/rex/init.lua` on the server, in the marked section
  `=== m5-flash-decision observability: swarm status (start|end) ===`.
  The file did not exist before; the section was appended, nothing clobbered.
- Committed copy: **`tools/monitor/m5-status.lua`** (this repo). To install or
  update: append the marked section to `~/.config/rex/init.lua`, then:

```sh
rex config check && rex config reload   # reload is required after edits
rex do m5_status                        # verify
```

## Rebuilding after a server restart

Rex server state is in memory; if the server restarts, the session is gone.
Rebuild the whole dashboard with the idempotent script:

```sh
tools/monitor/start-dashboard.sh            # create; no-op if already running
tools/monitor/start-dashboard.sh --rebuild  # destroy existing session, recreate
tools/monitor/start-dashboard.sh --update   # add ONLY missing new windows/panes
```

**`--update`** is the non-destructive way to pick up new dashboard panels on a
live session: it adds only the missing `experiments` (training.py) and
`topology` (topology.py) windows/panes, **preserves the existing session ID and
every current pane**, never kills or rebuilds anything, and is safe to run
repeatedly (a second run reports "already present — skipping" and changes
nothing). Use it instead of `--rebuild` when the session is already attached
and you just want the new panels. (If a target window exists but its pane is
missing, the pane is added beside an existing block in that window and the
script says so; `--rebuild` gives the clean full-window layout.)

Restart a single pane (e.g. after its monitor script was fixed or replaced
while the pane was running — the wait-and-exec wrapper runs a script only
once, so a pane that caught a half-written file keeps showing the old error
until restarted):

```sh
tools/monitor/start-dashboard.sh --restart-pane alerts   # pool|jobs|ledger|swarm|alerts|findings|training|topology
```

This closes the named block and recreates it in the same position (same
anchor, direction, and ratio) with its monitor command. This is how the
`alerts` pane was recovered after it initially caught `alerts.sh` mid-write
(syntax error); the pane now renders the live alerts monitor. For the
full-window panes `training` and `topology` the script splits a replacement
off the old block and then closes the old one, so the pane keeps its window;
if it does not fill the window afterwards, focus it and run `rex zoom`
(or use `--rebuild`).

The script (`tools/monitor/start-dashboard.sh`, committed):

1. Does nothing (exit 0) if `m5-swarm-dashboard` already exists, unless
   `--rebuild` or `--update` is passed — safe to run any number of times.
   `--update` takes a separate non-destructive path (add missing windows/panes
   only; session ID and current panes preserved; idempotent) and never reaches
   the kill/recreate code.
2. Creates the session via `session.create` with **no initial windows**, then
   adds every block with `rex run` / `rex split`. (Blocks created this way carry
   no client ownership; `session.create` initial-window blocks stay owned by the
   creating client, and a dead CLI client would keep its pane at 80×24 and
   ignore the app's resize requests. The script warns if any block ends up
   owned.)
3. Builds the exact layout above — four windows: `monitors` (ratios: right
   column 55%, jobs keeps top 60% of it; left column split 50/50), `alerts`
   (split 50/50), and the full-window `experiments` (training.py) and
   `topology` (topology.py) windows — labels every block and window, and makes
   `monitors` the active window.
4. Prints the new session/window/block IDs and a verification hint.

Requires `rex` and `jq` on PATH. Run it on the machine running the Rex server.

## Verification (no TTY needed)

```sh
# every pane renders:
for b in pool jobs ledger swarm alerts findings training topology; do
  echo "--- $b"; rex capture -s m5-swarm-dashboard -b "$b" --trim | head -5
done
# the new monitors also run standalone, non-interactively:
tools/monitor/training.py --once --width 120
tools/monitor/topology.py --once --width 120            # full frame (piped = unlimited height)
tools/monitor/topology.py --once --width 100 --height 40  # compact: fits 40 rows
tools/monitor/topology.py --once --width 80 --height 24   # compact: fits 24 rows
# the original monitors (wrapper paths work identically):
bash tools/monitor/pool.sh   --once --width 120                 # full frame
bash tools/monitor/pool.sh   --once --width 100 --height 15     # compact quadrant size
python3 tools/monitor/ledger.py --once --width 80 --height 12
bash tools/monitor/alerts.sh --once --width 100 --height 15
bash tools/monitor/swarm.sh  --once --width 80 --height 12
# monitor unit + pty integration tests (stdlib only, temp dirs — never touch
# real pool state; pty tests prove no scrollback accumulation at exact height):
python3 tools/monitor/test_monitors.py
# layout geometry (rect = [x, y, w, h] fractions of the window):
rex api call session.view "{\"session_id\":\"$(rex ls --json | jq -r '.sessions[] | select(.label=="m5-swarm-dashboard") | .session_id')\"}" \
  | jq -r '.. | objects | select(has("rect") and has("block_id")) | "\(.block_id) \(.rect)"'
# status action:
rex do m5_status
# key binding registered:
rex keymap | grep m5_status
```

Verified 2026-12-21 ~13:01 CET: all six panes render **live** monitor output
(`pool`: queue 2 / claimed 3 / done 86, daemon up, 5 s refresh; `jobs`: three
active jobs with step progress, 5 s refresh; `ledger`: 77 rows, best val_nll
0.709035, 10 s refresh; `swarm`: branch/worktrees/disk vitals, 15 s refresh;
`alerts`: ALERTS.md head+tail, 10 s refresh; `findings`: tail -f of
`reviews/perf-training-findings.md`); refresh timestamps advance between
captures; geometry matches the table above; no block is client-owned;
`rex do m5_status` returns live values; `rex keymap` shows
`ctrl+b s → m5_status`. Earlier (before obs-monitors delivered the scripts)
the five monitor panes showed the `waiting for monitors` placeholder and
auto-started each script within ~5 s of the file appearing — verified
end-to-end with a scratch session.

## Caveats

- The `findings` pane follows the newest `reviews/*-findings.md` **as of block
  start**; if a newer findings file appears later, restart that pane
  (`start-dashboard.sh --restart-pane findings`) to follow the new file.
- The wait-and-exec wrapper runs each monitor script **once**. If a pane
  started while its script file was still being written (or the script crashes),
  the pane keeps the old output/error until you run
  `start-dashboard.sh --restart-pane LABEL`. Blocks are `--keep-open`, so the
  evidence stays visible meanwhile.
- Monitor panes assume the scripts in `tools/monitor/` are self-refreshing
  (long-running) — they are ("Auto-refreshes in place every N s").
- All monitors emit color only on a TTY; `rex capture` and piped `--once`
  output is plain text. All accept `--once`, `--refresh SECONDS`, `--width
  COLUMNS`, `--height ROWS` for non-interactive testing (compact mode default =
  detected TTY height, unlimited when piped, `0` = full output). `jobs.py`
  predates the shared options and was left unchanged (verified clean).
- In continuous TTY mode each frame is written as CLR + frame with **no
  trailing newline**, so an exact-terminal-height frame cannot scroll old
  titles into scrollback (a trailing newline at exact height scrolls one row
  per cycle). `--once` and piped streams keep the trailing newline. This is
  covered by pty integration tests in `test_monitors.py` (`PtyScrollTests`);
  `M5_MONITOR_REPO` overrides the repo root for those tests.
- Height compaction only helps when a frame's *critical* content fits the pane;
  if a pane is shorter than the critical lines, the monitor shows a loud
  `⚠ HEIGHT OVERFLOW` warning rather than clipping silently — enlarge the pane
  or adjust the layout in that case.
- The `topology` panel's running/idle data is only as fresh as the manager's
  last `pool/agent-census.json` refresh: past 15 minutes it marks the census
  STALE and suffixes census-derived statuses with `?`. `swarm/roster.json`
  and `pool/agent-census.json` are manager-owned — monitors read them but
  never write them; add new swarm agents to the roster (or the panel flags
  them ⚠ UNCLASSIFIED).
- `results-jev.tsv` and `reviews/` are gitignored working state; the dashboard
  reads them live from disk, nothing is copied into git.
- Monitor scripts print local time (CET on this machine), not UTC.
