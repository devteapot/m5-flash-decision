# Observability — Rex swarm dashboard

The m5-flash-decision swarm is monitored through a [Rex](https://www.superlogical.com/rex/docs) session
named **`m5-swarm-dashboard`** running on the Rex server (this machine). Rex is a
client-server terminal multiplexer: the session and its terminal panes ("blocks")
live on the server, and you view them from a Rex client app.

Built by the observability team (Rex-platform agent). Monitor scripts themselves
(`pool.sh`, `jobs.py`, `ledger.py`, `alerts.sh`, `swarm.sh`) are built by the
obs-monitors agent in `tools/monitor/`.

## What the dashboard shows

Session label: **`m5-swarm-dashboard`** (label is stable; the session ID changes on every rebuild).

**Window `monitors`** — 2×2 grid:

| Pane | Block label | What it shows | Position / size |
| --- | --- | --- | --- |
| Pool | `pool` | `tools/monitor/pool.sh` — job pool state (queue / claimed / done) | top-left, 45% × 50% |
| Jobs | `jobs` | `tools/monitor/jobs.py` — active jobs detail (the big pane) | top-right, 55% × 60% (largest) |
| Ledger | `ledger` | `tools/monitor/ledger.py` — results ledger (results-jev.tsv) | bottom-left, 45% × 50% |
| Swarm | `swarm` | `tools/monitor/swarm.sh` — reviewer-swarm status | bottom-right, 55% × 40% |

**Window `alerts`**:

| Pane | Block label | What it shows | Position / size |
| --- | --- | --- | --- |
| Alerts | `alerts` | `tools/monitor/alerts.sh` — CRITICAL alerts (reviews/ALERTS.md) | top, 100% × 50% |
| Findings | `findings` | `tail -n 300 -f` of the newest `reviews/*-findings.md` (picked when the block starts) | bottom, 100% × 50% |

All monitor blocks are created `--keep-open`, so a crashed or exited monitor
never closes its pane. Each monitor block runs a small wait-and-exec wrapper:
while its script is missing from `tools/monitor/` the pane prints
`waiting for monitors: <path> not found yet (starts automatically when it
appears)` and **starts the script automatically within ~5 seconds of the file
appearing** (polls every 5 s, then `exec`s it — `bash` for `.sh`, `python3` for
`.py`). No manual rewiring is needed when obs-monitors delivers the scripts.

Current session ID (rebuilt 2026-12-21 ~11:59 UTC):
`session:01a29878-03b6-70c1-9e4d-f0c05e204d01`

- window `monitors`: `window:01a29878-03c6-712a-832c-a55a84f4d174`
  - `pool` `block:01a29878-03c5-7060-a061-b86fceb7d77d`
  - `jobs` `block:01a29878-03e8-783f-ac99-caad7d7e7ff2`
  - `ledger` `block:01a29878-03f9-775a-83c9-7f28ad11aecd`
  - `swarm` `block:01a29878-040c-7054-90a1-fd188404255e`
- window `alerts`: `window:01a29878-041d-7807-97ac-80eeec5926b1`
  - `alerts` `block:01a29879-eb12-7e22-b62a-6a8923cf1c87` (restarted once, see below)
  - `findings` `block:01a29878-0440-760b-a5f8-e620270526f4`

## How to attach (user)

There is no `rex attach` CLI command — viewing a session happens in the Rex
client app. Your MacBook ("Diego's MacBook Pro", Rex 1.0.2) is already connected
to this server over Tailscale (`rex.taila4270b.ts.net`):

1. Open **Rex.app** on your Mac (it reconnects to this server automatically).
2. Select the session **`m5-swarm-dashboard`** in the session list/switcher.
   The `monitors` window is the active one; switch to the `alerts` window tab
   for alerts + findings.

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
```

Restart a single pane (e.g. after its monitor script was fixed or replaced
while the pane was running — the wait-and-exec wrapper runs a script only
once, so a pane that caught a half-written file keeps showing the old error
until restarted):

```sh
tools/monitor/start-dashboard.sh --restart-pane alerts   # pool|jobs|ledger|swarm|alerts|findings
```

This closes the named block and recreates it in the same position (same
anchor, direction, and ratio) with its monitor command. This is how the
`alerts` pane was recovered after it initially caught `alerts.sh` mid-write
(syntax error); the pane now renders the live alerts monitor.

The script (`tools/monitor/start-dashboard.sh`, committed):

1. Does nothing (exit 0) if `m5-swarm-dashboard` already exists, unless
   `--rebuild` is passed — safe to run any number of times.
2. Creates the session via `session.create` with **no initial windows**, then
   adds every block with `rex run` / `rex split`. (Blocks created this way carry
   no client ownership; `session.create` initial-window blocks stay owned by the
   creating client, and a dead CLI client would keep its pane at 80×24 and
   ignore the app's resize requests. The script warns if any block ends up
   owned.)
3. Builds the exact layout above (ratios: right column 55%, jobs keeps top 60%
   of it; left column split 50/50; alerts window split 50/50), labels every
   block and window, and makes `monitors` the active window.
4. Prints the new session/window/block IDs and a verification hint.

Requires `rex` and `jq` on PATH. Run it on the machine running the Rex server.

## Verification (no TTY needed)

```sh
# every pane renders:
for b in pool jobs ledger swarm alerts findings; do
  echo "--- $b"; rex capture -s m5-swarm-dashboard -b "$b" --trim | head -5
done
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
- `results-jev.tsv` and `reviews/` are gitignored working state; the dashboard
  reads them live from disk, nothing is copied into git.
- Monitor scripts print local time (CET on this machine), not UTC.
