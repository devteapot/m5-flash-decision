# Repository & Worktree Hygiene Policy

Scope: `/home/carlid/dev/m5-flash-decision` (main repo) and all registered
git worktrees. Owner: the `hygiene` operations agent. Scanner:
`tools/hygiene.py` (read-only, stdlib-only); tests: `tools/test_hygiene.py`.

## Rules

1. **Active, queued, and claimed worktrees are immutable.** Any path
   referenced by a current `pool/queue/*.json` or `pool/claimed/*/*.json`
   job is strictly off-limits: no moves, no edits, no cleanup. A worktree
   whose experiment family shows `running` in a fresh
   `pool/agent-census.json` (< 15 min old) is likewise off-limits.
   Queue state is live — re-check immediately before any operation.

2. **No destructive git operations.** Never run `git clean`, `git reset`
   (hard), `git checkout -- .`, or manual `mv`/`rm` on worktrees or
   experiment data. Uncommitted work is preserved by default; when in
   doubt, leave it alone and report.

3. **Nested worktrees belong outside the main repo.** Registered worktrees
   must live as siblings of the main repo (e.g. `/home/carlid/dev/m5-loop8`),
   not inside it (`/home/carlid/dev/m5-flash-decision/m5-loop8`). Nested
   worktrees make `git status` noisy and are a hygiene backlog item.
   Relocation uses `git worktree move <old> <new>` only — never manual `mv`.
   Do not "fix" nesting by adding paths to `.gitignore`; that hides the
   problem instead of solving it.

4. **Historical logs are not rewritten.** `pool/done/*.json`,
   `pool/logs/*`, `results*.tsv`, and `reviews/` are append-only history.
   Paths inside old job records keep pointing at the locations that were
   current when the job ran; do not edit them after a move.

5. **Every move is verified and reported.** A relocation is allowed only
   when all of the following hold, verified by a fresh scan immediately
   before the move:
   - the destination path does not exist;
   - no current `pool/queue/*.json` or `pool/claimed/*/*.json` references
     the source path (any mention in any JSON field counts);
   - `pool/agent-census.json` is present and fresh (< 15 min, judged by the
     older of file mtime and `captured_at`) and shows no `running` agent for
     the worktree's experiment family (e.g. `loop8` blocks `m5-loop8g`);
   - the worktree's `git status --porcelain` is empty (no uncommitted or
     untracked content);
   - the registered source path exists on disk.
   
   If any condition fails or cannot be verified, skip and report — never
   force. After each move verify: `git worktree list` shows the new path,
   `git -C <destination> status` is clean and functional, and the main-repo
   `git status` no longer lists the old nested path. Report exact paths
   moved (or reasons skipped) to the manager.

6. **Missing state must not crash tooling.** Scanners and monitors treat
   missing files (pool dir, census, `daemon.pid`) as "absent/unknown" and
   assess conservatively (unknown ⇒ blocked), never as permission to act.

## Scanner

```
python3 tools/hygiene.py             # human-readable single scan
python3 tools/hygiene.py --once      # same single scan, explicit
python3 tools/hygiene.py --json      # machine-readable report
python3 tools/test_hygiene.py -v     # stdlib test suite
```

Exit codes: `0` = no findings, `1` = findings present (nested worktrees,
missing registered paths, stale `daemon.pid`), `2` = scan error. The
scanner is single-pass and read-only; the only git commands it runs are
`git worktree list --porcelain` and `git status --porcelain`. It reports:
nested registered worktrees, missing worktree paths, untracked top-level
directories, current pool references per worktree, `daemon.pid` staleness,
census freshness/running agents, and which nested worktrees are **safe** vs
**blocked** to move (with reasons). `pool/done/` history is deliberately
not scanned for references.

## Routine backlog review

Run the scanner before each operations shift. Current known backlog:
nested registered worktrees inside the main repo (see scanner output for
the live list and per-worktree safe/blocked assessment). Relocate only
what the scanner reports **safe**, one worktree at a time, re-scanning
between moves.
