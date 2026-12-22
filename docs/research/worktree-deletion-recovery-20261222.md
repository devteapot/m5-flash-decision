# Worktree Deletion Recovery Record — pod-data

**Date:** 2026-12-22 ~07:47Z
**Context:** Lead directive "Stop all deletions now" — recovery info for 3 worktrees removed before inventory-only clarification.

## Removed worktrees (all were detached HEAD, no branch refs lost)

### 1. /home/carlid/dev/m5-p1-d1ee891
- **HEAD:** `d1ee891155331e66d2287731985a46c99638c787` (detached — commit still resolvable in repo)
- **Branch ref:** none (was detached HEAD)
- **Recovery:** `git worktree add /home/carlid/dev/m5-p1-d1ee891 d1ee891`
- **Data:** was byte-identical copy of `/home/carlid/dev/m5-p1-ref/data/` (frozen worktree still exists at 0a7cd54)
- **Result proof:** jobs e9d36ebc/f7aff0ba/ac9e49b5 were technically stopped (exit=1); done JSONs + logs preserved in `/home/carlid/dev/m5-flash-decision/pool/done/` and `pool/logs/`; preemption disclosure merged on main (6575ba8)

### 2. /home/carlid/dev/m5-p2-d1ee891
- **HEAD:** `d1ee891155331e66d2287731985a46c99638c787` (detached — commit still resolvable)
- **Branch ref:** none (was detached HEAD)
- **Recovery:** `git worktree add /home/carlid/dev/m5-p2-d1ee891 d1ee891`
- **Data:** was phase-2 data (regenerable via `tasks/phase2/gen.py` with seeds 7042/7123/7456)
- **Result proof:** job 2c6e60a9 completed (exit=0); done JSON + log in pool/; results merged on main (0c623a6)

### 3. /home/carlid/dev/m5-p2-full
- **HEAD:** `ef7baf4024202e3caa69289f11b512d91f168ee6` (detached — commit still resolvable)
- **Branch ref:** none (was detached HEAD)
- **Recovery:** `git worktree add /home/carlid/dev/m5-p2-full ef7baf4`
- **Data:** was phase-2 data (regenerable via `tasks/phase2/gen.py`)
- **Result proof:** job 6a41cfd8 completed (exit=0); done JSON + log in pool/; results merged on main (c936edc)

## Verification

Both commits verified resolvable at time of writing:
- `git rev-parse d1ee891` → `d1ee891155331e66d2287731985a46c99638c787`
- `git rev-parse ef7baf4` → `ef7baf4024202e3caa69289f11b512d91f168ee6`

## Preserved (NOT removed)

- `/home/carlid/dev/m5-p1-ref` @ 0a7cd54 [rig/p1-ref] — FROZEN, never touched
- `/home/carlid/dev/m5-rig/wt/pod-data` @ 62a5937 [rig/pod-data] — seat worktree
- All pod-model, pod-perf, lead worktrees — untouched
- All pool artifacts (done JSONs, logs) — untouched
