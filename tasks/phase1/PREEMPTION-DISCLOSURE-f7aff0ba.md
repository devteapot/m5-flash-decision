# Preemption Disclosure: f7aff0ba (phase-1 seed33 @ d1ee891)

**Filed**: 2026-12-22 06:03Z (commit 80156b4) | **Updated**: 2026-12-22 06:20Z (job technically stopped)
**Filed by**: pod-data | **Status**: marker-only, no metric values relayed

## Summary

Job `f7aff0ba` (phase-1 seed33 @ d1ee891, Modal T4, 38400 steps target)
experienced 2 Modal preemptions (L1, L2), reached lifecycle 3 (L3), and
was **technically stopped** by ops at 06:15Z per lead directive 06:12:32Z
(config-based stop per model-lane ruling c5a47d8098 — gem readout inert
on V=180 data). Final state: exit=1, no final metrics, artifacts preserved
as fallback diagnostics only.

## Timeline (marker-only — line numbers from pool log)

| Lifecycle | Start | End | Last step before event | Log line | Event |
|-----------|-------|-----|------------------------|----------|-------|
| L1 | run start | preempted | 17000 | log:422 | "Container terminated due to preemption" |
| L2 | restart (same input) | preempted | 9200 | log:678 | "Container terminated due to preemption" |
| L3 | restart (same input) | technically stopped | ~step reached at stop | — | exit=1 (config-based stop) |

## Restart behavior

Modal preemption restarts the function "with the same input" (per Modal
docs linked in log). Each lifecycle starts from step 0 with the same seed
(33), same data, same code (d1ee891). No checkpoint/resume — each
lifecycle is a fresh from-scratch run.

## Restart-fingerprint equality (moot — job stopped)

Per pre-reg gate (PREREG-d1ee891-treatment.md): "preemption without
restart-fingerprint equality = inconclusive."

The fingerprint verification plan (originally for L3 completion) is **moot**
— the job was technically stopped before L3 completed. No final metrics
exist. Artifacts (logs, partial trajectories) are preserved as fallback
diagnostics only. No arch recording.

## Time budget (confirmed per-lifecycle at 06:02:54Z)

Pool submit: `--time-budget 7200`. Verified from modal_run.py source:
- Line 90: `@app.function(..., timeout=9000, ...)` — Modal infrastructure
  timeout, per-container (resets on each preemption restart)
- Line 220: `train --time-budget {args.time_budget}` — passed to train
  binary, per-process (resets on each restart)

Both layers are **per-lifecycle**. This is recorded for future pre-reg
reference; the job was stopped before budget became relevant.

## No metric values relayed

This disclosure contains only structural markers (line numbers, step
numbers at preemption boundaries, lifecycle count). No train/val metric
values from any lifecycle are included.
