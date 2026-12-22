# Preemption Disclosure: f7aff0ba (phase-1 seed33 @ d1ee891)

**Filed**: 2026-12-22 06:03Z | **Updated**: 2026-12-22 06:25Z (per primary reviewer disposition 6aa8a499a0)
**Filed by**: pod-data | **Status**: marker-only, no metric values relayed

## Summary

Job `f7aff0ba` (phase-1 seed33 @ d1ee891, Modal T4, 38400 steps target)
experienced 2 Modal preemptions (L1, L2), reached lifecycle 3 (L3), and
was **technically stopped** by ops at ~06:15Z per lead directive 06:12:32Z
(config-based stop per model-lane ruling c5a47d8098 — gem readout inert
on V=180 data). Final state: exit=1, no final metrics.

## Timeline (marker-only — line numbers from pool log)

| Lifecycle | Start | End | Last step | Log line | Event |
|-----------|-------|-----|-----------|----------|-------|
| L1 | run start | preempted | 17000 | log:422 | "Container terminated due to preemption" |
| L2 | restart (same input) | preempted | 9200 | log:678 | "Container terminated due to preemption" |
| L3 | restart (same input) | technically stopped | **8850** | log:927 (last step), log:928 ("Runner terminated.") | exit=1 (config-based stop) |

**Stop-step**: L3 reached step **8850** (log:927) before the technical
stop at log:928. No steps beyond 8850 were executed in L3.

## Disposition: INCONCLUSIVE — no count-time

Per pre-reg gate (PREREG-d1ee891-treatment.md): "preemption without
restart-fingerprint equality = inconclusive."

**This run is INCONCLUSIVE.** The following dispositions apply:

1. **No count-time**: The job was technically stopped before L3
   completed (step 8850 of 38400). No final metrics exist. No count-time
   analysis will be performed. Done JSON: local_exit=1, all metric fields
   None.

2. **No arch recording**: Per lead directive 06:12:32Z and model-lane
   ruling c5a47d8098, artifacts are preserved as fallback diagnostics
   only. No architecture comparison, no performance claim, no adoption
   claim may be derived from this run.

3. **Overlap-trajectory disposition**: L1 (steps 0-17000), L2 (steps
   0-9200), and L3 (steps 0-8850) have overlapping step ranges. Per
   reviewer-2 audit finding on 80156b4, overlap-trajectory equality
   (L3 vs L1/L2 at identical steps) was NOT verified before the stop.
   Given the Gem4 init-nondet precedent, any future preemption-handling
   pre-reg must include overlap-trajectory equality checks at count-time.
   For this run: moot (no count-time will occur).

4. **Restart-fingerprint equality**: Moot — the job was stopped before
   L3 completed. The 5-condition verification plan (same seed/code/data/
   config + L3-only finals) was not executed and will not be.

## Restart behavior

Modal preemption restarts the function "with the same input" (per Modal
docs linked in log). Each lifecycle starts from step 0 with the same seed
(33), same data, same code (d1ee891). No checkpoint/resume — each
lifecycle is a fresh from-scratch run.

## Time budget (confirmed per-lifecycle at 06:02:54Z)

Pool submit: `--time-budget 7200`. Verified from modal_run.py source:
- Line 90: `@app.function(..., timeout=9000, ...)` — Modal infrastructure
  timeout, per-container (resets on each preemption restart)
- Line 220: `train --time-budget {args.time_budget}` — passed to train
  binary, per-process (resets on each restart)

Both layers are **per-lifecycle**. Recorded for future pre-reg reference;
the job was stopped before budget became relevant.

## Hashes

- Done JSON SHA256: `22e0e3ee8aecce3ac8c3b7ab13288eeeae892890df9b50af5bf33368a6c534d0`
- Log SHA256: `7e9fe1c4aef2c073e6cf6d7ab626a3e6ab211914f02de27182dbe2deac286404`
- Done JSON path: `/home/carlid/dev/m5-flash-decision/pool/done/f7aff0ba.json`
- Log path: `/home/carlid/dev/m5-flash-decision/pool/logs/f7aff0ba.log`

## No metric values relayed

This disclosure contains only structural markers (line numbers, step
numbers at preemption boundaries, lifecycle count, stop-step). No train/val
metric values from any lifecycle are included.
