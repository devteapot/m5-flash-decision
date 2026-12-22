# Preemption Disclosure: f7aff0ba (phase-1 seed33 @ d1ee891)

**Filed**: 2026-12-22 06:03Z | **Revised**: 2026-12-22 06:30Z (per primary reviewer disposition c3e6fb266e49)
**Filed by**: pod-data | **Status**: marker-only, no metric values relayed

## Summary

Job `f7aff0ba` (phase-1 seed33 @ d1ee891, Modal T4, 38400 steps target)
experienced 2 Modal preemptions (L1, L2), reached lifecycle 3 (L3), and
was **technically stopped** by ops per lead directive 06:12:32Z
(config-based stop per model-lane ruling c5a47d8098 — gem readout inert
on V=180 data). Done record: `local_exit=1`, finished epoch
`1797920082.632606`, metrics object contains only `exit_code: null` —
**there are no final train/val metric keys**.

## Timeline (marker-only — exact log line references)

| Lifecycle | Event | Log line | Step anchor |
|-----------|-------|----------|-------------|
| L1 | Last recorded step before preemption | log:421 | step 17000 |
| L1 | Preemption | log:422 | "Container terminated due to preemption" |
| L2 | Last recorded step before preemption | log:677 | step 9200 |
| L2 | Preemption | log:678 | "Container terminated due to preemption" |
| L3 | Stop request | log:926 | (marker only) |
| L3 | Last RECORDED step anchor | log:927 | step 8850 |
| L3 | Termination | log:928 | "Runner terminated." |

**Stop marker wording (exact)**: The raw log shows stop request at line 926,
last RECORDED step anchor at line 927 (step 8850), and termination at line
928. The log does not prove whether unlogged steps executed between the last
recorded anchor and the stop request; no execution claim is made beyond what
the markers show.

## Disposition: INCONCLUSIVE — no count-time

Per pre-reg gate (PREREG-d1ee891-treatment.md): "preemption without
restart-fingerprint equality = inconclusive."

**This run is INCONCLUSIVE.** The following dispositions apply:

1. **No count-time**: The job was technically stopped before L3 completed.
   The done record has `local_exit=1` and the metrics object contains only
   `exit_code: null` — there are no final train/val metric keys. No
   count-time analysis will be performed.

2. **No arch recording**: Per lead directive 06:12:32Z and model-lane
   ruling c5a47d8098, artifacts are preserved as fallback diagnostics
   only. No architecture comparison, no performance claim, no adoption
   claim may be derived from this run.

3. **Overlap-trajectory check: NOT PERFORMED BECAUSE THE JOB WAS STOPPED.**
   L1 (recorded steps 0-17000), L2 (recorded steps 0-9200), and L3
   (recorded steps 0-8850) have overlapping step ranges. The
   overlap-trajectory equality check (L3 vs L1/L2 at identical recorded
   steps) was **not performed because the job was technically stopped**
   before L3 completed. This check is **required in any future
   preemption-handling pre-reg** (per reviewer-2 audit finding on 80156b4
   and the Gem4 init-nondet precedent). For this run: no count-time will
   occur, so the check remains not performed.

4. **Restart-fingerprint equality**: Not performed — the job was stopped
   before L3 completed. The 5-condition verification plan (same
   seed/code/data/config + L3-only finals) was not executed.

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

## Provenance

- Done JSON SHA256: `22e0e3ee8aecce3ac8c3b7ab13288eeeae892890df9b50af5bf33368a6c534d0`
- Log SHA256: `7e9fe1c4aef2c073e6cf6d7ab626a3e6ab211914f02de27182dbe2deac286404`
- Done JSON path: `/home/carlid/dev/m5-flash-decision/pool/done/f7aff0ba.json`
- Log path: `/home/carlid/dev/m5-flash-decision/pool/logs/f7aff0ba.log`
- Done record: `local_exit=1`, finished epoch `1797920082.632606`,
  metrics object contains only `exit_code: null` (no final train/val
  metric keys)
- Commit pin: `d1ee891155331e66d2287731985a46c99638c787`
- Model blob: `8b8b3e689bc6a3620335a45ba31567c8abc2164d`

## No metric values relayed

This disclosure contains only structural markers (line numbers, step
numbers at preemption boundaries, lifecycle count, stop markers). No
train/val metric values from any lifecycle are included. Metric-pattern
census: zero.
