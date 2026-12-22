# Preemption Disclosure: f7aff0ba (phase-1 seed33 @ d1ee891)

**Filed**: 2026-12-22 ~06:05Z | **Filed by**: pod-data | **Status**: marker-only, no metric values relayed

## Summary

Job `f7aff0ba` (phase-1 seed33 @ d1ee891, Modal T4, 38400 steps target) has
experienced 2 Modal preemptions. Currently on lifecycle 3 (L3).

## Timeline (marker-only — line numbers from pool log)

| Lifecycle | Start | End | Last step before preemption | Log line | Event |
|-----------|-------|-----|------------------------------|----------|-------|
| L1 | run start | preempted | 17000 | log:422 | "Container terminated due to preemption" |
| L2 | restart (same input) | preempted | 9200 | log:678 | "Container terminated due to preemption" |
| L3 | restart (same input) | running | ~2400 (at filing) | — | in progress |

## Restart behavior

Modal preemption restarts the function "with the same input" (per Modal
docs linked in log). Each lifecycle starts from step 0 with the same seed
(33), same data, same code (d1ee891). No checkpoint/resume — each
lifecycle is a fresh from-scratch run.

## Restart-fingerprint equality plan (at landing)

Per pre-reg gate (PREREG-d1ee891-treatment.md): "preemption without
restart-fingerprint equality = inconclusive."

At L3 completion, verify:
1. **Same seed**: cmd line shows `--seed 33` in all 3 lifecycle headers
2. **Same code**: commit pin d1ee891 in all 3 lifecycle headers
3. **Same data**: data files byte-identical across lifecycles (same worktree)
4. **Same config**: batch/lr/d-model/etc. identical in all 3 headers
5. **Final metrics from L3 only**: done-JSON metrics must come exclusively
   from the L3 complete run (0→38400), not from L1/L2 partials

If all 5 conditions hold → restart-fingerprint equality confirmed → run
is VALID. If any condition fails → run is INCONCLUSIVE → re-run under new
pre-reg amendment.

## Time budget

Pool submit: `--time-budget 7200`. Modal preemption restarts provision a
fresh container — budget semantics per-lifecycle vs total to be confirmed
at landing. L1 ~1880s + L2 ~1024s + L3 projected ~4200s = ~7100s
cumulative. If budget is total-cumulative, L3 may be killed before
reaching 38400 → inconclusive → re-run.

## No metric values relayed

This disclosure contains only structural markers (line numbers, step
numbers at preemption boundaries, lifecycle count). No train/val metric
values from any lifecycle are included.
