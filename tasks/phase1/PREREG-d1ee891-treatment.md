# Pre-registration: phase-1 treatment runs on d1ee891 (loop14 winner arch)

**Status: committed before results land. Descriptive-only — no promotion claim.
Lead directive: board 05:01Z ("strongest arch on Phase-1/Phase-2 is goal work").
Lead gap flag: board ~05:08Z (treatment pre-reg required before analysis).**

## Hypothesis / purpose

Measure phase-1 benchmark performance of the d1ee891 architecture (loop14
winner: probit Case-V quadrature aggregation + P7+P8 perf tiles, merged to
rig/main) against the established phase-1 reference panel (old arch 7170bb5,
frozen m5-p1-ref @0a7cd54, ledger rows L139/L154/L156).

This is an architecture comparison, not a promotion claim. Results are
descriptive only.

## Seed rationale: PAIRED seeds 22/33 (deviation from fresh-disjoint)

The reference pre-reg (PREREG-ref-runs.md) states: "Any future treatment
screen must pre-register separately against this reference with fresh
disjoint seeds."

**Deviation: this treatment uses PAIRED seeds 22 and 33** (same training
seeds as reference runs L139 and L154), not fresh disjoint seeds.

**Justification:** The scientific goal is to isolate the *architecture*
variable (old arch 7170bb5 vs new arch d1ee891) on identical data and
identical training seeds. Paired seeds eliminate seed variance as a confound,
giving the cleanest possible arch-to-arch comparison. Fresh disjoint seeds
would introduce seed variance that could mask or mimic architecture
differences, making attribution ambiguous.

**Authorization:** Lead directive board 05:01Z explicitly requested
"phase-1-vs-d1ee891 (merged arch on the phase-1 panel)" and flagged the
pre-reg gap at ~05:08Z with "seed rationale (paired 22/33 vs fresh) +
comparison rule" — accepting paired seeds as a valid choice when justified.

## Base and code

- Run worktree: `/home/carlid/dev/m5-p1-d1ee891` (detached @ d1ee891).
- `src/model.cu` = d1ee891 blob (loop14 winner: probit Case-V quadrature
  aggregation + P7+P8). All other src/ files from rig/main @ d1ee891.
- Data: byte-identical copy of phase-1 panel data from
  `/home/carlid/dev/m5-p1-ref/data/` (manifest-verified in
  PREREG-ref-runs.md). Read-only copy — m5-p1-ref worktree not modified.

## Runs (pre-registered)

Two runs, equal steps (38400), paired training seeds **22, 33**:

```
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-p1-d1ee891 \
  --desc "pod-data: phase-1 seed<S> vs d1ee891 (loop14 winner arch, lead directive 05:01Z, panel comparison vs L139/L154, synthetic-only, 12000 train)" \
  --provider modal --gpu T4 --time-budget 7200 \
  --extra "--max-steps 38400 --seed <S>"
```

Job IDs: seed22 = `e9d36ebc`, seed33 = `f7aff0ba`.

Runner defaults: batch-size 16, d-model 128, n-heads 4, n-layers 4,
d-ff 512, lr 3e-4, eval-every 50, seq-len from meta (256).

## Comparison rule (pre-registered)

Primary comparison — paired arch delta on identical seeds:

| Metric | Reference (old arch) | Treatment (d1ee891) | Delta |
|--------|---------------------|---------------------|-------|
| val NLL seed22 | L139: 0.381043 | e9d36ebc | treat - ref |
| val NLL seed33 | L154: 0.402165 | f7aff0ba | treat - ref |

Secondary: gap closure vs phase-1 floor (0.250172) and uniform (1.320605),
computed identically to the reference panel methodology.

**No pooling across seeds. No seed shopping. No interim looks.** Single
final analysis after both runs complete. ECE diagnostic-only.

## Gates and termination rule

- Descriptive-only. No promotion gate. No merge GO implied.
- Completion gate per run: exit 0, exactly 38400 steps, done-JSON fields
  match log, provider evidence from runner log markers.
- Any crash, preemption without restart-fingerprint equality, or step-count
  mismatch → that run is **inconclusive**; fix and re-run under a new pre-reg
  amendment.
- Results handed to lead as descriptive rows. pod-data does not append to
  results-jev.tsv (lead only).
- Multiplicity: none (no hypothesis test; descriptive arch comparison only).
