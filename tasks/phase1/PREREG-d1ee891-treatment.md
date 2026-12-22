# Pre-registration: phase-1 treatment runs on d1ee891 (loop14 winner arch)

**Status: committed before results land. Descriptive-only — no promotion claim.
Lead directive: board:79 (05:08:18Z) ("strongest arch on Phase-1/Phase-2 is
goal work"). Lead gap flag: board:89 (05:12:52Z) (treatment pre-reg required
before analysis; runs continue descriptive).**

**Timing disclosure:** Run parameters were fixed at submission (05:08:29Z/
05:08:31Z run_tags) per lead directive board:79 and board-disclosed at
run start (board:80, 05:08:31Z). This document was committed at 05:13:05Z
— after run start (~4.6 min, ~7% progress, interim eval metrics already
streaming). It pre-registers the **analysis/comparison rule only**, not
run parameters. Job IDs below were assigned at submission time.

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

**Deviation: this treatment uses PAIRED seeds 11, 22, and 33** (same
training seeds as reference runs L156, L139, and L154), not fresh disjoint
seeds. Seed 11 added at 05:31Z to complete the full 3-seed panel
(amendment committed before seed-11 results land).

**Justification:** The scientific goal is to isolate the *architecture*
variable (old arch 7170bb5 vs new arch d1ee891) on identical data and
identical training seeds. Paired seeds eliminate seed variance as a confound,
giving the cleanest possible arch-to-arch comparison. Fresh disjoint seeds
would introduce seed variance that could mask or mimic architecture
differences, making attribution ambiguous.

**Authorization:** Lead directive board:79 (05:08:18Z) requested
"phase-1-vs-d1ee891 (merged arch on the phase-1 panel)". Lead gap flag
board:89 (05:12:52Z) notes the ref pre-reg requires fresh disjoint seeds,
demands the seed rationale + comparison rule be committed append-only
before results land, and states "No promotion claim without it; runs
continue descriptive." Whether this paired-seed justification suffices
is lead's count-time call — this document does not presume acceptance.

## Base and code

- Run worktree: `/home/carlid/dev/m5-p1-d1ee891` (detached @ d1ee891).
- `src/model.cu` = d1ee891 blob (loop14 winner: probit Case-V quadrature
  aggregation + P7+P8). All other src/ files from rig/main @ d1ee891.
- Data: byte-identical copy of phase-1 panel data from
  `/home/carlid/dev/m5-p1-ref/data/` (manifest-verified in
  PREREG-ref-runs.md). Read-only copy — m5-p1-ref worktree not modified.

## Runs (parameters fixed at submission per board:79; analysis pre-registered here)

Three runs, equal steps (38400), paired training seeds **11, 22, 33**
(completing the full 3-seed reference panel L139/L154/L156):

```
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-p1-d1ee891 \
  --desc "pod-data: phase-1 seed<S> vs d1ee891 (loop14 winner arch, lead directive board:79 05:08:18Z, panel comparison vs L139/L154/L156, synthetic-only, 12000 train)" \
  --provider modal --gpu T4 --time-budget 7200 \
  --extra "--max-steps 38400 --seed <S>"
```

Job IDs (assigned at submission, post-hoc labels): seed22 = `e9d36ebc`
(run_tag 05:08:29Z, Modal), seed33 = `f7aff0ba` (run_tag 05:08:31Z, Modal),
seed11 = `ac9e49b5` (submitted 05:31Z, Colab — queued for colab-1 after
6a41cfd8 lands).

Runner defaults: batch-size 16, d-model 128, n-heads 4, n-layers 4,
d-ff 512, lr 3e-4, eval-every 50, seq-len from meta (256).

## Comparison rule (pre-registered)

Primary comparison — paired arch delta on identical seeds:

| Metric | Reference (old arch) | Treatment (d1ee891) | Delta |
|--------|---------------------|---------------------|-------|
| val NLL seed11 | L156: 0.425720 | ac9e49b5 | treat - ref |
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
