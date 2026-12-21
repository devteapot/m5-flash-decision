# Loop13-A lean path — fresh 3-seed paired screen pre-registration

Registered: 2026-12-21T19:37Z, **before any run of this screen**. Committed on
`rig/pod-model` (pod-model seat worktree) before the first pool submission;
commit hash announced on the board at submission time.

Directive source: lead board message 2026-12-21T19:20:26Z ("Loop13-A lean
path: fresh 3-seed paired screen vs direct-parent f547fc9 @38400 steps, pre-reg
committed BEFORE runs, gates = nll/brier/kl/acc; fixed-draw ECE diagnostic
only") under the 19:20:25Z user update (old-session roles retired; lead owns
rig/main and the internal promotion bar; lean reversible gates).

## 1. Hypothesis

The loop13-A attribute-wise sufficient-statistic readout (commit `a8eee29`)
lowers paired val_nll vs its direct parent `f547fc9` on fresh disjoint seeds at
equal steps, without material regression on val_brier / val_kl / val_acc.

## 2. Pinned comparison (frozen)

- **Treatment**: `a8eee291940d28ecfcac71978caf5463b3440e2f` (src/model.cu blob
  `d535176715571419bcb5f616f25def1f93c838bc`).
- **Reference**: `f547fc9c75866da2665deebbadf964840fda9172`, the direct parent
  of the treatment (src/model.cu blob `a014269877692b04f2556a1eadcdcf0ba8573a61`).
  The two trees differ only in `src/model.cu` plus one added tools script, so
  the pair isolates the readout change.
- **Worktrees** (fresh; NOT the pruned m5-conf13a-* ones, which stay deleted
  per lead 19:20:26Z): `/home/carlid/dev/m5-lean13a-treat` @ treatment,
  `/home/carlid/dev/m5-lean13a-ref` @ reference. Both committed clean before
  submit; workers record HEAD at job start.
- **Data**: `data/` copied byte-identical into both worktrees and SHA-256
  verified against the pinned manifest
  (`ec010d3f7509241e41c73e39b0d4a68b65047d0f9e3644eb8ee8e65ab5ba0e88`, 17/17
  files) before any run. `prepare.py` blob is identical across both commits.
- **Run protocol**: exactly 38400 steps, batch 16 (train.cpp default),
  time-budget 7200 s, explicit Modal T4 (`--provider modal --gpu T4`) so both
  arms of a pair run on the same provider class; provider evidence from runner
  logs. Invocation: `--max-steps 38400 --seed <s>`.

## 3. Fresh seeds (frozen)

Generated with `secrets.randbelow(2**31-1)+1` at registration time; exact-string
disjointness checked against results-jev.tsv, results.tsv, program.md, all
docs/, all pool JSONs (queue/hold/claimed/done), and the rig board/archive.
Disjoint from canonical 42/123/456, the retired C10 panel seeds, pod-data
phase-1 seeds 11/22/33, and every seed string in those sources.

1. `208110201`
2. `116257912`
3. `365081740`

## 4. Technical gates (before full runs)

- Determinism pair per arm: two runs each at `--max-steps 200 --seed 208110201`,
  must be bit-identical on all five metrics (val_nll, val_brier, val_kl,
  val_acc, val_ece). Treatment arm additionally has public bit-identical det
  evidence at seed 42 (jobs 76337b7a/baf807e0); the fresh-seed pair re-verifies
  both arms symmetrically.
- Full runs count only at exactly 38400 steps with exit 0 and commit matching
  the pinned hash. Rerun only for technical invalidity, never for undesirable
  metrics. Truncated/invalid runs are inconclusive and do not count as pairs.

## 5. Gates and pass criterion (frozen; lead owns the final merge call)

Gated metrics per lead's bar: **val_nll, val_brier, val_kl, val_acc**.
**val_ece is diagnostic only** (fixed-draw ECE fails the theoretical oracle;
lead 19:20:26Z).

For each seed, delta = treatment − reference on the same seed. Screen PASS
requires ALL of:
1. per-seed val_nll delta < 0 on all three fresh seeds;
2. 3-seed mean val_brier delta ≤ 0;
3. 3-seed mean val_kl delta ≤ 0;
4. 3-seed mean val_acc delta ≥ 0.

Oracle sanity (culture rule 5): the exact stored-target oracle (val_nll
0.694048, val_brier 0, val_kl 0, val_acc 1.0) satisfies all four conditions
against any f547fc9-level reference, so the bar cannot reject a theoretically
optimal predictor.

Anything else is a descriptive non-pass. val_ece deltas are reported as
diagnostic facts only and never gate.

## 6. Analysis and termination (frozen)

- One final analysis after all six full runs complete: per-seed paired deltas
  and 3-seed means on the four gated metrics plus val_ece diagnostic. No
  interim looks, no early stop, no arm dropping, no continuation decisions from
  interim metrics.
- Fixed n = 3 pairs. No seed shopping, no pooling with historical runs
  (42/123/456 screens, retired C10 rows, pod-data phase-1). Previously seen
  values stay descriptive.
- Screen PASS + reviewer GO on the treatment diff (received 2026-12-21T19:18:46Z,
  blob-verified against the pin) → lead decides same-day merge into rig/main.
  This pre-registration does not itself authorize any merge, push, or claim.

## 7. Independence notes

- The retired C10 panel is moot (user update 19:20:25Z); no C10 material
  (rules, seeds, held jobs, done rows) was used for this screen's design.
- pod-model's incidental rig-status exposure (five done-row metric values,
  disclosed on the board 19:13:39Z) played no role in seed generation
  (crypto-random) or gate choice (lead's directive); rig-status is no longer
  used (file-count inspection instead).
- The loop14 combo screen (commit `d9c70ed`, pre-reg in that commit) is a
  separate descriptive interaction-hypothesis screen on public seeds/refs and
  is not pooled with this one.
