# Arm 1 probe plan — numeric-value/digit-aware option-span tokens (200-step actual-shape probe)

Status: CPU evidence complete (see the arm-1 probe record in `logs/`); NO GPU/queue
submit has been made or is requested here. Lead selects and routes. Base e5970d2.

## Hypothesis
Score-type OD questions starve numeric magnitude signal: 37.04% of score option
value-spans have zero numeric tokens (published pool probe, feasible subset) and
score NMAE ratio is 1.0064 (>1, competence clipped to 0). Arm 1 adds, scoped to
option value spans only: (A) digit-aware splitting of multi-digit integers so
magnitude survives OOV, and (B) a "[VAL<p>]" numeric-value marker per option line
(1-based position, aligned with option_number_values 1..k_max) so every span —
including the zero-numeric 37% — carries explicit value signal. CPU-measured
coverage/recovery/length deltas are in the arm-1 probe record; quality is NOT
assumed — this plan measures it.

## Probe design (single arm, pre-registered)
- **Shape (actual)**: vocab = arm-1 append-only vocab (base V=16384 + 9 appended:
  1 tokenizer-version marker + 8 value markers; exact SHAs in the probe record),
  d_model=128, n_heads=4, n_layers=4, d_ff=512, k_max=8, T=1024, ssm_r=32.
  Embedding rows for appended tokens init from the arm manifest; all other
  parameters identical to the promoted baseline (record exact num_params).
- **Data**: external TRAIN split only (published real-NL v2 train items,
  SHA-pinned), retokenized with the arm-1 option-span rule; state/instructions
  keep the pinned base tokenization; targets/outcomes unchanged. OD text is
  never trained on. NOTE: arm-1 tokenization changes option-line token
  sequences, so the pinned verbatim-A1 eval path does NOT apply as-is; the eval
  adapter must emit the arm-1 variant under a separately registered layout
  (lead/reviewer registration required before any real-OD eval run).
- **Steps**: 200 optimizer steps, fixed seed, batch size per lead routing
  (record actual batch/T). Same provider for arm and control; interleaved A/B
  only (cross-job latency cells are not valid comparisons).
- **Control**: promoted baseline at equal steps, same provider, same data order.
- **Eval (OD, eval-only, aggregate-only)**: pinned OD feasible subset (2311 rows,
  SHA 78614972…) under the registered arm-1 layout; metrics: score NMAE ratio
  (primary target: NMAE < 1), per-qtype accuracy/calibration, capability/
  intelligence aggregates. Aggregate-only collectors; exact-SHA detached
  worktree + hash manifest per standing rules.
- **Identity**: meta carries the arm-1 vocab_sha256 + role_image_sha256; the
  tokenizer-version marker binds the new tokenization into the checkpoint
  identity; old-V checkpoint loads fail closed (ASan/UBSan harness evidence in
  the probe record and test suite).
- **Strict-T**: record valid-length min/max and over-T counts at T=1024 under
  the arm-1 rule (CPU-measured growth in the probe record); stop and report if
  the pre-registered over-T threshold is breached.
- **Stop conditions**: loss divergence, identity mismatch, over-T threshold
  breach, or any raw-data publication attempt → stop, preserve checkpoints,
  report.

## Acceptance (for lead's rank-all selection)
Arm 1 advances only if the 200-step probe shows score NMAE < 1 (or a
pre-registered equivalent improvement) vs the equal-step control without
strict-T feasibility loss. Otherwise the CPU evidence stands as a negative
result and the arm is not promoted.
