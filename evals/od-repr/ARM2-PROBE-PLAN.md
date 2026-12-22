# Arm 2 probe plan — external-train-only subword tokenization (200-step actual-shape probe)

Status: CPU evidence complete (see the arm-2 probe record in `logs/`); NO GPU/queue
submit has been made or is requested here. Lead selects and routes. Base e5970d2.

## Hypothesis
Word-vocab size proved flat (ranked external-train word vocab saturates at V=37880;
OD occurrence OOV only 24.9%→22.2% from V=16384→37880, unique OOV 79.6%→73.0%).
A subword tokenizer trained ONLY on the published external train split should cut
OD occurrence/unique UNK at matched vocab budget. CPU-measured deltas are in the
arm-2 probe record; quality is NOT assumed — this plan measures it.

## Probe design (single arm, pre-registered)
- **Shape (actual)**: vocab = arm-2 subword vocab (exact SHA in the train record),
  d_model=128, n_heads=4, n_layers=4, d_ff=512, k_max=8, T=1024, ssm_r=32 —
  identical non-embedding shape to the promoted baseline (param delta = embedding
  row count only; record exact num_params from the run manifest).
- **Data**: external TRAIN split only (the exact published real-NL v2 train items,
  SHA-pinned via the extraction record), retokenized with the arm-2 tokenizer;
  targets/outcomes unchanged. OD text is never trained on.
- **Steps**: 200 optimizer steps, fixed seed, batch size per lead routing
  (record actual batch/T in the run manifest). Same provider for arm and control.
- **Control**: the promoted baseline checkpoint/config at equal steps, same
  provider, same data order (word-vocab tokenization) — interleaved A/B only;
  cross-job latency cells are not valid comparisons.
- **Eval (OD, eval-only, aggregate-only)**: pinned OD feasible subset (2311 rows,
  SHA 78614972…), exact-SHA detached worktree + hash manifest per standing rules;
  metrics: per-qtype accuracy, calibration, capability/intelligence aggregates,
  and score NMAE ratio (target: NMAE < 1). Collectors emit aggregate-only records.
- **Identity**: train/eval meta carry the arm-2 vocab_sha256 + role_image_sha256;
  any old-V checkpoint load must fail closed (arm_identity_cpu_test.cpp evidence).
- **Strict-T**: record valid-length min/max and over-T counts at T=1024 under the
  arm-2 tokenizer (CPU-measured growth in the probe record); if over-T rows exceed
  the pre-registered threshold, stop and report before any longer run.
- **Stop conditions**: loss divergence, identity mismatch, over-T threshold breach,
  or any raw-data publication attempt → stop, preserve checkpoints, report.

## Acceptance (for lead's rank-all selection)
Arm 2 advances only if the 200-step probe shows a pre-registered improvement vs
the equal-step control on OD aggregate metrics without strict-T feasibility loss.
Otherwise the CPU evidence stands as a negative result and the arm is not promoted.
