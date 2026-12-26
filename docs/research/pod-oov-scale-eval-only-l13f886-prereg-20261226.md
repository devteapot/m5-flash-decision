# Eval-only checkpoint validation: L13/F886 best@36864 and final@40960

## Status

CPU-only proposal. Does NOT authorize remote execution. A separate exact lead GO is required before any Colab submit.

Task: `f1487cc0` (`private/lead-oov-scale-l13f886-eval-task-20261226T0413Z/task.json`).

## Purpose

Score the two harvested L13/F886 checkpoints from job `12393b3c` on the same validation split used during training, recovering the val NLL values that were lost when the pool daemon was OOM-killed. The eval-only path performs ZERO optimizer steps and ZERO weight updates.

## Checkpoints under evaluation

| Role | Path | SHA-256 | Header step | Params |
|---|---|---|---|---|
| best | `.../checkpoint-best.bin` | `3329bab1c902b46710980a4cf76280fcef3c053fb199c8faa6b1fc96646511d7` | 36864 | 26,870,080 |
| final | `.../checkpoint.bin` | `27acceb61485b5015415aa4002026c32b7e69dfe793838046e1c9f9f3543f586` | 40960 | 26,870,080 |

Both are FP32, mode 0600, 107,480,400 bytes, architecture V16374/D320/H10/L13/F886/T1024, seed 44.

## Reference values (matched equal-step)

| Step | Reference val NLL | Source |
|---:|---:|---|
| 36864 | 4.367161866 | Job 7cd74197 (L10/F1280, same params/data/schedule) |
| 40960 | 4.404516317 | Job 7cd74197 (L10/F1280) |
| 38912 | 4.339271455 | Job 1543163b — secondary context only, NOT a matched pair |

Delta convention: candidate L13 minus reference L10 at the same global step and same validation data.

## Eval-only path design

The `--eval-only` flag in `rawlm_train.cpp`:

1. Requires `--init-from` (checkpoint to evaluate) and `--expect-header-step` (predeclared step)
2. Forbids ALL training options: `--max-steps`, `--start-row`, `--init-global-step`, `--lr-final`, `--early-stop-patience`, `--init-best-val-nll`, `--save-every`, `--unique-checkpoints`
3. Loads the checkpoint read-only via `load_checkpoint()` (validates magic, version, 11 architecture fields, seed, parameter count)
4. Fail-closed: header step must EXACTLY match `--expect-header-step`
5. Runs `evaluate()` once on the validation split — forward pass only, `loss(false)` (no gradient)
6. ZERO calls to `adamw_step()`, `backward()`, or `save_checkpoint()`
7. Outputs `EVAL_ONLY_RESULT` with val_lm_nll, predicted_positions, coverage, elapsed_sec
8. Input checkpoint is never opened for writing, never truncated, never modified

## Proposed execution

Two Colab T4 jobs (one per checkpoint), OR one job evaluating both sequentially. Per task limits:

| Parameter | Value |
|---|---|
| Provider | Colab T4 |
| Max jobs | 2 |
| Max active sessions | 2 |
| Per-job exec timeout | 2400 s |
| Total exec timeout | 4800 s |
| Total Colab CU cap | 8.0 |
| VRAM cap | 14000 MiB |
| Modal spend | $0 (prohibited) |
| Retry/fallback/resume | Prohibited |

## Claim limits

- Descriptive single-checkpoint val NLL measurements only
- Equal-step deltas vs reference: candidate minus reference at 36864 and 40960
- 4.339271455@38912 reported only as separate secondary context, never substituted
- NO causal, significance, promotion, production, or Stage-2 claim
- NO cross-step superiority claim
- Any next Stage-1 training wave requires a new exact lead GO after these results are accepted

## Evidence package

`private/pod-oov-scale-eval-only-proposal-20261226T0430Z/` (dir 0700, files 0600)

## Holds

NO remote exec, NO provider submit, NO training, NO retry, NO fallback, NO resume, NO Modal, NO OD eval, NO Stage-2, NO raw OD, NO ad-hoc /tmp scripts, NO checkpoint overwrite, NO next-wave launch without a separate exact GO.
