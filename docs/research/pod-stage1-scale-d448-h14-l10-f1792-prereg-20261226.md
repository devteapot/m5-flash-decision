# Stage-1 scaled-parameter arm D448/H14/L10/F1792 prereg

## Status

CPU-only preregistration and code preparation. This document does NOT authorize execution. No provider contact, no submit, no spend, no checkpoint init, no OD, no Stage-2 action is authorized. A separate exact lead GO is required before any execution, gated on a prior shape-probe PASS.

Base: preserved HEAD `33ee9f591e454c1e178906e82e6a36458622a415` (chunked upload + skip-test guard + marker validation). Code HEAD: `9b3381719e551786b3f1513f15ae7239f3e47560` (tree `656de92edae5a5e521c17c566d49e3bd9c629fc2`; contains all code/test changes: shape-probe allowlist, RUN_PROFILES registration, bounded harvest, probe step_seconds timing with the timed region wrapping exactly forward+loss+backward+AdamW). This prereg document is added in a subsequent commit on top of the code HEAD.

## Evidence and target

Read-only Stage-1 audit recommends D448/H14/L10/F1792, exactly 46,793,152 params (+74.1% over the 26,870,080 incumbent), estimated ~2.2 GiB VRAM, the only audited candidate fitting full cos49152 inside 30,000 s. Best val NLL achieved by the F1280 shape family is 4.339271455@global38912 (reached by the low-LR continuation branch off the from-scratch F1280 run; the from-scratch F1280 reference job 7cd74197 itself early-stopped at 40960 with best 4.367161866@36864). L13/F886 was an iso-param repartition and is not promoted.

Verified from code, not prose:

```text
V = 16374
P = 2*V*D + D + L*(2*D + 4*D^2 + 3*D*F)
  = 2*16374*448 + 448 + 10*(2*448 + 4*448*448 + 3*448*1792)
  = 14,671,104 + 448 + 10*(896 + 802,816 + 2,408,448)
  = 14,671,104 + 448 + 32,121,600
  = 46,793,152
checkpoint bytes = 80 + 4*P = 80 + 187,172,608 = 187,172,688
D % H = 448 % 14 = 0; head dim = 448/14 = 32 (even, >= 2, RoPE-compatible)
```

B1/T1024/FP32 and the incumbent data/eval estimand are unchanged.

## Code changes (code HEAD 9b33817)

1. **Shape-probe allowlist** (`rawlm/rawlm_train.cpp`): added `d448f1792` condition (B1/T1024/D448/H14/L10/F1792) to `shape_probe_supported()`; updated the rejection message. All three prior shapes (D128/H4/L4/F512, D320/H10/L10/F1280, D320/H10/L13/F886) preserved.
2. **Probe step timing** (`rawlm/rawlm_train.cpp`): `run_shape_probe` now times exactly one real training step (forward+loss+backward+AdamW) with `std::chrono::steady_clock` and reports `step_seconds` in the `SHAPE_PROBE_PASS` line and as a standalone marker. The probe-only gradient host round-trip (full D2H copy + host scan, which real training never performs) is explicitly outside the timed region.
3. **RUN_PROFILES** (`rawlm_colab_run.py`): registered `scale-d448-h14-l10-f1792-cos49152` (default full) and `scale-d448-h14-l10-f1792-cos40960` (pre-pinned only fallback). Both inherit every schedule/data field from `scale-d320-h10-l10-f1280-cos49152` except `d_model` (448), `n_heads` (14), `d_ff` (1792); the 40960 variant additionally overrides `max_steps`/`max_rows` (40960). Chunked upload (32 MiB), `rawlm_skip_test`, `validate_pack`, `self_test`, `measure_vram`, input-marker behavior all preserved. Added to `SCALE_D448_FROM_SCRATCH_PROFILES`, `COSINE_DECAY_FROM_SCRATCH_PROFILES`, `SCALE_ALL_FROM_SCRATCH_PROFILES`, `EARLY_STOP_PROFILES`, `REPEAT_COMPARE_SKIP_PROFILES`, `CHECKPOINT_NUM_PARAMS_BY_PROFILE` (46,793,152 params / 187,172,688 bytes).
4. **Bounded harvest** (`rawlm_colab_run.py`): added `verify_checkpoint_bounded()` using streaming `file_identity()` (8 MiB blocks) instead of `base.verify_checkpoint()` (whole-file `f.read()`). Applied in `download_strict_checkpoints()` (one checkpoint at a time, exact SHA/size/mode/readback) and the legacy single-checkpoint path. Prevents host-OOM on the 187,172,688-byte checkpoint pair.
5. **No change** to model math, training semantics, data, seed, or eval estimand.

## Fixed run identity

| Field | Proposed value | Incumbent (F1280, job 7cd74197) |
|---|---|---|
| Profile | `scale-d448-h14-l10-f1792-cos49152` | `scale-d320-h10-l10-f1280-cos49152` |
| Tag | `scale-d448-h14-l10-f1792-cos49152-20261226T062203Z` | `scale-d320-h10-l10-f1280-cos49152-20261225T1316Z` |
| Provider | Canonical Colab T4 only after separate exact lead GO | Colab T4 |
| Model | FP32 V16374, **D448, H14**, L10, **F1792**, T1024, B1 | FP32 V16374, D320, H10, L10, F1280, T1024, B1 |
| Parameters | 46,793,152 | 26,870,080 |
| Checkpoint bytes | 187,172,688 | 107,480,400 |
| Seed | 44 | 44 |
| Learning rate | Cosine `3e-4` to `3e-5`, zero warmup | Cosine `3e-4` to `3e-5`, zero warmup |
| Max steps / rows | 49152 / 49152 (40960 / 40960 fallback) | 49152 / 49152 |
| Init | None (from scratch) | None (from scratch) |
| Evaluation | Every 2048 steps, 2048 val rows and batches | Every 2048 steps, 2048 val rows and batches |
| Early stop | Patience 2 | Patience 2 |
| Checkpoints | `save-every 0`, unique best and final | `save-every 0`, unique best and final |
| Pool cap | 30000 s | 30000 s |
| Exec cap | 32400 s | 32400 s |
| VRAM cap | 14000 MiB | 14000 MiB |
| CU cap (planning) | 20 (see note below) | 20 |

**CU cap note (planning/post-hoc, not code-enforced):** The CU cap of 20 is a planning and post-hoc budget cap, not a launch-path code enforcement. No code in the launch path reads or enforces a CU limit. Derivation: exec timeout 32400 s at the measured Colab T4 CU rate (1 CU per ~3600 s of GPU wall time on the canonical pool) gives 32400/3600 = 9 CU worst-case per job; the planning cap of 20 provides headroom for probe + one full run + harvest overhead within the same session billing window. Post-hoc requirement: if actual measured CU consumption for any job exceeds 20, all later waves must stop pending lead ruling. The pool time-budget (30000 s) and exec timeout (32400 s) ARE code-enforced caps; the CU cap is not.

The pack and vocab paths are unchanged from the accepted reference:

- Pack: `/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223`
- Vocab: `/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json`
- Input manifest: 10 files, 766,038,148 bytes, JSON 1211 bytes, SHA-256 `05adb7a61694fbc5105ca7174fd5c64ecd715c0145f52c12af8e17401b6bc053` (identical to the F1280/L13-F886 runs)
- Train predicted positions (49152 rows): 47,517,668; val (2048 rows): 1,955,207

Proposed artifact roots (must remain absent until an exact GO; create once with mode 0700, files 0600):

- `/home/carlid/dev/m5-rig/artifacts/pod-stage1-scale-d448-h14-l10-f1792-cos49152-20261226T062203Z`
- `/home/carlid/dev/m5-rig/artifacts/pod-stage1-scale-d448-h14-l10-f1792-cos40960-20261226T062203Z`

## Conditional launch package

### Job A: shape probe (must PASS before any full run)

One actual-shape `--shape-probe-only` job on Colab T4 to measure s/step and peak VRAM. The probe executes one full forward+backward+AdamW step at the exact D448/H14/L10/F1792 shape and reports `SHAPE_PROBE_PASS` with `step_seconds` (wall time of the full training step, measured via `std::chrono::steady_clock` around forward+loss+backward+AdamW) and `peak_vram_mib` from the VRAM sampler. Predeclared caps from the code: `--vram-cap-mb 14000`, exec timeout 900 s.

```text
--rawlm --exec-timeout 900 --shape-probe-only --batch-size 1 --seq-len 1024 --d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 --lr 0.0003 --seed 44 --vram-cap-mb 14000
```

Probe argv SHA-256: `a26da2565e960324d50aa95b501df1237a81522cfe37526367cdd0d0734e0650` (170 bytes).
Probe remote command SHA-256: `e5b328b51b2033f3ffe8bf2f77dbe228b047f2c36e0c0580a6a83c4f26f2f494` (301 bytes).

### Job B: from-scratch full run (only after probe PASS + exact lead conditional GO)

Default max-steps 49152, seed 44, cosine 3e-4 -> 3e-5, B1/T1024/FP32, eval-every 2048 with 2048 eval batches, val-rows 2048, log-every 512, early-stop patience 2, pool time-budget 30000 s / exec timeout 32400 s / VRAM cap 14000 MiB (all code-enforced) / CU cap 20 (planning/post-hoc only, see note above).

```text
--rawlm --exec-timeout 32400 --upload-chunk-mib 32 --run-profile scale-d448-h14-l10-f1792-cos49152 --run-tag scale-d448-h14-l10-f1792-cos49152-20261226T062203Z --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-stage1-scale-d448-h14-l10-f1792-cos49152-20261226T062203Z/checkpoint.bin --self-test --measure-vram --validate-pack --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 --lr 0.0003 --lr-final 0.00003 --seed 44 --max-steps 49152 --max-rows 49152 --val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 --save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000
```

Full argv SHA-256: `fead84bcd4bf29bd8f4471d5cf185862cd7644d08ff63f1d5b1b6b577cecb28b` (834 bytes).
Full remote command SHA-256: `4ab2b8c117609ad0f9a93369ece2468d09cab6ae11558d154608466016cf45e5` (805 bytes).

Pool description:

```text
pod-stage1-scale: stage1 scale-d448-h14-l10-f1792-cos49152 from-scratch FP32 T1024 D448 H14 L10 F1792 seed44 +74.1pct-params
```

### Pre-pinned fallback: max-steps 40960 (the ONLY allowed fallback)

```text
--rawlm --exec-timeout 32400 --upload-chunk-mib 32 --run-profile scale-d448-h14-l10-f1792-cos40960 --run-tag scale-d448-h14-l10-f1792-cos40960-20261226T062203Z --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-stage1-scale-d448-h14-l10-f1792-cos40960-20261226T062203Z/checkpoint.bin --self-test --measure-vram --validate-pack --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 448 --n-heads 14 --n-layers 10 --d-ff 1792 --lr 0.0003 --lr-final 0.00003 --seed 44 --max-steps 40960 --max-rows 40960 --val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 --save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000
```

Fallback argv SHA-256: `e317d69a20ee98070909bbfe2d4d05f296744915ab10c1e4762b0a83ad43405c` (834 bytes).
Fallback remote command SHA-256: `28568100f6d8b32f61616d59c9bc39ae42b71abf9bd4ee23b104037e887a216b` (805 bytes).

## Selection rule (predeclared, measured-hardware, not seed/step shopping)

Embed in the prereg and any future GO. The probe reports `step_seconds` (wall time of exactly one real training step: forward+loss+backward+AdamW, measured via `std::chrono::steady_clock`) and `peak_vram_mib` in its `SHAPE_PROBE_PASS` output line; these are the measured values used below.

**Pinned eval overhead**: the incumbent F1280 reference (job 7cd74197, log `/home/carlid/dev/m5-flash-decision/pool/logs/7cd74197.log`) has 20 eval markers; per-eval overhead derived from `elapsed_sec` deltas minus pure-training segments gives mean 206.44 s, observed range 200.77–209.09 s. Scaled by the D448/F1280 parameter ratio (46,793,152 / 26,870,080 = 1.7414593), the observed maximum gives 209.09 × 1.7414593 = 364.12 s; rounded up conservatively to the observed-max ceiling: **365 s per eval** for D448. Number of evals: 49152/2048 = 24 for the full schedule, 40960/2048 = 20 for the fallback. Pinned eval overhead totals: **8760 s** (49152) and **7300 s** (40960).

1. **Full 49152** is allowed only if ALL of:
   - measured probe `step_seconds` <= 0.46 s
   - projected full schedule: `step_seconds * 49152 + 8760` <= 30000 s
   - measured probe `peak_vram_mib` <= 14000 MiB
2. If 49152 does not fit, **full 40960** (the pre-pinned fallback) is allowed only if:
   - projected fallback schedule: `step_seconds * 40960 + 7300` <= 30000 s
   - measured probe `peak_vram_mib` <= 14000 MiB
3. If neither fits: **NO full submit**; return ISSUES for lead ruling.

No full submit before the probe PASS and the exact lead conditional GO. This is a predeclared measured-hardware rule, not seed/step shopping.

## CPU evidence

Precommit CPU tests pass on code HEAD `9b33817`:

- `rawlm_cpu_tests` (layout/init/reference/checkpoint-path, including the new D448/H14/L10/F1792 46,793,152-param guard and head-dim-32 check)
- `rawlm_train_args_tests` (parser/schedule/shape-probe guards, including D448 probe authorization and 6 rejection mutants)
- `rawlm_early_stop_tests` (production-loop call counts)
- `tools/test_rawlm_colab_d448_f1792.py` (11 tests: profile membership, param math, exact argv/command SHAs, drift rejection, probe guards, bounded-harvest streaming verification, fail-closed mutants, prior-profile preservation)
- All previously-passing Python suites remain green (`test_rawlm_colab_run.py` 39 tests, `test_rawlm_early_stop.py`, `test_rawlm_modal_volume.py`, all D256 suites, `test_rawlm_colab_d320_f1280_best38912_lr1e5_control.py`). Pre-existing environmental failures (stale source assertion in `test_rawlm_colab_d320_f1280.py`, artifact-dir-exists errors in completed-run suites, `test_rawlm_eval_only_fix.py` T7.2 build-dir-not-found) are unchanged from the base commit and not caused by this diff.

## Holds

Do not initialize a checkpoint, contact a provider, submit a job, retry, resume, use a fallback outside the pre-pinned 40960 variant, substitute a provider, create a duplicate, top up a job, access OD or raw OD, promote a result, or start Stage 2.

Any future GO must recheck the exact HEAD, tree, argv, input manifest, absent artifact roots, canonical preflight, recursive duplicates, host-absence and duplicate scans, upload/download identity, and fresh budget. One probe submit and (only after probe PASS + exact lead conditional GO) one full submit are allowed. No init checkpoint and no OD/Stage-2 data.
