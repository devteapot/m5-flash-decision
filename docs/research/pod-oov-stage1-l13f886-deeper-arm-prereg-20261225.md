# Stage-1 parameter-identical deeper arm D320/H10/L13/F886 prereg

## Status

This is a CPU-only preregistration. It does not authorize execution.

The requested lead decision is one future canonical Colab T4 from-scratch run. No checkpoint init, no provider contact, no submit, no OD, no Stage-2 action is authorized by this document. A separate exact lead GO is required before any execution.

## Measured basis

Reference job `7cd74197` completed a from-scratch FP32 T1024 D320 H10 L10 F1280 cosine run (profile `scale-d320-h10-l10-f1280-cos49152`) on the accepted V16374 pack. It early-stopped at global step 40960 after 14648.5 s wall time with peak VRAM 1565 MiB. Its best val NLL was `4.367161866` at step 36864; its final val NLL was `4.404516317` at step 40960.

Lead pivoted past F1280 micro-LR controls (board 22:09:20Z): the next Stage-1 scale-up arm should be a fresh CPU-only prereg with independent review. This proposal is that arm.

## Exact estimand

The estimand is the descriptive difference in corpus token-weighted `val_lm_nll` between the proposed deeper arm (D320/H10/L13/F886) and the completed F1280 reference (D320/H10/L10/F1280) at each shared actual global step.

Both arms have exactly 26,870,080 parameters:

```text
2*16374*320 + 13*(2*320 + 4*320*320 + 3*320*886) + 320 = 26,870,080
2*16374*320 + 10*(2*320 + 4*320*320 + 3*320*1280) + 320 = 26,870,080
```

The contrast is candidate minus reference. It applies only at global steps where both runs have actual measurements. It is a single-seed descriptive contrast, not a population causal effect. This is not a micro-LR control and not a continuation; both arms train from scratch with identical data order, seed, schedule, and evaluation rules.

## Fixed run identity

| Field | Proposed value | Reference (7cd74197) |
|---|---|---|
| Profile | `scale-d320-h10-l13-f886-cos49152` | `scale-d320-h10-l10-f1280-cos49152` |
| Tag | `scale-d320-h10-l13-f886-cos49152-20261225T2215Z` | `scale-d320-h10-l10-f1280-cos49152-20261225T1316Z` |
| Provider | Canonical Colab T4 only after a separate exact lead GO | Colab T4 |
| Model | FP32 V16374, D320, H10, **L13**, **F886**, T1024, B1 | FP32 V16374, D320, H10, L10, F1280, T1024, B1 |
| Parameters | 26,870,080 | 26,870,080 (identical) |
| Seed | 44 | 44 |
| Learning rate | Cosine `3e-4` to `3e-5`, zero warmup | Cosine `3e-4` to `3e-5`, zero warmup |
| Max steps / rows | 49152 / 49152 | 49152 / 49152 |
| Init | None (from scratch) | None (from scratch) |
| Evaluation | Every 2048 steps, 2048 val rows and batches | Every 2048 steps, 2048 val rows and batches |
| Early stop | Patience 2 | Patience 2 |
| Checkpoints | `save-every 0`, unique best and final | `save-every 0`, unique best and final |
| Pool cap | 30000 s | 30000 s |
| Exec cap | 32400 s | 32400 s |
| VRAM cap | 14000 MiB | 14000 MiB |

The caps bound the run. They do not promise all 49152 steps. The reference reached 40960 steps in 14648.5 s; the deeper arm has identical parameter count and is expected to fit within the same caps, but this is not guaranteed.

The pack and vocab paths are unchanged from the accepted reference:

- Pack: `/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223`
- Vocab: `/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json`

The proposed artifact root is:

`/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-h10-l13-f886-cos49152-20261225T2215Z`

It must remain absent until an exact GO. Create it once with mode 0700 and files with mode 0600.

## Reference measurements and comparison rules

The reference log is `/home/carlid/dev/m5-flash-decision/pool/logs/7cd74197.log`.

| Global step | Reference val NLL |
|---:|---:|
| 2048 | 5.967648795 |
| 4096 | 5.541953565 |
| 6144 | 5.263126367 |
| 8192 | 5.098994376 |
| 10240 | 5.015199846 |
| 12288 | 4.937745011 |
| 14336 | 4.829925790 |
| 16384 | 4.789116760 |
| 18432 | 4.748733122 |
| 20480 | 4.630428867 |
| 22528 | 4.670005554 |
| 24576 | 4.572144474 |
| 26624 | 4.593014611 |
| 28672 | 4.544482344 |
| 30720 | 4.487536556 |
| 32768 | 4.451298839 |
| 34816 | 4.406337262 |
| 36864 | 4.367161866 (best) |
| 38912 | 4.380800756 |
| 40960 | 4.404516317 (final, early stop) |

Compare only shared actual global steps. Use decimal arithmetic for candidate minus reference deltas. Do not reconstruct unreached steps or reference values. The candidate may early-stop before or after the reference endpoint; only steps where both have actual measurements are compared.

Backward uses `atomicAdd`. Do not require bit-identical parameters or logs between runs. Report the actual LR markers, val NLL values, endpoints, and measured deltas.

## Claim limits

Claims are limited to descriptive single-seed shared-step val NLL contrasts and the actual endpoint.

No cross-step, cross-seed, architecture-causal, robust-improvement, promotion, production, or Stage-2 claim is permitted. A result does not authorize another run. Any further run needs a new proposal, review, and exact lead GO.

## Exact extra argv

```text
--rawlm --exec-timeout 32400 --upload-chunk-mib 32 --run-profile scale-d320-h10-l13-f886-cos49152 --run-tag scale-d320-h10-l13-f886-cos49152-20261225T2215Z --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-h10-l13-f886-cos49152-20261225T2215Z/checkpoint.bin --self-test --measure-vram --validate-pack --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 320 --n-heads 10 --n-layers 13 --d-ff 886 --lr 0.0003 --lr-final 0.00003 --seed 44 --max-steps 49152 --max-rows 49152 --val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 --save-every 0 --unique-checkpoints --early-stop-patience 2 --vram-cap-mb 14000
```

Pool description:

```text
pod-oov-scale: stage1 scale-d320-h10-l13-f886-cos49152 from-scratch FP32 T1024 D320 H10 L13 F886 seed44 param-identical-to-F1280
```

## CPU evidence and holds

Precommit CPU tests pass: rawlm_cpu_tests (layout/init/reference/checkpoint-path, including the new L13/F886 26,870,080-param guard), rawlm_train_args_tests (parser/schedule/shape-probe guards, including the new L13/F886 probe authorization and rejection of wrong shapes), rawlm_early_stop_tests (production-loop call counts). All three suites pass on the proposal branch.

Do not initialize a checkpoint, contact a provider, submit a job, retry, resume, use a fallback, substitute a provider, create a duplicate, top up a job, access OD or raw OD, promote a result, or start Stage 2.

Any future GO must recheck the exact HEAD, tree, argv, input manifest, absent root, canonical preflight, recursive duplicates, and fresh budget. One submit is allowed only after that separate exact GO.
