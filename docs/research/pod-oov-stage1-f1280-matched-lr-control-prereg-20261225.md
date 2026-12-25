# Stage-1 F1280 matched LR control prereg

## Status

This is a CPU-only preregistration. It does not authorize execution.

The requested lead decision is one future canonical Colab T4 control run. Lead must expressly accept the repeated rows and the sole held init before any exact GO. No proposed init or final checkpoint was read or initialized during this proposal.

## Measured basis

Job `56b7cc92` completed a fresh-optimizer LR `1e-6` branch from the global-38912 F1280 weights. It stopped for patience at local 4096 and global 43008. Its best remained the init at val NLL `4.339271455`. Its final val NLL was `4.339879749`. It reached zero rows in `[43008,47104)`.

Lead accepted that result for descriptive closeout only in `private/lead-oov-56b7cc92-result-acceptance-20261225T2057Z/ACCEPTANCE.md`, SHA-256 prefix `4745110e` as supplied by lead. The accepted report is `private/pod-oov-f1280-replay-branch-result-20261225T2046Z/result-report.md`, SHA-256 `692afb6a7dc43ee891e9a90c4bf1e6520e62d8cc76ae753b05d92d7918d8a45b`.

Lead ruling `64a46a1d` named a matched fresh-optimizer LR `1e-5` control from the same checkpoint and rows as the requirement for LR-specific attribution. This proposal implements that control design. It does not repeat the LR `1e-6` run.

Both completed D320 LR `1e-6` branches, jobs `311f7c69` and `56b7cc92`, left the init as best. This control tests LR `1e-5` under identical init, row, and optimizer-reset conditions instead of starting another unmatched low-LR continuation.

## Exact estimand

The estimand is the difference in corpus token-weighted `val_lm_nll` between two matched fresh-optimizer branches at each shared actual global step.

The completed reference branch uses constant LR `1e-6`. The proposed control uses constant LR `1e-5`. Both branches start from the same weights, follow the same row sequence, reset Adam moments, and use the same evaluation and early-stop rules.

The contrast is control minus reference. It applies only at global steps where both runs have actual measurements. It is a single-seed matched contrast, not a population causal effect.

## Fixed run identity

| Field | Proposed value |
|---|---|
| Profile | `d320-f1280-best38912-lr1e5-control-8192` |
| Tag | `d320-f1280-best38912-lr1e5-control-8192-20261225T2107Z` |
| Provider | Canonical Colab T4 only after a separate exact lead GO |
| Model | FP32 V16374, D320, H10, L10, F1280, T1024, B1 |
| Seed | 44 |
| Learning rate | Constant `1e-5`, `lr-final -1` |
| Local steps | 8192 maximum |
| Row range | `[38912,47104)` |
| Start row and init global step | 38912 |
| Evaluation | Every 2048 steps, 2048 val rows and batches |
| Early stop | Patience 2 from init-best val NLL `4.339271455` |
| Checkpoints | `save-every 0`, unique best and final checkpoints |
| Pool cap | 3600 s |
| Exec cap | 5400 s |
| VRAM cap | 14000 MiB |

The caps bound the run. They do not promise all 8192 steps.

The sole proposed init is:

`/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint-best.bin`

Its accepted identity is SHA-256 `22c5d209cc74998ad547c3da328fdaa1666cf686fcb91931ad8db2523d5084d5`, 107480400 bytes, mode 0600, header local step 2048, global step 38912, seed 44, and 26870080 FP32 parameters. Every other init is forbidden. This includes the finals from jobs `1543163b`, `56b7cc92`, and `7cd74197`.

The pack and vocab paths are unchanged from the accepted reference branch. The execution GO must regenerate and verify the complete input manifest, including the sole init. This proposal did not regenerate that manifest or rehash the proposed init.

The proposed artifact root is:

`/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best38912-lr1e5-control-20261225T2107Z`

It must remain absent until an exact GO. Create it once with mode 0700 and files with mode 0600.

## Row cursor and optimizer disclosure

Rows `[38912,43008)` were consumed by job `1543163b` after it saved the init. Job `56b7cc92` replayed those rows. The proposed control would replay them again.

Rows `[43008,47104)` were not reached by either completed branch. They are new to this control only if the control reaches them.

| Local steps | Global step | Repeated rows | New rows | Train positions | Val positions |
|---:|---:|---:|---:|---:|---:|
| 2048 | 40960 | 2048 | 0 | 2014702 | 1955207 |
| 4096 | 43008 | 4096 | 0 | 4024569 | 1955207 |
| 6144 | 45056 | 4096 | 2048 | 6012213 | 1955207 |
| 8192 | 47104 | 4096 | 4096 | 8004995 | 1955207 |

These position totals come from the accepted reference prereg. The execution GO must reproduce them from the pinned pack.

Checkpoints contain parameters but no Adam moments. The exact source zeroes gradients and both Adam moments during init. This is a fresh optimizer, not an optimizer resume.

## Reference measurements and comparison rules

The reference log is `/home/carlid/dev/m5-flash-decision/pool/logs/56b7cc92.log`, SHA-256 `bfbd4d19f2875600bda0df4d1370c270de14849b797f7f198184e5bff8358ff9`.

| Global step | Reference val NLL | Reference meaning |
|---:|---:|---|
| 38912 | 4.339271455 | Init and best |
| 40960 | 4.340688956 | Local 2048 eval |
| 43008 | 4.339879749 | Local 4096 eval and final |

Compare only shared actual global steps. Use decimal arithmetic for control minus reference deltas. Do not reconstruct unreached steps or reference values.

Backward uses `atomicAdd`. Do not require bit-identical parameters or logs between runs. Report the actual LR markers, val NLL values, endpoints, and measured deltas.

## Claim limits

Claims are limited to descriptive single-seed matched val NLL contrasts and the actual endpoint.

The repeated rows and the init history remain part of the estimand. No all-fresh-data claim is permitted. No general LR-causal, optimizer-causal, cross-seed, cross-step, or general-improvement claim is permitted. No promotion, production, or Stage-2 claim is permitted.

A result does not authorize another run. Any further init or run needs a new proposal, review, and exact lead GO.

## Exact extra argv

```text
--rawlm --exec-timeout 5400 --upload-chunk-mib 32 --run-profile d320-f1280-best38912-lr1e5-control-8192 --run-tag d320-f1280-best38912-lr1e5-control-8192-20261225T2107Z --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --init-from /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best36864-lr1e5-20261225T1740Z/checkpoint-best.bin --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-d320-f1280-best38912-lr1e5-control-20261225T2107Z/checkpoint.bin --self-test --measure-vram --validate-pack --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 320 --n-heads 10 --n-layers 10 --d-ff 1280 --lr 0.00001 --lr-final -1.0 --seed 44 --max-steps 8192 --max-rows 47104 --start-row 38912 --init-global-step 38912 --val-rows 2048 --eval-every 2048 --eval-batches 2048 --log-every 512 --save-every 0 --unique-checkpoints --early-stop-patience 2 --init-best-val-nll 4.339271455 --vram-cap-mb 14000
```

Extra argv SHA-256: `c53740221885f60f66114eca9d4dd80e4e75ef6486fea697bf3871e9d1e7b4f4`.

Remote command SHA-256: `423230875608f27b80ab34fa4623ad2880f13ce332e45894d6ffa931cedca3fd`.

The focused test pins the full remote command and rejects profile drift.

## CPU evidence and holds

Precommit CPU tests pass 7/7 focused, 39/39 shared runner, and 10/10 early-stop checks. The shared runner initially hit a `/tmp` quota. The preserved failure and the successful run with a rig-local `TMPDIR` are in the proposal evidence root.

Do not initialize a checkpoint, contact a provider, submit a job, retry, resume, use a fallback, substitute a provider, create a duplicate, top up a job, access OD or raw OD, promote a result, or start Stage 2.

Any future GO must recheck the exact HEAD, tree, argv, input manifest, sole init, absent root, canonical preflight, recursive duplicates, and fresh budget. One submit is allowed only after that separate exact GO.
