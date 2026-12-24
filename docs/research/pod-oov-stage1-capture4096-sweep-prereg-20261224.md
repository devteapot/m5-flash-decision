# pod-oov Stage-1 capture4096 bounded sweep prereg

Status: PREDECLARED on 2026-12-24T10:10Z. This prereg authorizes only the two jobs below after a clean-HEAD preflight PASS. Lead reviews the sweep after both jobs finish. No per-job GO file is used.

## Authority and boundaries

- Lead's bounded-sweep directive permits direct submission inside these caps and the AGENTS budgets. Lead reviews protocol, budget, and results at sweep end.
- OpenDecisions remains eval-only. These trainers do not read it, and this sweep performs no OD training or evaluation.
- Vibe usage must stay below 60%. Dataset directories stay 0700 and files stay 0600. New artifact parents stay 0700 and checkpoint files stay 0600.
- `ddebd26a` remains `FAIL_PRESERVED`. These jobs use new tags, new artifact directories, and new pool sessions. This is not a retry or reclassification.
- Arch 12/12, the arch rescore, and pilot32 are complete. This sweep does not rerun them.
- Full 65536-step training is outside this sweep. A later scale run needs a new prereg and lead direction after this sweep's review.

## Identity and caps

Sweep ID: `capture4096-20261224-d337107`.

Code base: `d337107642298f7160a33c39ecb662259ad3077a`. The final prereg HEAD may differ only by this document. The launch preflight must prove that identity and bind the final HEAD, this document's SHA-256, and the full-size dress log.

| Gate | Bound |
|---|---|
| Jobs | Exactly 2, submitted within 60 seconds. No replacement jobs. |
| Sweep wall time | 2400 seconds from the first submission. |
| Colab | Trainer cap 1800 s. Local exec timeout 2400 s. At least 5 CU available before submit. No Colab job may be queued or claimed, `/tmp/m5-gpu-lock` must be free, and `colab.active_assignments` must be 0 immediately before the Colab submit. |
| Modal | Trainer cap 1800 s. App timeout 2100 s. At least $1.00 credit remaining and `billed==$0.00` before submit. |
| Vibe | Below 60% before submit. Hard pause at 60%. |
| Identities | Neither tag may appear in queue, claimed, or done records. Both artifact parents must be absent. |
| Data holds | Check `data_holds` and `data_hold_errors`. Any hold covering this worktree or these inputs stops submission for lead GO. |

Actual CU, Modal credit, elapsed time, and Vibe usage are recorded at sweep end. A reserve is a preflight minimum, not a claim about final usage.

## Jobs and fresh artifacts

1. Colab capture qualification:
   - Tag: `capture4096-colab-20261224-d337107`.
   - Provider and shape: Colab T4, FP32, from-scratch seed 44, profile `capture4096`.
   - Checkpoint: `/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-capture4096-colab-20261224-d337107/checkpoint.bin`.
   - Purpose: qualify chunked upload, captured assembler streams, and checkpoint preservation on the new Colab path.
2. Modal matched control:
   - Tag: `scale4096-modal-20261224-d337107`.
   - Provider and shape: Modal L4, FP32, from-scratch seed 44, existing profile `scale4096`.
   - Checkpoint: `/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-scale4096-modal-20261224-d337107/checkpoint.bin`.
   - Volume path: `runs/scale4096-modal-20261224-d337107/checkpoint.bin` on `m5-rawlm-stage1`.
   - Purpose: provide a matched provider control. It does not qualify the Colab transport path.

## Accepted inputs and expected evidence

- Pack: `/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223`.
- Pack meta SHA-256: `e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5`.
- Vocab: `/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json`.
- Vocab SHA-256: `fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565`.
- Both jobs use B1, T1024, D128, H4, L4, F512, V16374, 5,241,472 parameters, LR 0.0003, and seed 44.
- Both use 4096 train rows and 256 validation rows. Eval runs every 512 steps with 256 batches. Logging runs every 64 steps.
- Required data marker: `data: train_rows=4096 val_rows=256 train_tokens=339161919`. The token count is for the full train file before row limiting.
- Required predicted positions: 3,834,924 train and 239,320 validation.
- Required log steps: 1, 64, 128, through 4096. Required eval steps: 512, 1024, through 4096.
- Reference: `9742483b`, log SHA-256 `daa1a47757003b7bd08a0edda47d5803ce2221142aa8e2765b03bdf466cf2113`. Its final val NLL 5.404193911 is descriptive only.
- Colab remote command: 756 bytes, SHA-256 `46525af2c5d9bfe60848a7745240ea693741578d6a9de6a416d9518140d2f0a9`.
- Modal remote command: 609 bytes, SHA-256 `bfc3c06ab189a91a3e4a5675d669fd7a3c4f198b98121e75bfdbe9832692866d`.
- Final preflight recomputes both commands and all input identities.

## Exact submissions

Run both commands within 60 seconds after the same preflight PASS. Do not edit either argument string. Immediately before the Colab command, recheck that no Colab job is present in the queue or claimed records, `flock -n /tmp/m5-gpu-lock -c true` succeeds, and `colab.active_assignments == 0`. If any check fails, submit neither job and defer the sweep; queueing behind foreign work counts against the wall cap and is not allowed.

Colab:

```bash
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/pod-oov-stage1-65536-a194eed-20261224 \
  --desc "pod-oov: Stage1 capture4096 Colab T4 FP32 seed44 capture4096-colab-20261224-d337107" \
  --provider colab --gpu T4 --time-budget 1800 \
  --extra "--rawlm --exec-timeout 2400 --upload-chunk-mib 32 --run-profile capture4096 --run-tag capture4096-colab-20261224-d337107 --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-capture4096-colab-20261224-d337107/checkpoint.bin --self-test --measure-vram --validate-pack --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 --lr 0.0003 --seed 44 --max-steps 4096 --max-rows 4096 --val-rows 256 --eval-every 512 --eval-batches 256 --log-every 64 --save-every 512 --unique-checkpoints --vram-cap-mb 14000"
```

The pool supplies `--exec-timeout 3600.0` for this budget. The later `--exec-timeout 2400` in `--extra` is required and is pinned by `test_capture4096_pool_timeout_override`.

Modal:

```bash
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/pod-oov-stage1-65536-a194eed-20261224 \
  --desc "pod-oov: Stage1 scale4096 Modal L4 FP32 seed44 scale4096-modal-20261224-d337107" \
  --provider modal --gpu L4 --time-budget 1800 \
  --extra "--rawlm --run-profile scale4096 --run-tag scale4096-modal-20261224-d337107 --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --self-test --measure-vram --validate-pack --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 --lr 0.0003 --seed 44 --max-steps 4096 --max-rows 4096 --val-rows 256 --eval-every 512 --eval-batches 256 --log-every 64 --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-scale4096-modal-20261224-d337107/checkpoint.bin --volume m5-rawlm-stage1"
```

## Preflight gates

1. Require a clean actual HEAD and proof that all code is byte-identical to `d337107642298f7160a33c39ecb662259ad3077a`.
2. Require CPU CTest, C++17 syntax checks, Python compilation, and all 38 runner/volume tests to pass.
3. Verify `/home/carlid/dev/m5-rig/rig-argv-preflight` SHA-256 `eab1e9a0495154a7cc47b121082fe4a91ea39c04fd51dc104ba5ba6341432baa`. Run it separately with this worktree and the exact provider/`--extra` strings for both submissions above, as required by lead's reflect directive. Require two PASS results and bind both output SHA-256 values in the launch report.
4. Require the full-size local dress rehearsal to execute the rendered Colab assembly path with the exact Colab argv. Verify 13 chunks, exact assembled size and SHA-256, both captured assembler markers, runner cleanup, and temporary-file cleanup. Bind its log SHA-256 in the launch report.
5. Reverify all 12 pack binary files, pack and vocab identities, CC0 provenance, census bindings, private modes, and zero OD matches with the known-overlap control.
6. Verify reference identity and completeness. Verify the Modal volume and the absence of `runs/scale4096-modal-20261224-d337107/checkpoint.bin`.
7. Check both artifact parents, the Modal volume path, queue, claimed, and done records for duplicates. Check provider reserves, Vibe usage, and data holds immediately before submission. Additionally require no queued or claimed Colab job, a free `/tmp/m5-gpu-lock` (nonblocking `flock` probe), and `colab.active_assignments == 0` immediately before the Colab submit; otherwise defer both jobs without submitting.
8. Submit exactly the two commands above only after every gate passes. Record both job IDs and the submit-log SHA-256 values. Any preflight failure submits nothing.

## Success gates

Both jobs must pass every applicable gate. One job's success does not cancel the other job's failure.

Colab requires:

- Genuine READY, expected commit, remote exit 0, and local exit 0.
- All chunk upload markers, `REMOTE_ASSEMBLER_STDOUT_BEGIN` and `REMOTE_ASSEMBLER_STDOUT_END`, both assembler-produced markers, and `REMOTE_ASSEMBLER_CLEANUP_PASS`.
- Remote T4, extracted-input SHA-256, CTest, and self-test evidence.
- Exact data, step, eval, position, and VRAM evidence. Finite train and val NLL and peak VRAM within 14000 MB.
- Exactly 10 checkpoint paths: 8 periodic files from step 512 through 4096, `checkpoint-best.bin`, and `checkpoint.bin`.
- Local parent 0700 and files 0600. Every local file matches remote size and SHA-256 and has the expected header, architecture, seed, step, parameter count, and payload size.
- `RUN_LOG_VERIFY_PASS`, `CHECKPOINTS_VERIFY_PASS`, and `RAWLM_STRICT_RUN_VERIFY_PASS` in the correct local order. Checkpoint download occurs before upload-marker, eval-trend, and repeat-delta gates.

Modal requires:

- Genuine remote completion, expected commit, remote exit 0, and local exit 0.
- Exact profile, data, step, eval, position, and VRAM evidence.
- `RUN_LOG_VERIFY_PASS` and `CHECKPOINT_DOWNLOAD_PASS`.
- One local `checkpoint.bin` with mode 0600 and exact remote size and SHA-256.
- Absence of the old volume path before launch and presence of the new volume path after completion.

For both jobs, shared predicted positions must match each other and `9742483b` exactly at steps 1, 512, through 4096. Print every NLL delta with 17-digit formatting. Deltas are descriptive. No bit-identity claim, new tolerance, or legacy-gate change is allowed.

## Sweep disposition

- Sweep PASS requires two strict job PASS results, all local checkpoint checks, exact shared positions, complete logs, and budget records.
- Any failure, timeout, missing marker, hash mismatch, position mismatch, or budget violation ends the sweep with ISSUES or BLOCKED. Do not submit a replacement.
- Preserve pool logs, done records, local checkpoints, and collection reports. A post-download validation failure still leaves the downloaded checkpoints intact for review.
- Send one aggregate report with job IDs, commit, plan and preflight SHA-256 values, metrics, checkpoint identities and modes, drift, eval upticks, elapsed time, and actual budget usage. Lead reviews at sweep end.
- Make no quality, lift, promotion, or full-scale claim from this qualification sweep.

## Review evidence

- Capture fix: `e3282f4611ead3813285b9dada1e1aa5773782c5`.
- Qualification profile: `d337107642298f7160a33c39ecb662259ad3077a`.
- Independent reviews: stage1-review turns 10, 11, 12, 13, and 14. The pool-timeout blocker was closed by an exact pool-argv regression. Turn 13's foreign-Colab lock/wall-cap blocker was closed before any submission by the explicit slot-idle gate above; turn 14 found no remaining blockers.
- Lead reflect requires `rig-argv-preflight` on every distinct sweep argv; gate 3 pins the reviewed script and requires separate Colab and Modal PASS results. Reflect evidence: `logs/rig-argv-preflight-reflect-20261224.json`.
- Parent-failure logs: capture regressions SHA-256 `9f375c6df44b7f317431c3706dd84d4910cfa0b709393711456bcc04157c8839`; qualification regressions SHA-256 `514aa9db444971bfa555b32a1083990a317369b7a504b49fab3311bfbec0cfab`; pool-timeout regression SHA-256 `895c628ba58c5d44150ea9c9338ae2093f68454d5690a6071ec393b97b907a72`.
- Current suite: 38 tests PASS. Final clean-HEAD logs and the full-size dress log are bound by the launch preflight.
