# pod-oov Stage-1 Raw-LM scale131072 Colab plan (predeclared)

Status: PREDECLARED BEFORE GPU SUBMIT. This plan authorizes no quality, lift, warm-start, promotion, merge, or external-release claim.

## Authority and holds

- Wave direction: `logs/lead-direction-20261224T1246Z-parallel-wave.md`, SHA-256 `a286aa81d0a7f08b05a1981775eba10d00367435e590b3b7ac5ff65c5b7f9b74`, pod-oov items 8 and 10. The pod has bounded Colab submit authority. Keep the lane serialized and send exact argv and the job ID at launch.
- Compatibility disposition: `logs/pod-oov-wave1246-compatibility-disposition-20261224.json`, SHA-256 `85064a1cba26efcf50c11d91328898e2c98467ff7974afdc0349c30a18f52aa2`. The reviewed adapter pins step 32768, so both new source identities failed closed. No OD screen or Stage-2 submit is authorized by this plan.
- The fresh Stage-1 job proceeds under wave item 8 after that gap report. Stage-2 remains held for a reviewed adapter, lead pack verification, and a drained Colab lane.
- Base: `f28f23f620606eada1eb7853dcbc152ea17f528b`. Worktree: `/home/carlid/dev/m5-rig/wt/pod-oov-stage1-131072-20261224`, branch `rig/pod-oov-stage1-131072-20261224`. The launch report must bind the new clean HEAD.
- Preserve all 18 `de9af630` checkpoints and the `ddebd26a` strict failure. No retry, replacement, Modal fallback, optimizer resume, or `rig/main` merge is authorized.

## Run identity and exact configuration

- Run tag: `s131072-20261224T1255Z-wave1246-capture`.
- Provider: pool `colab`, T4, FP32. The pool assigns a fresh `pool-<job-id>` session.
- From scratch, seed 44, LR 0.0003. Do not pass `--init-from`.
- V=16374, D=128, H=4, L=4, F=512, T=1024, batch=1, 5,241,472 parameters.
- Steps=131072 and max train rows=131072. Use the first 131072 rows in sequential order with no shuffle and no wrap. The accepted pack has 363145 train rows.
- Validation rows=2048. Eval every 8192 with 2048 batches. Log every 512. Save every 8192.
- Trainer cap=7200 seconds. Local exec timeout=9000 seconds. The measured 65536-step trainer time was 3400.850158 seconds. Doubling it projects 6801.700316 seconds and leaves 398.299684 seconds under the trainer cap. This is an estimate, not a guarantee. A cap stop fails closed without a retry.
- Expected schedules: 257 train logs at `1,512,...,131072`; 16 evals at `8192,...,131072`; 18 checkpoints with 16 periodic files at `8192,...,131072`, plus `checkpoint-best.bin` and final `checkpoint.bin`.
- Each checkpoint must be 20,965,968 bytes. The artifact parent must be absent before launch and created mode 0700. Files must be mode 0600.
- Artifact root: `/home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-131072-20261224T1255Z-wave1246-capture`.
- Upload with 32 MiB chunks, captured stdout and stderr, per-chunk size and SHA markers, a separate assembler upload, remote size and SHA verification, atomic assembly, and part cleanup.

## Accepted inputs and expected coverage

- Pack: `/mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223`; meta SHA-256 `e4ec9733b42d7fbdd6da86db1db48374e3d1bf904bc3e027766083ae92014cd5`.
- Vocab: `/mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json`; SHA-256 `fb4e0399e85d833d01b53d5d59fb107fedb8e49a6b1b33704929082e6557c565`.
- Reverify every input hash and mode, the accepted provenance, and the OD-disjoint screen with its known-overlap control. The prior pack report is `logs/pod-oov-stage1-scale65536-pack-preflight-f28f23f-1109Z-20261224.json`, SHA-256 `6bf073e76dd9fcbf6edced802415c827d7fa4986efb5f696307c890afb7930b3`. Do not use new data.
- Expected input manifest SHA-256: `05adb7a61694fbc5105ca7174fd5c64ecd715c0145f52c12af8e17401b6bc053`.
- Expected data marker: `train_rows=131072 val_rows=2048 train_tokens=339161919`. The trainer reports the full train token file count before row limiting.
- Independently computed row-limited coverage: 127,807,014 train tokens, 127,675,942 train predicted positions, and 1,955,207 validation predicted positions.
- The rendered remote command is 765 bytes with SHA-256 `d15a45a8114667028b682c04db6e3adb340a6b94e80e512a59b60e5d91dd47f1`. Final preflight must recompute it from the submitted HEAD and exact argv.

## Exact submission

```bash
python3 /home/carlid/dev/m5-flash-decision/pool/pool.py submit \
  --worktree /home/carlid/dev/m5-rig/wt/pod-oov-stage1-131072-20261224 \
  --desc "pod-oov: Stage1 Raw-LM PMC scale131072 seed44 Colab-1 T4 FP32 s131072-20261224T1255Z-wave1246-capture" \
  --provider colab --gpu T4 --time-budget 7200 \
  --extra "--rawlm --exec-timeout 9000 --upload-chunk-mib 32 --run-profile scale131072 --run-tag s131072-20261224T1255Z-wave1246-capture --rawlm-pack /mnt/ssd/m5-datasets/pod-oov-rawlm-pack-real-final-20261223 --rawlm-vocab /mnt/ssd/m5-datasets/pod-oov-s1-standard-20261223/candidate-amend2048-20261223/vocab.json --checkpoint-out /home/carlid/dev/m5-rig/artifacts/pod-oov-stage1-131072-20261224T1255Z-wave1246-capture/checkpoint.bin --self-test --measure-vram --validate-pack --rawlm-skip-test --batch-size 1 --seq-len 1024 --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512 --lr 0.0003 --seed 44 --max-steps 131072 --max-rows 131072 --val-rows 2048 --eval-every 8192 --eval-batches 2048 --log-every 512 --save-every 8192 --unique-checkpoints --vram-cap-mb 14000"
```

## Fail-closed gates

1. Before submit, require a clean actual HEAD, passing CPU and Python tests, a full-size dress rehearsal, exact argv and data preflight, no duplicate tag or active Colab job, no covering data hold, and an absent artifact parent. Refresh pool and budget state. Require Colab active=0, sufficient CU inside the 2500-CU hard budget, Modal `billed==$0.00`, and Vibe below 50 percent. Pause at 50 percent and stop at 60 percent.
2. Require genuine Colab READY, remote exit 0, local exit 0, the actual T4, exact extracted input hashes, remote CTest, and the Raw-LM self-test. A pre-READY HTTP 503 or tier failure stops for lead review. Do not retry or use Modal.
3. Require the exact data marker, 131072 steps, 257 train logs, 16 evals, strictly increasing post-optimizer elapsed times, finite train and validation NLL, positive VRAM samples, and `0 < peak_vram_mb <= 14000`.
4. Require all 18 checkpoint names, remote and local size and SHA equality, mode 0600, and the `M5RAWLM1` version-1 header with exact architecture, special IDs, seed, step, parameter count, and payload size. Best markers must identify the minimum printed eval NLL.
5. Compare shared positions exactly against `32bf9032`, `173c86bf`, and `37f46601`. Print every NLL delta with 17-digit formatting. Record drift and eval upticks as descriptive evidence. Do not add a tolerance or claim bit identity. The `173c86bf` local legacy failure and the `ddebd26a` strict failure remain preserved.
6. Stop on any actual hash, data, OD, init, deadline, cap, permission, or budget violation. Preserve the worktree, logs, and artifacts. Do not submit a replacement.

## After the run

Yield for the pool push. Collect aggregate metrics, coverage, timing, VRAM, eval trend, checkpoint identities, and reference deltas into a mode-0600 report. Send one aggregate result for lead review. Remove the finished job worktree only after collection and hash-verified preservation. Conditional Stage-2 work remains held for the reviewed adapter, lead pack verification, and Colab drain.
