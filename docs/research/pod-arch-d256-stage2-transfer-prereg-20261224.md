# D256 Stage-1 to Stage-2 transfer prereg

Mission timestamp: 2026-12-24T23:08Z. CPU Phase A technical tests pass. No GPU job or OD eval has been submitted. Paths are relative to `/home/carlid/dev/m5-rig` unless they are absolute.

## Objective and claim boundary

Measure whether D256 Stage-1 checkpoint `df6504df…` transfers into synthetic Stage-2 training and initial real-OD evaluation differently from explicit D128 controls. Report descriptive technical metrics only. Independent lead rescore is required before any quality claim. No causal scale, lift, superiority, speed, or promotion claim is preregistered.

## Arms and init identity

| Arm | Source checkpoint and SHA-256 | Strict evidence SHA-256 | Local and global step | Adapted V2 init and SHA-256 |
|---|---|---|---|---|
| T `d256-best36864` | `artifacts/pod-oov-stage1-d256-best28672-lowlr8192-20261224T2138Z/checkpoint-best.bin`; `df6504dfd5fc78d8236d8c94a63b77b66e9e51fd82449ef9a96712d64d1cbce9` | `06c8044fd57db633b7373aa4abde17100dba333b85220ca14e0ff954420938d5` | 8192 and 36864 | `private/pod-arch-d256-stage2-20261224T2308Z/real/d256-best36864-v2.bin`; `469bebec2016344d0f6bbb1573d87a99fd476c197144e69ec090afbfb4f4df55` |
| C-best `d128-best141312` | `artifacts/pod-oov-stage1-best131072-constant16384-20261224T165100Z/checkpoint-best.bin`; `1a185d572cf33cad6713ff4a5a90887b2b91215f6fb4f797fbe2036d3b7fb47f` | `fb6a196be0d2f762c67a4ba9634edb8715fbc95c5636d5acb994f738f15f0623` | 10240 and 141312 | `private/pod-arch-d256-stage2-20261224T2308Z/real/d128-best141312-v2.bin`; `37b70cbe1358ad50704b4f9b162d21f7143adf2411e0fd7beaa1fb287f6aa98a` |
| C-step `d128-step36864` | `/mnt/ssd/m5-rig-heavy-archive/20261224T1510Z/m5-rig/artifacts/pod-oov-stage1-65536-20261224T1109Z-f28f23f-capture/checkpoint-step00036864.bin`; `3ad607cad9e25acc15c4c6aec1b4b9c13dca2486484b5abb18e46545c77b0a27` | `6baec54bb7f68419a8e9baea70b42aa959004880f6eee82ef238650348816f2d` | 36864 and 36864 | `private/pod-arch-d256-stage2-20261224T2308Z/real/d128-step36864-v2.bin`; `189143c73a0d9e4ec3c3e59179b9c1c310e3d68c037e7fdca68ef34c9b083225` |

The strict evidence files are `logs/pod-oov-stage1-d256-best28672-lowlr8192-39f3f72f-collection-20261224.json`, `logs/pod-oov-stage1-best131072-constant16384-0792f060-collection-20261224.json`, and `logs/pod-oov-stage1-scale65536-de9af630-collection-20261224.json`. Their order matches the table.

| Arm | Decision target | Parameters | Layout SHA-256 | V2 identity SHA-256 |
|---|---|---:|---|---|
| T | D256/H8/L4/F1024 | 7,837,952 | `9bb4e46913aff7e09b95a1c8f01bf39765079812405ec0c69135876d251733fa` | `45219d24ce885299a3b7081e2e441832880925c5b5b93726b3e1ca9105fa6cfa` |
| C-best and C-step | D128/H4/L4/F512 | 3,017,856 | `d1a7250e4fcae2913c24a2fd2e600509eaf882c80e10edf7f9b2d165ae82f504` | `559c9c36ca1658a41cf16c27959a00c89f7188769844dbe62cb29ebf83d6c1d4` |

All sources are mode 0600 in mode-0700 parents. They remain read-only. C-step had one transient short read before output creation. Three full reads then matched its SHA. One documented CPU reread also passed. See `private/pod-arch-d256-stage2-20261224T2308Z/logs/adapt-d128-step36864-io-note.md` and `adapt-d128-step36864-reread.log`.

V1 identity contains only role and vocab. It collides across D128 and D256 at `50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874`. This track rejects V1. C-best also matches the prior reviewed V1 payload and the V1-to-V2 migration output byte-for-byte.

## Matching criterion and limitations

- **Data:** every arm uses synthetic2357 pack manifest `a1026c804545f96b8442e16b29ade139e0e0c1397fa01e6877a29ed52d2c84fc`. Splits are 1996/181/180. Meta SHA-256 is `452c5878bc322525c8b2f5a3067af5fa0ea6336f9178a900317447459a1dced1`. Vocab SHA-256 is `7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac`. Role image SHA-256 is `05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a`.
- **OD screen:** `private/pod-arch-d256-stage2-20261224T2308Z/logs/od-screen-synthetic2357.json` has SHA-256 `7f05c07d33ac56433864a2375ea229797d8fa3026d2e6122827952459e6b503e`. It covers 2,357 rows. Blocking matches and insufficient rows are both zero.
- **Adapter:** exact token strings and approved aliases control embedding copies. RMSNorm and pre-RMSNorm SwiGLU blocks copy. Q/K/V/out and the Raw-LM LM head do not copy. Other target values use param-init seed 42. AdamW state starts fresh.
- **Training:** every arm uses Modal L4, FP32, seed 42, batch 1, and strict sequence 1024. Every full arm uses 4000 steps, LR 0.0003, Muon LR 0.00125, warmup 500, final LR 0.00003, and final Muon LR 0.000125. Evaluation and validation run every 250 steps. The runner budget is 1800 seconds.
- **Endpoint:** final step 4000 is primary. Early stopping and `--best-output` are off. Periodic saves at steps 3000 and 4000 are required. Step 3000 is a secondary diagnostic. Logged best validation is descriptive only.
- **T versus C-best:** this is a best-checkpoint transfer contrast. Stage-1 cursors and trajectories differ. It is not a causal scale or step effect.
- **T versus C-step:** global step and geometry match. LR and trajectory differ. This is not a causal scale effect either.
- **Provider:** primary contrasts stay within Modal. Lead permits Colab for this mission after fresh gates. The initial plan uses Modal only. The old s45 sweep stays unsubmitted. Cross-provider latency comparisons are invalid.

## Job plan and cap

The smoke counts toward the four-training-job limit. Reserves are USD. Actual rows are reconciled once at batch or sweep end.

| Job | Purpose | Runner | Reserve |
|---|---|---|---:|
| 1 | T technical smoke, 20 steps with constant LR | Modal L4 FP32, 600 s | $0.05 |
| 2 | T full final-4000 | Modal L4 FP32, 1800 s | $0.30 |
| 3 | C-best full final-4000 | Modal L4 FP32, 1800 s | $0.075 |
| 4 | C-step full final-4000 | Modal L4 FP32, 1800 s | $0.075 |
| 5–8 | Initial OD common and overt phases for T and C-best | Modal L4 FP32 eval-only | $0.20 total |

Total reserve is $0.70. The actual-plus-reserve cap is $1.00. A fresh projection above $1.00 stops later jobs. Actual spend above $1.00 stops the track. A missing or duplicate app row at reconciliation stops later sweeps. Modal `billed != $0.00` or Vibe above 60% also stops the track. No GPU retry or provider substitution is allowed.

## Exact argv and paths

The code blocks are exact pool `extra` strings. Pool submit supplies `--provider modal`, `--gpu L4`, and `--time-budget` separately. Materialize the full template into `private/pod-arch-d256-stage2-20261224T2308Z/argv.json` before submit. Record each literal string and its SHA-256 there.

Smoke `extra`:

```text
--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 20 --seed 42 --lr 0.0003 --a1-pool --d-model 256 --n-heads 8 --n-layers 4 --d-ff 1024 --compute-dtype fp32 --eval-every 10 --keep --volume m5-arch-d256-stage2-smoke-20261224 --train-args '--eval-batches 0 --muon-lr 0.00125 --val-every 10 --val-batches 0 --init-from data/init_checkpoint.bin'
```

Full `extra` template:

```text
--batch-size 1 --seq-len 1024 --strict-seq-len --max-steps 4000 --seed 42 --lr 0.0003 --a1-pool --d-model D_MODEL --n-heads N_HEADS --n-layers 4 --d-ff D_FF --compute-dtype fp32 --eval-every 250 --keep --volume VOLUME --periodic-out PERIODIC_OUT --train-args '--eval-batches 0 --muon-lr 0.00125 --lr-final 0.00003 --muon-lr-final 0.000125 --lr-warmup 500 --val-every 250 --val-batches 0 --init-from data/init_checkpoint.bin --save-at 3000,4000 --save-dir periodic'
```

| Arm | D_MODEL | N_HEADS | D_FF | Volume | Periodic output |
|---|---:|---:|---:|---|---|
| T | 256 | 8 | 1024 | `m5-arch-d256-stage2-d256-best36864-20261224` | `/home/carlid/dev/m5-rig/artifacts/pod-arch-d256-stage2-d256-best36864-20261224T2308Z` |
| C-best | 128 | 4 | 512 | `m5-arch-d256-stage2-d128-best141312-20261224` | `/home/carlid/dev/m5-rig/artifacts/pod-arch-d256-stage2-d128-best141312-20261224T2308Z` |
| C-step | 128 | 4 | 512 | `m5-arch-d256-stage2-d128-step36864-20261224` | `/home/carlid/dev/m5-rig/artifacts/pod-arch-d256-stage2-d128-step36864-20261224T2308Z` |

Each job uses a fresh detached worktree at one committed HEAD:

| Job | Worktree |
|---|---|
| Smoke | `wt/pod-arch-d256-stage2-smoke-d256-20261224T2308Z` |
| T | `wt/pod-arch-d256-stage2-full-d256-best36864-20261224T2308Z` |
| C-best | `wt/pod-arch-d256-stage2-full-d128-best141312-20261224T2308Z` |
| C-step | `wt/pod-arch-d256-stage2-full-d128-step36864-20261224T2308Z` |

Each `data/` directory contains exactly these 18 pack files: `format_report.json`, `meta.json`, `vocab.json`, and `{train,val,test}_{tokens,len,k,target,outcome}.bin`. It also contains that arm's `init_checkpoint.bin`. `manifest.json` and `split_map.jsonl` stay outside the runner data directory. A derived data manifest at `private/pod-arch-d256-stage2-20261224T2308Z/manifests/JOB.json` pins all 19 runner files.

The smoke writes its final `checkpoint.bin` in its worktree. Each full job writes its final `checkpoint.bin` in its worktree and periodic files under the table's output directory. Output parents must be absent before submit. The step-4000 periodic checkpoint and final `checkpoint.bin` must be byte-identical.

## Initial OD boundary

Start OD only after strict synthetic training collection passes for T and C-best. Run at most four eval-only jobs. Each arm gets common 2311/T1024 and overt 42/T2304. Use final step-4000 checkpoints and the unmodified official scorer. C-step gets no initial OD job under this cap.

Phase cardinality is explicit: common has 2311 feasible rows; overt has 42 rows comprising 39 over-T rows plus 3 padding controls duplicated from common. Common+overt therefore emits 2353 phase predictions covering 2350 unique OD rows, not full-2352 coverage. The remaining two role-guard rows require rga/rgb, which this prereg does not authorize.

Report phase-specific aggregates only. This prereg does not authorize rga/rgb jobs, a full-2352 merge, or a full-coverage claim. Request independent lead rescore. Later phases need separate lead authorization, a fresh cap check, and a prereg amendment. Never use OD for training or prompts. Never modify `score.py` or publish raw OD or external rows.

## Stop conditions and deliverables

Stop on any source, init, data, hash, mode, layout, identity, cursor, OD, duplicate, or budget mismatch. Stop on a D256 CUDA compile or smoke failure. Stop on missing strict collection or a broken invariant. Do not use the old Stage-2 GO chain, custom authority manifests, or governance wrappers.

Deliver normal source and test changes, the clean HEAD, literal argv and data manifests, job IDs, one-time strict collection reports, billing reconciliation, aggregate metrics, and the control limitations above. CPU evidence stays in `private/pod-arch-d256-stage2-20261224T2308Z` with directory mode 0700 and file mode 0600.

The independent transfer verifier passes all three arms and 11 negative tests after review follow-up: the driver reads and re-reads actual evidence bytes, adapter-side configs match the FP32 training prereg, and the param-init dump removes partial outputs on failure. Its report is `private/pod-arch-d256-stage2-20261224T2308Z/logs/transfer-verify-review-fixes-20261224T2356Z.json`, SHA-256 `a79be7126f7f8d4b7f8f575e650c0bedc699c0fc8a0d0e858db1361553b4474d`. The project regression summary passes 16 suites. The summary is `private/pod-arch-d256-stage2-20261224T2308Z/logs/regressions/summary.json`; its current SHA-256 is recorded in `head-pin.json`.

After commit, record the clean full HEAD and tree in `private/pod-arch-d256-stage2-20261224T2308Z/head-pin.json` before preflight. This document does not embed its own commit hash.
