# CANARY-CARD-ADDENDUM — external VRAM anchor 562d5adb folded into the 100M headroom/canary card

Authority: lead message 2026-12-30 (job 562d5adb DONE, "CPU-only fold into 100M headroom/canary card using this external high-water. NO GPU/submit").
Additive to `phaseB_canary_argv_DONOTSUBMIT.txt` (sha 5cc805f8…) — that file is UNCHANGED; this addendum supplements it. Branch `rig/pod-scaling-ladder-phaseB-100m`, head `00c26b3285fab2d2451a13bb3cca29db159603aa` + this addendum commit.
All inventory values [code-derived]; the anchor is [measured]. Estimates labeled as such. NOT a fit claim; no device gate is closed by this addendum.

## 1. Measured anchor — exact identity (from canonical pool record + log)

- Job `562d5adb`, colab T4, commit `18b9d7fa673098456f60c73692ab8b428133b1ab`, exit 0, elapsed 32910.9 s, timed_out false
- desc: "lead: Line-3 Stage-1 65.8M d768H12L5 B16 grad-accum2 cap1 FP16 3000st seed42 external-VRAM-1Hz"
- Shape: d768/H12/L5/ff3072, V16645, T1024, k_max8 — 65,795,328 LM params
- argv (verbatim from pool/done/562d5adb.json): `--lm-full-corpus-stage /home/carlid/dev/m5-rig/private/lead-line3-repartition-v1/pack --checkpoint-out .../line3-stage1-d768H12L5-ff3072-fp16-seed42-3000st.bin --batch-size 16 --seq-len 1024 --d-model 768 --n-heads 12 --n-layers 5 --d-ff 3072 --lr 3e-4 --seed 42 --max-steps 3000 --compute-dtype fp16 --time-budget 36540 --exec-timeout 38640 --train-args '--lm-mode 1 --lm-allow-zero-predicted 1 --lm-head-tiled 1 --attn-softmax-par 1 --embed-bwd-csr 1 --grad-accum 2 --grad-accum-cap 1 --muon-lr 0.00125 --eval-every 500 --eval-batches 100'`
- Capacity semantics verified in src/train.cpp @ 18b9d7f (read-only, protected worktree): `--grad-accum-cap 1` + `--grad-accum 2` + ab-mode 0 → **capacity mode**: `init_batch = micro_B = 16/2 = 8` (train.cpp:1205-1213); final eval `eval_B = B/N = 8` capacity-capped (train.cpp:1593-1601, lead review 63bcb011 blocker-1 fix); periodic eval-every is log-only. **All model calls ran at B=8 buffer sizing; buffers never regrew.**
- Data: full Line-3 corpus pack `lead-line3-repartition-v1/pack`, manifest_sha256 `018b8918…`, markers_verified=12, LM_FULL_CORPUS_STAGE_OK

## 2. External measurement (the high-water)

- `EXTERNAL_VRAM_BEGIN interval_sec=1.000 reserve_mib=2048.000`; **31,677 samples** over the full run
- `EXTERNAL_VRAM_END … during=31675 max_used_mib=6271.000 total_mib=15360.0 failed=0`
- Trainer-reported `peak_vram_mb: 6270.9` (job metrics) — consistent with the external max
- Headroom actually observed at this shape: 15360 − 6271 = 9089 MiB to device total; 13312 − 6271 = 7041 MiB to the 2048-reserve cap

## 3. Identity and quality anchors (same run)

- Checkpoint: 263,181,404 bytes = 92-byte header + 4 × 65,795,328 — **exact param-count confirmation** of the shape identity; sha256 `48d9e76417f6ad0c1545cbf2f21ba2756ae0bc740f7ae4d589f296e9a0fc111d`, local/remote match VERIFY OK, retained at `private/lead-line3-full-18b9d7f-output/line3-stage1-d768H12L5-ff3072-fp16-seed42-3000st.bin` (mode 0600)
- `val_lm_nll: 4.705142` (final eval, 800 val examples, eval_batch=8 [capacity-capped], corpus token-weighted)
- `train_lm_nll: 5.112461` (final); step-3000 window train_lm_nll 4.501510
- Throughput: step 3000 at 32524.9 s → **mean 10.84 s/step** over 3000 steps (2 microbatches of 8 rows per step, grad_accum=2, micros_run=2, zero_pred_micros=0 throughout) — consistent with canary ba29ec76's 11.062 s/step at the same shape

## 4. Fold computation — residual at the anchor

| quantity | value | class |
|---|---|---|
| Code-derived FP32 inventory, d768/H12/L5/ff3072, B8/init8, T1024, V16645, k_max8, canary config (lm_mode1/tiled/csr) | **6150.0 MiB** | [code-derived] probe shape `dh64-d768H12L5`, `capacity-output-100m.json` sha d0614a61 |
| Measured external high-water (562d5adb, B8-capacity, FP16 compute, full duration) | **6271.0 MiB** | [measured] |
| **Residual (measured − code-derived)** | **121.0 MiB** | [derived from both] |
| Prior anchor residual (b67d768b: d512/H16/L4/ff2048, B16, FP16, 50st, synthetic pack) | 114.6 MiB | [derived] probe canary_calibration |

Two independent anchors now: **114.6 MiB** (31.5M params, B16, 50 steps, synthetic pack) and **121.0 MiB** (65.8M params, B8-capacity, 3000 steps, full corpus) — stable within 6.4 MiB across shape, batch capacity, duration, and data. Residual covers CUDA context + allocator granularity/fragmentation + role tables + sampling granularity. **Only two points: shape-independence is NOT proven.** Both anchors are FP16-compute vs the FP32-storage inventory basis; the small, consistent residuals support (but do not prove) that compute dtype does not materially change buffer storage.

## 5. Folded estimates for the preregistered 100M+ shapes

est_peak = code-derived total + residual. Headroom vs cap = 15360 − 2048 (explicit reserve, same reserve the external sampler used) = 13312 MiB. **ESTIMATES, not measurements; the parked canary exists to measure the canary shape. Negative headroom = estimate exceeds the reserve cap.**

| shape | B/init | code-derived MiB | est +114.6 | est +121.0 | headroom to 13312 (at +121.0) |
|---|---|---|---|---|---|
| d1024/H8/L6/ff4096 **(parked canary)** | 8/8 | 8256.5 | 8371.1 | **8377.5** | **+4934.5** |
| d1024/H16/L6/ff4096 | 8/8 | 9280.5 | 9395.1 | 9401.5 | +3910.5 |
| d896/H7/L6/ff4096 | 8/8 | 7524.6 | 7639.2 | 7645.6 | +5666.4 |
| d1024/H8/L6/ff4096 | 16/16 (plain, reference) | 14568.0 | 14682.6 | 14689.0 | **−1377.0 (over cap)** |
| d896/H7/L6/ff4096 | 16/16 (plain, reference) | 13367.5 | 13482.1 | 13488.5 | **−176.5 (over cap)** |
| d1024/H16/L6/ff4096 | 16/16 (plain, reference) | 16616.0 | 16730.6 | 16737.0 | −3425.0 (over cap) |

Reading (estimates only): at B8 capacity all three preregistered shapes estimate under the 2048-reserve cap with 3.8-5.7 GiB headroom; at plain full B16 the d1024 shapes estimate over the cap. The B8-capacity path (plain B8 as in the parked canary, or grad-accum cap mode as in 562d5adb) is the viable capacity basis by this estimate — device measurement remains required.

## 6. Throughput fold (context only, not a time estimate)

- Measured: 10.84 s/step mean at 65.8M, FP16, B8-microbatch ×2 (grad-accum 2), full corpus, 3000 steps (562d5adb); 11.062 s/step at the same shape in canary ba29ec76
- 100M+ throughput: **UNKNOWN** (device gate). Context factors only: FP32-vs-FP16 paired ratio 0.721 (job 1c49e41a, 65.8M-class shape); NS FLOPs/step scale 7.20e11 → 2.13e12 (65.8M → 122.3M class, code-derived, B-independent). No step-time estimate is made for the canary shape.

## 7. Canary card impact

- The parked canary argv (sha 5cc805f8…; d1024/H8/L6/ff4096, B8/init-batch 8, T1024, seed 42, FP32, matmul-rb 0, plain B8 — no grad-accum) is **UNCHANGED**. Its buffer-sizing basis (plain B8) matches the inventory basis directly; the 562d5adb anchor reaches the same B8 buffer sizing via grad-accum cap mode — the residual transfers at the buffer-sizing level, with compute dtype (FP16 anchor vs FP32 canary) as a stated assumption.
- If lead later wants a grad-accum-cap variant of the 100M canary (B16 total rows/step at B8 buffer sizing, like 562d5adb), that is a separate argv decision requiring its own preflight.
- All 7 unresolved device gates from the canary card remain open; this addendum adds one measured anchor at 65.8M and closes none of them (the anchor is not at the canary shape).

## 8. Source records (read-only references)

- Canonical pool record: `/home/carlid/dev/m5-flash-decision/pool/done/562d5adb.json`
- Run log (external VRAM samples, metrics, checkpoint verify): `/home/carlid/dev/m5-flash-decision/pool/logs/562d5adb.log`
- Capacity-mode semantics: `src/train.cpp` @ `18b9d7fa673098456f60c73692ab8b428133b1ab` lines 1195-1213 (init_batch=micro_B), 1593-1601 (eval capacity cap) — read in protected worktree `wt/lead-fullcorpus-vram-6ca5e28`, not modified
- Code-derived inventory basis: `private/pod-scaling-ladder-evidence/headroom-100m/capacity-output-100m.json` sha `d0614a6135a8ebc9117ed179990b0e6f0bf6511a2471e862509822312246ee1e`
