# DO-NOT-SUBMIT 100M AB packet — ab_mode4 matmul-rb A/B at d1024/H8/L6/ff4096 (RB port onto 48d3308)

Authority: lead message 2026-12-30 ("CPU next: port RB df53c19 onto 48d3308, fresh branch+host suites+DO-NOT-SUBMIT 100M packet. Eval priority; NO GPU/merge until lead replay" + prospective rule "No-save AB argv must omit --checkpoint-out prospectively" + "RB 1.636x is not promotion").
CPU-only. NO GPU, NO submit, NO merge, NO queue change. This packet is DO-NOT-SUBMIT pending a separate exact lead GO and lead replay of this branch.

## 1. Port identity

- Branch `rig/pod-scaling-ladder-rb100m`, worktree `wt/pod-scaling-ladder-rb100m` (fresh)
- Base `48d3308ee49cc7549de2f0cb48a0f152ece31c8e` (phaseB head: 2ce311a RB kernels + four-buffer teardown fix + Phase B tests/cards)
- Cherry-picked the three ns-ab code commits: `52be83f` (ab_mode 4 + host tests) → `f50b30c` (live-read dispatch fix) → `df53c19` (AB4_MATMUL_RB marker), landing as `52e380f` → `68300b2` → `264498f` (clean, no conflicts)
- **Port verification**: `git diff df53c19..HEAD -- src/` shows EXACTLY the four-buffer teardown fix and nothing else — the ported tree is df53c19 code + teardown fix. Teardown coverage on the ported tree: 102/102 zero missing (`teardown_coverage_check.py`)
- ab_mode 4 present (train.cpp:344/857/1031); AB4 marker present; live-read dispatch present

## 2. Host suites on the ported branch (all PASS)

| suite | result |
|---|---|
| test_lm_driver.py | OK |
| test_capacity_layout.py | OK |
| test_phaseB_100m.py (shape/dispatch/FLOP driver) | OK (474/474 underlying) |
| test_lm_bridge.py / test_lm_layout.py / test_init_batch.py | OK / OK / OK (1 pre-existing skip) |
| teardown_coverage_check.py | 102/102 zero missing |
| grad_accum_cpu_test.cpp | 65 checks ALL PASS |
| grad_accum_ab_integration_test.cpp | 71 checks ALL PASS |
| ab_packet_cpu_test.cpp | PASS failures=0 |
| fix4_abmode4_test.cpp | 21 checks, 0 failures, VERDICT PASS |
| fix4_liveread_test.cpp | 17 checks, 0 failures, VERDICT PASS |
| fix4_ns_shape_test.cpp | 25 checks, 0 failures, VERDICT PASS |
| ab3_compare.py --self-test | 41 passed, 0 failed |
| pod_fix4_device_rb_kernel_host_test.cpp (Phase B extended mirror) | see §7 (rig-bg) |

## 3. Packet argv (DO-NOT-SUBMIT) — no-save AB argv per prospective rule

Standalone pinned file: `tools/ab4-100m-packet-extra-DONOTSUBMIT.txt` (one line = the extra string below).

```
--lm-full-corpus-stage /home/carlid/dev/m5-rig/private/lead-line3-repartition-v1/pack --batch-size 8 --seq-len 1024 --d-model 1024 --n-heads 8 --n-layers 6 --d-ff 4096 --lr 3e-4 --seed 42 --compute-dtype fp32 --time-budget 7200 --exec-timeout 9000 --train-args '--lm-mode 1 --lm-allow-zero-predicted 1 --init-batch 8 --muon-lr 0.00125 --ab-mode 4 --ab-blocks 3 --ab-warmup 5 --ab-measured 20'
```

Design decisions (all explicit):
- **Omits `--checkpoint-out`** per lead's prospective rule for no-save AB argvs (ab-mode 4 §8 scope skips final eval + checkpoint save; 271200fb's wrapper local_exit=1 was caused by requesting it). Runner handles the not-requested path (colab_run.py:245); train.cpp defaults output_path="checkpoint.bin" but §8 scope skips the save. Expected wrapper behavior at GO: no CHECKPOINT_REMOTE_ERROR, remote exit 0 → local exit 0 — **to be confirmed at GO, not verified here**.
- **`--init-batch 8` explicit** (never rely on the default 32 — the 3511982e OOM cause); init 8 = batch-size 8 → no ensure_capacity regrow
- Flag set mirrors the validated 271200fb run exactly (defaults for lm_head_tiled/attn_softmax_par/embed_bwd_csr = 0/0/0 per model.h) — only shape and batch changed, keeping A/B results comparable to the 65.8M measurement
- ab-mode 4 constraints verified at the ported head: lm-mode 1 ✓, ab-blocks 3 ≥ 3 ✓, ab-warmup 5 ≥ 0 ✓, ab-measured 20 ≥ 1 ✓, no lm-sanity-probe ✓, no max-steps ✓, constant LR ✓, compute-dtype fp32 ✓
- Block plan identical to 271200fb: 3 pairs × 2 arms × (5 warmup + 20 measured) = 150 steps; closeout gates G0–G4 unchanged
- Caps PROPOSED (lead sets final at GO): pool 10800 / train 7200 / exec 9000. Context: 271200fb took 3328.6 s elapsed at 65.8M B16 FP32 (arm A ~25.2 s/step, arm B ~15.4 s/step); 100M B8 step time UNKNOWN (device gate) — NS FLOPs/step scale 2.95x (7.20e11 → 2.13e12), activation rows halved (B8 vs B16)
- Host-side AB snapshot buffers: 3 × P floats host RAM ≈ 1.47 GB at 122.3M params (device VRAM unaffected; arms toggle only config.matmul_rb)

## 4. Inventory (code-derived; estimates labeled, NOT fit claims)

Shape d1024/H8/L6/ff4096 (122,332,160 LM params), B8/init8, T1024, V16645, k_max8, FP32, default flags (tiled=0/csr=0, mirroring 271200fb):

| basis | total MiB | four score arrays | signed-int/grid |
|---|---|---|---|
| default flags (packet basis) | **8240.2** | 1024.0 | PASS / PASS |
| tiled+csr (probe-pinned cross-check) | 8256.5 | 1024.0 | PASS / PASS |

Calculator cross-check: the tiled+csr basis reproduces the probe-pinned 8256.5 exactly (capacity-output-100m.json sha d0614a61), validating the default-basis computation. Breakdown (default basis, MiB): params+grads+optimizer 1866.6, muon_ns 60.0, fwd_act 1376.0, bwd_act 1476.0, ssm_scratch 195.1, ssm_h_saved 192.0, saved_per_layer 3072.0, head_pool_inputs 0.4, lm_path 2.1.

Residual-folded estimates (three measured anchors: 104.6 @271200fb B16-plain, 114.6 @b67d768b, 121.0 @562d5adb):
- default basis: est **8344.8–8361.2 MiB** → headroom to 13312 reserve cap **+4950.8…+4967.2**, to 15360 total **+6998.8…+7015.2**
- tiled+csr basis (reference): est 8361.1–8377.5 → headroom to 13312 +4934.5…+4950.9

All estimates, not measurements; the packet run is the measurement. Both arms share one buffer set (arms toggle only config.matmul_rb live), so AB VRAM ≈ single-arm VRAM at B8.

## 5. Preflight

Canonical `rig-argv-preflight` at the clean ported-branch head with the packet extra extracted from the standalone file — result filed in evidence (see manifest). Preflight has no checkpoint-out requirement (verified in rig-argv-preflight source), so the no-save AB argv passes the argv gate; device behavior without --checkpoint-out remains a GO-time confirmation.

## 6. Holds

- DO-NOT-SUBMIT; no GPU, no Modal, no merge, no queue change; eval-seat GPU priority respected (this task used zero GPU resources)
- RB 1.636x (271200fb) is a measurement, not a promotion — this packet does not default matmul-rb to 1; ab-mode 4 toggles it per arm only
- 271200fb/3511982e: no retry; the wrapper-exit ISSUES item remains with lead for classification
- 100M capacity canary (phaseB branch, argv 5cc805f8) remains parked separately; this AB packet is additive, not a replacement
