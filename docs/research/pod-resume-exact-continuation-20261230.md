# Exact multi-session LM continuation (pod-resume, 2026-12-30)

Base HEAD: `8d0440a`. Branch: `rig/pod-resume`. CPU-only design + CPU
proof; no GPU/pool/Modal submit, no rig/main merge.

## Problem

At `8d0440a` the only continuation mechanism is `--init-from`, which loads
**weights only** through the M5CKPT1 identity-checked path
(`CudaModel::load` -> `decode_checkpoint`). The optimizer (AdamW m/v + the
`adam_step` bias-correction counter, Muon momentum) starts fresh, the
data-draw RNG restarts from `seed+1`, and the LR schedule restarts at step
0. A multi-session run therefore does **not** continue the original
trajectory — it warm-starts a different one.

## State inventory (everything that influences train/step outputs)

| State | Where | Notes |
| --- | --- | --- |
| params, m, v, adam_step | `CudaModel` (`src/model.cu`) | Full trainer state; identical set to `ab_snapshot_state`/`ab_restore_state`. m holds Muon momentum for Muon params and AdamW first moment elsewhere. |
| step_idx | driver loop (`src/train.cpp`) | LR schedule position (`scheduled_lr` is a pure function of step_idx, `src/lr_schedule.h`) and eval cadence. |
| rng.state | driver loop | Data-draw RNG (xorshift64*, single uint64, `src/common.h`). Row order is fully determined by this stream (B draws/step incumbent; micro_B x grad_accum per window). |
| total_predicted, total_loss_sum, zero_position_draws, zero_position_rows_train | driver loop | Cumulative counters printed at run end. |

There is **no other state**: no dropout and no in-model RNG during training
(deterministic given the trainer state + batch), `d_grads_` is zeroed before
every backward, forward/backward scratch is overwritten within each step.
Optimizer hyperparameters (beta1=0.9, beta2=0.95, eps=1e-8, wd=0.1,
muon_momentum=0.95) are binary constants in `src/model.cu` — bound by the
same-binary assumption, exactly like the M5CKPT1 checkpoint format (which
also does not bind the binary).

## Design

New opt-in flags (LM mode only, default off = incumbent byte-identical):

- `--resume-from PATH` — restore the full trainer + loop state from an
  M5RSM1 resume file and continue the loop from the saved step.
- `--resume-state-out PATH` — save the state at optimizer-step boundaries.
- `--resume-every N` — periodic save cadence (requires `--resume-state-out`).

Fail-closed rejections (parse time): any `--resume-*` with `--lm-mode 0`;
`--resume-from` with `--init-from` (weights-only warm start is a different
operation), with `--ab-mode` (the AB block loop has its own state
discipline), or with `--lm-sanity-probe` (probe requires fresh init);
`--resume-every` without `--resume-state-out`.

### M5RSM1 file format (`src/resume_state.h`)

All integers little-endian; floats raw LE f32 (same convention as the
M5CKPT1 payload):

```
magic[8]        'M','5','R','S','M','1',0,0
version u32     = 1
model_id[64]    lowercase hex = checkpoint_identity_sha256(model ctx)
                (role_image_sha256 + vocab_sha256, the M5CKPT1 binding)
num_params u64
config_id[64]   lowercase hex = SHA-256 of the canonical run-config string
step_idx i64    (>= 0; <= max_steps when max_steps > 0)
rng_state u64   (!= 0; xorshift64* never reaches 0 from a nonzero state)
adam_step i64   (0..INT32_MAX)
total_predicted i64 (>= 0)
total_loss_sum  f64 bit pattern (finite)
zero_draws i64  (>= 0)
zero_rows i64   (>= 0)
payload_bytes u64 (= 3 * num_params * 4)
params f32[num_params] | m f32[num_params] | v f32[num_params]
trailer[64]     lowercase hex SHA-256 over all preceding bytes
```

Decode is fail-closed: exact-size check (no truncation, no trailing bytes),
magic, version, model identity + num_params, run-config fingerprint,
semantic range checks, and the integrity trailer must all pass or decode
throws. Semantic checks fire even on files with a valid recomputed trailer
(proven in the CPU suite with patched + rehashed files).

### Run-config binding (config_id)

Bound (numerics-relevant): model layout dims (d_model/n_heads/n_layers/d_ff
— bound explicitly because equal num_params with different dims would
reinterpret the flat trainer-state arrays), seed, batch_size, effective T,
grad_accum, grad_accum_cap, max_steps, lr/lr_final/muon_lr/muon_lr_final/
lr_warmup, lm_allow_zero_predicted, compute_dtype, matmul_rb, lm_head_tiled,
attn_softmax_par, embed_bwd_csr, training-data identity (content SHA-256 of
the train tokens/lens the loop consumes + num_examples + max_seq_len), LM
meta fields, vocab_sha256, role_image_sha256.

Deliberately NOT bound (documented): time_budget_sec (per-session wall
clock; the loop-exit save captures whatever step boundary the session
reached), eval_every_steps/eval_batches (print/eval cadence only), output
paths, init_batch (device capacity only; ensure_capacity reallocation has
no numeric effect).

### Save-point discipline

Saves happen **only at optimizer-step boundaries** — a grad-accum window is
atomic, mid-window state is never saved. Production saves:

1. Periodically at the top of a loop iteration when `--resume-every N`
   divides step_idx. The top-of-iteration state is exactly the post-step-k
   state (config.muon_lr is recomputed from step_idx each iteration;
   d_grads_ is not part of the state).
2. Unconditionally at loop exit, before the final eval (so the resume point
   survives an eval failure), deduplicated against a periodic save of the
   same step.

Writes are atomic (tmp file + rename) so a killed session never leaves a
partial resume file. Cost note: each save copies 3 x num_params floats
device-to-host; choose `--resume-every` accordingly for large models.

### Restore

`model->init(cfg, seed)` runs first (allocation + config), then
`import_trainer_state` overwrites params/m/v/adam_step completely (the
random init is fully replaced), then `rng.state`, `step_idx`, and the
cumulative counters are restored. Markers printed: `resume_from`,
`resume_step`, `resume_adam_step`, `resume_config_sha256`.

New Model virtuals `export_trainer_state` / `import_trainer_state`
(`src/model.h`, CudaModel overrides in `src/model.cu`) expose the same
trainer-state set as `ab_snapshot_state`/`ab_restore_state` for file I/O;
defaults throw (fail closed, source-compatible). The ab_* paths are
untouched.

## Multi-session protocol

All sessions share one argv for every bound field — including `max_steps`
(the TOTAL step plan; the LR schedule shape must stay identical across
sessions). Only per-session wall clock (`--time-budget`) and output paths
may differ.

```
session 1: --max-steps 2200 --resume-state-out rs1.bin --resume-every 500 ...
session 2: --max-steps 2200 --resume-from rs1.bin --resume-state-out rs2.bin ...
session 3: --max-steps 2200 --resume-from rs2.bin ...
```

A session that ends on the time budget saves its loop-exit state, so the
next session continues from the exact step boundary reached. A session
killed between periodic saves recovers from the last periodic save.

## Equivalence argument

Training is a deterministic function of (trainer state, loop state, batch)
and the batch is a deterministic function of (rng.state, dataset). The
resume file captures the complete (trainer state, loop state) at a step
boundary and decode fail-closed-binds the dataset + every numerics-relevant
config field, so a restored session computes bit-identical subsequent
steps to an uninterrupted run on the same binary + device. Device-level
nondeterminism (atomics, clock-dependent behavior) is out of scope — the
incumbent gradient writers are single-writer fixed-order, and the
equivalence claim is same-binary + same-device, matching the repo's
existing bit-identity gates.

## CPU proof (`tools/resume_state_cpu_test.cpp`)

Host-only suite exercising the EXACT shared production code
(`src/resume_state.h`, `Rng`, `scheduled_lr`, `grad_accum::WindowOutcome`)
with a deterministic mock trainer whose state contract mirrors CudaModel
and whose `step()` mirrors the production `adamw_kernel` math
operation-for-operation:

1. Format round-trip bit-exact (memory + disk + atomic save, no tmp left).
2. Fail-closed matrix: magic/version/truncation/trailing/corruption/
   identity/num_params/config-field-flips (35 bound fields, each sensitive)
   + semantic violations in valid-trailer files + encode-side validation.
3. Exact multi-session equivalence: uninterrupted N steps vs the same N
   steps split across 3-4 sessions with on-disk save/restore — final
   params/m/v bit-exact (memcmp), adam_step/step_idx/rng_state/counters
   identical, full per-step trace (drawn rows, scheduled lr, loss,
   predicted) identical. Scenarios: incumbent mixed data (splits mid-warmup
   and in the cosine region), all-len-1 data (every step a zero-position
   no-op), grad-accum windows in both capacity and non-capacity mode.
4. Every periodic save point is a valid exact resume point (restore from
   each cadence file, run to the end, bit-exact + trace-tail identical).
5. Import/export contract: bit-exact restore into a fresh model instance;
   fail-closed on size mismatch / negative adam_step.

Negative controls (patched copies, not committed): breaking the rng.state
restore -> 82 failures; zeroing adam_step on import -> 68 failures;
disabling the integrity trailer check -> corruption tests fail. The suite
has teeth.

Build/run:

```
g++ -O2 -std=c++17 -I . -I src tools/resume_state_cpu_test.cpp -o /tmp/resume_state_test
/tmp/resume_state_test   # exit 0 = PASS
```

## Regression status vs pristine 8d0440a

- New suite: ALL PASS.
- Existing host suites (grad_accum, ab_packet, lm_zero_predicted, lm_entry,
  causal_mask CPU tests; test_init_batch, test_gem4_readout,
  test_kmax16_train_path, test_colab_*): PASS.
- `test_active_path.py` and `test_fp16_sm75.py` fail with IDENTICAL failure
  sets on pristine 8d0440a (pre-existing: modal SEND_FILES lacks
  `src/grad_accum.h`/`src/lr_schedule.h`; legacy-scanner `eval_batch`
  findings; fp16 source-isolation counts). Not introduced by this change.
  `src/resume_state.h` was added to both colab FILE_PATHS and modal
  SEND_FILES so this branch introduces no new packaging gap.
- `src/train.cpp` passes `g++ -fsyntax-only` and the
  `test_train_parse_args_behavioral` harness compile.

## Limitations / non-goals

- Same-binary assumption for optimizer constants (same as M5CKPT1).
- Same-device assumption for bit-identity (same as existing bit gates).
- Decision path (`--lm-mode 0`) is explicitly not covered (fail-closed
  rejection), matching the grad-accum assignment scope pattern.
- Divergence detection (NaN weights) is out of scope; the integrity trailer
  guarantees the file is exactly what was saved, not that the run was healthy.
