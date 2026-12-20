# Interface changes (Jev pivot) — impl-model worktree

Coordination log per docs/implementation-spec.md section 6. The authoritative
cross-worktree log lives in the impl-train worktree (IC-1..IC-4); this file
records the impl-model side: what src/model.cu implements, implementation
choices within the spec's latitude, and verification status.

## Implemented against IC-1 (model.h v2, MODEL_INTERFACE_JEV_V2)

`src/model.cu` is written against the v2 interface exactly as specified in the
impl-train worktree's docs/interface-changes.md (IC-1, manager-approved):
`ModelConfig.{k_max, pad_id, decide_id, brier_aux}`,
`BatchResult.{nll, brier, num_examples}`,
`train_batch(uint16 tokens, lens, ks, targets, B, T)`,
`eval_probs(tokens, lens, ks, B, T, out_probs)` (synchronizes before
returning), `zero_grad`, `step(lr)`, `save`/`load`.

The file guards on the macro and fails with a clear `#error` pointing at IC-1
if built against the v1 model.h, so a pre-integration build fails loudly
instead of silently misbehaving.

**No IC-4+ additions are required** — the v2 interface expresses everything
the implementation needs. Notes below are implementation choices within the
spec's latitude, recorded for visibility (not interface changes).

## Implementation notes (spec section 2 latitude)

1. **Alternating attention phase**: full bidirectional attention on layers
   with `l % 3 == 2` (0-indexed; the 3rd, 6th, 9th, ... layer 1-indexed);
   all other layers use sliding-window attention with `|t1 - t2| <= 128`
   (inclusive). Both choices are one-line changes (`layer_window()` /
   `SLIDING_WINDOW`) if a different phase or window convention is wanted.
2. **RoPE**: base 10000, standard pair formulation — pair (2j, 2j+1),
   theta_j = 10000^(-2j/dh), angle = position * theta_j, position = token
   index. Applied in-place to q/k after projection; backward applies the
   inverse rotation (sign = -1) to d_q/d_k. Requires even head dim
   (validated in init with a descriptive error).
3. **Readout head in the AdamW group** (token embedding, RMSNorm weights,
   head), mirroring how the v1 lm_head was treated; Muon stays on the
   q/k/v/out/gate/up/down matrices with the gridworld constants
   (muon_lr 0.0025, momentum 0.95, decoupled wd 0.5, 5 NS quintic steps;
   AdamW betas 0.9/0.95, eps 1e-8, wd 0.1, lr from step(lr)). Moving the
   head to Muon is a small localized experiment for the research loop.
4. **Missing [DECIDE] fallback**: if the DECIDE token is not found within
   [0, lens[b]) (e.g. `--seq-len` truncation), the readout falls back to the
   last valid position and a one-time stderr warning is printed. Deterministic.
5. **num_params** is computed inside init() per the v2 model.h note
   (tok_emb [V,d] + encoder layers + ln_final [d] + head [d,k_max]);
   `ModelConfig::num_params()` still contains the v1 formula and is unused.
6. **cfg.pad_id is unused by model.cu**: masking is lens-based; embedding
   output is zeroed for t >= lens[b] regardless of the pad token value, and
   eval_probs writes exactly 0 for k >= K. Padding-value invariance was
   verified explicitly (randomizing tokens beyond lens leaves probs
   bit-identical).
7. **BatchResult v1 fields** (loss_all/loss_action/accuracy/...) are left
   zero; train.cpp v2 reads only nll/brier/num_examples.
8. **Input validation**: train_batch/eval_probs validate lens in [1,T],
   ks in [1,k_max], and token ids < vocab_size on the host (O(B*T) scan) and
   exit(1) with a descriptive message on violation — protects the embedding
   gather from out-of-range ids.
9. **Capacity**: buffers are sized for batch 32 x max_seq_len at init and
   grow on demand, so eval_probs works with any batch <= training batch,
   including batch=1 (latency benchmark) and a short final eval batch.
   Validated limits (descriptive errors): even head dim, d_model <= 4096
   (shared-memory kernel limit), max_seq_len <= 65535,
   batch * n_heads <= 65535 (gridDim.z).
10. **Determinism design** (spec sections 2/4): zero atomicAdd in the entire
    file. Parameter gradients use single-writer-per-element accumulating
    kernels (+= by the owning thread; also supports gradient accumulation
    across train_batch calls between zero_grad). RMSNorm weight gradients
    use a two-stage reduction (per-block partials over 8-row chunks +
    fixed-order single-block cross-chunk reduce). Attention backward
    restructured into single-writer kernels (d_probs / softmax-backward /
    d_q / d_k / d_v), relying on the invariant that probs are exactly 0 at
    masked/padding positions so no mask logic is needed downstream.
    Embedding backward is a fixed-order scatter (thread per (token, dim)
    looping positions in order). Per-example loss/metric values go to
    per-example device slots and are summed on the host in fixed order
    (double accumulation). Attention probs are recomputed in backward with
    the same kernels/inputs as forward (bit-identical), which also avoids
    storing per-layer [B*H*T*T] prob matrices.
11. **Known performance note**: embedding backward is O(V * B*T * d)
    (single-writer deterministic scatter). Fine for the template-scale
    word-level vocabularies this task uses; if vocab grows into the tens of
    thousands, revisit (e.g. compact two-stage scatter by token).
12. **model_cpu.cpp / infer.cpp**: per the manager's decision they are
    excluded from the Jev build at integration; no effort spent on them.
    No CPU reference path was added inside model.cu — verification used the
    spec-section-6 alternative (independent python reference), see below.

## Verification performed (local, no GPU)

1. **Math reference + finite differences** (python/numpy, float64):
   independent implementation of the full architecture (bidirectional
   windowed attention, RoPE, masked head softmax, soft-CE + brier_aux loss)
   with analytic backward; central finite-difference check over all
   parameter gradients across 5 configurations (brier_aux on/off, missing
   DECIDE fallback, window >= T, L=6 with two full-attention layers,
   d=8/H=2). Max mixed abs/rel error 1.1e-5 (finite-difference noise floor).
2. **Kernel-faithful float32 simulation**: every CUDA kernel mirrored in
   python with identical indexing and accumulation order (including the
   256-thread tree reductions, TILE=16 matmul tiling, two-stage dw
   reduction); full forward+backward driven through the same launch
   sequence as the host code. All outputs and all parameter gradients match
   the float64 reference (float32 tolerance); bit-identical reruns;
   padding invariance exact; window=0 gives identity attention
   (probs one-hot, attn_out == v); two-stage dw matches direct summation.
3. **CUDA compile validation** (clang 22 CUDA frontend + pip CUDA headers,
   no GPU needed):
   - `clang++ -x cuda -fsyntax-only` against the staged v2 model.h/common.h:
     clean (only idiomatic sign-compare/unused-param warnings, same as v1).
   - `#error` guard verified to fire with the IC-1 pointer against v1 headers.
   - Device codegen: all 35 kernels compile to PTX (`--cuda-device-only -S`).
   - Host-only compile of model.cu + g++ compile of impl-train's actual
     train.cpp + **full link with libcudart succeeds** — the v2 interface is
     binary-compatible between impl-train's train.cpp and this model.cu.
4. **Line-by-line review** of the highest-risk kernels (rope,
   attn_dv/dk/dq, head forward/backward, embed backward, rmsnorm two-stage)
   against the validated simulation; all launch-grid conventions
   (m/n/k vs blockIdx.x/y for the three matmul kernels) re-derived.

## Remaining risks (for the pool/GPU verification)

- Bit-identical repeated runs on GPU still need the spec-section-4 check
  (`--max-steps` fixed, two runs same seed -> identical val_nll); the design
  is deterministic by construction (fixed-order reductions everywhere, no
  atomics) but this has not been executed on hardware.
- `--use_fast_math` (CMake) makes transcendentals approximate but still
  deterministic run-to-run on the same GPU.
- First pool run should watch peak_vram_mb: activation buffers are sized for
  batch 32 x 256 by default (~0.5-1 GB reserved depending on d/ff/L); grows
  if larger batches are requested.
