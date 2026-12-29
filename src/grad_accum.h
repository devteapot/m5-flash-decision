#pragma once
// grad_accum.h — production gradient-accumulation window logic, shared
// header-only between the GPU train binary (src/train.cpp) and the host
// proof suite (tools/grad_accum_cpu_test.cpp) so the host proof exercises
// the EXACT validation, scaling derivation, and window-accounting code that
// runs in production — not a mirror or simulation.
//
// Method (lead assignment private/lead-production-code-b42758c
// PRODUCTION-CODE-BRIEF.md Track A): opt-in --grad-accum N (default 1 =
// incumbent byte-identical). When N > 1, each optimizer step is a WINDOW of
// N microbatches. Every parameter-gradient writer in src/model.cu already
// accumulates into d_grads_ with += semantics (matmul_backward_b_accum_kernel,
// rmsnorm_dw_reduce_kernel, ssm_ad_reduce_kernel, embed_backward_kernel,
// embed_backward_csr_kernel, lm_dw_chunk_kernel, lm_dw_matmul_kernel,
// head_backward_dw_kernel, option_pool_backward_dw_kernel — all single-writer
// per element, deterministic fixed order, no atomicAdd), so repeated
// train_lm_batch calls between zero_grad() calls accumulate correctly.
//
// Scaling derivation (the critical correctness property): the incumbent
// train_lm_batch folds inv_m = 1/P into the softmax gradient g at formation
// (g_v = (expf(logits_v - lse) - (v==label)) * inv_m), so each microbatch's
// gradients are scaled by 1/P_i where P_i is THAT microbatch's predicted
// count. Naive accumulation of N microbatches therefore yields
// sum_i (raw_grad_i / P_i), which is NOT the token-weighted full-batch
// gradient (sum_i raw_grad_i) / (sum_i P_i) when P_i differ across
// microbatches. The production accum path therefore:
//   1. Runs each microbatch through train_lm_batch_accum, which passes
//      inv_m = 1.0f to backward() — raw, unscaled gradient sums accumulate
//      into d_grads_ across the window.
//   2. After all N microbatches, calls scale_grads(1.0 / P_total) where
//      P_total = sum of per-microbatch predicted counts, then step(lr).
// This yields exactly (sum_i raw_grad_i) / P_total — the same token-weighted
// mean the incumbent computes within a single batch. Unequal P_i across
// microbatches are handled correctly by construction; a naive per-microbatch
// 1/N scale would be WRONG and is explicitly not used.
//
// RNG draw order: each microbatch draws B row indices sequentially from the
// same Rng stream, exactly as the incumbent single-batch loop does. A window
// of N microbatches consumes N*B consecutive draws in the same order as N
// incumbent steps would — no reordering, resampling, or dropping.
//
// Step accounting: step_idx advances ONCE per window (optimizer step), not
// per microbatch. The cosine scheduled_lr is evaluated at the window's
// step_idx, matching the incumbent's per-optimizer-step schedule semantics.
// eval_every_steps and val_every_steps likewise trigger on window boundaries.
//
// Zero-predicted handling: with --lm-allow-zero-predicted 1, a microbatch
// whose rows all have len < 2 returns P=0 (RNG draw consumed, no
// forward/backward). It contributes zero to both the loss numerator and the
// predicted denominator. If ALL microbatches in a window return P=0, the
// window is a counted no-op: step_idx advances, the optimizer step is
// skipped, and a prominent marker is logged — identical semantics to the
// incumbent zero-position draw, just at window granularity.
//
// Fail-closed rejections (validated in train.cpp parse_args):
//   - --grad-accum N < 1
//   - --grad-accum N > 1 with --lm-mode 0 (decision path not covered)
//   - --grad-accum N > 1 with --ab-mode 1 or 2 (ABAB block loop has its own
//     step structure; mixing accumulation windows with arm toggles would
//     make the matched-control pair semantics ambiguous)
//   - --grad-accum N > 1 with --lm-sanity-probe (probe semantics assume
//     one optimizer step per draw)
//
// Default --grad-accum 1 is byte-identical to the incumbent: the train loop
// takes the exact same code path, same RNG draws, same scheduled_lr calls,
// same zero_grad/train_lm_batch/step sequence.

#include <cstdint>

namespace grad_accum {

// Validate a --grad-accum value. Returns nullptr on success, or a static
// error message on failure (fail-closed).
inline const char* validate(int n) {
    if (n < 1) return "--grad-accum must be >= 1";
    return nullptr;
}

// Derive the post-window gradient scale factor.
// Each microbatch ran with inv_m=1.0 (raw gradient sums accumulated into
// d_grads_). The token-weighted mean requires dividing by the TOTAL
// predicted count across the window — NOT a naive 1/N per-microbatch scale
// and NOT a mean of per-microbatch means.
// Returns 0.0f when total_predicted <= 0; the caller must treat a zero
// scale as "skip the optimizer step" (fail-closed: never step on zero
// gradients disguised as a valid update).
inline float window_scale(long long total_predicted) {
    if (total_predicted <= 0) return 0.0f;
    return 1.0f / static_cast<float>(total_predicted);
}

// Outcome of one accumulation window, mirroring the driver-side accounting
// in src/train.cpp. All fields are host-computable from per-microbatch
// LmBatchResult values; the host test exercises the same accumulation.
struct WindowOutcome {
    double loss_sum = 0.0;          // sum of per-microbatch raw CE loss sums
    long long predicted = 0;         // sum of per-microbatch predicted counts
    int microbatches_run = 0;        // microbatches that ran forward/backward
    int zero_pred_microbatches = 0;  // microbatches with P=0 (opt-in only)
    bool optimizer_skipped = false;  // true when predicted == 0 for the window

    // Fold one microbatch result into the window. A zero-predicted
    // microbatch contributes zero to both loss_sum and predicted (its RNG
    // draw was already consumed by the caller before the model call).
    void fold(double micro_loss_sum, long long micro_predicted) {
        loss_sum += micro_loss_sum;
        predicted += micro_predicted;
        if (micro_predicted > 0) {
            microbatches_run++;
        } else {
            zero_pred_microbatches++;
        }
    }

    // Finalize the window: derive the scale and whether the optimizer runs.
    // Returns the scale factor to pass to scale_grads (0.0 = skip step).
    float finalize() {
        const float scale = window_scale(predicted);
        optimizer_skipped = (scale == 0.0f);
        return scale;
    }
};

}  // namespace grad_accum
