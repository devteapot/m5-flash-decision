#pragma once
// lm_emit.h — R6 minimal per-position gold-logprob emission host helpers
// (pod-lmpath-kernel, lead GO private/lead-lmpath-eval-v1/KERNEL-SEAT-GO-20261228.md
// SHA e592029cb4f1d4803bf4137609312e2577231c06367eaf1aececf851f2d28be3, under
// PREREGISTRATION.md SHA e0197cd3bc83eb4481bf36230b459cd1ebdaf2025e709b347d722fc158dfcdba
// R6 and reviewer PACKET-REVIEW-VERDICT.md SHA ee10ce3bf094baaa5d171f372a7a58024e3900bd3f5b206204a0462c84706daf
// observations O1/O2).
//
// Scope (minimal, additive): the device path is UNCHANGED — emission reuses the
// existing eval_lm_nll / forward_lm_head_chunks / build_lm_positions path, whose
// lm_forward_chunk_kernel already writes the per-position cross-entropy
// d_lm_ce_[0..P) in ascending predicted-position order (chunk-sequential
// stream-ordered launches, no atomics). These host helpers only:
//   - convert the emitted fp32 CE values to gold log-probs lp = -CE in fixed
//     ascending order (fp32 negation is exact; NO new math),
//   - fail closed on non-finite emitted values and on device error flags
//     (the caller checks the flag; here the value-level gate),
//   - pin the deterministic fixed-order contract (strictly ascending position
//     list) and the flat b*T+t <-> (b,t) decoding,
//   - provide the O2 explicit no-UNK-gold assertion (per-arm label gate anchor:
//     unk_id comes from the arm pack meta; -1 = inert incumbent arm).
//
// O1 (intersection-row-mask assertion) is NOT expressible at this layer: the
// intersection mask (format_nl1.intersection_row_mask) is defined over the
// item dict + arm tokenizer, while the C++ LM path sees only token IDs. It is
// asserted in the kernel-seat host proof tooling (Python, pack-builder level)
// per the reviewer's O1 note; this header documents that split.
//
// Host-only; no CUDA includes. Throws std::runtime_error on any violation;
// callers fail closed. Default-off: nothing here runs unless the explicit
// opt-in entry point (CudaModel::eval_lm_gold_logprobs, gated on
// config.lm_emit_gold_logprobs) is called.

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace lm_emit {

[[noreturn]] inline void fail(const std::string& msg) {
    throw std::runtime_error("lm_emit: " + msg);
}

// R6 emission conversion: lp[i] = -ce[i] for i in [0, P), fixed ascending
// order, fp32 (negation flips the sign bit exactly — no rounding, no new
// math). Fail-closed on any non-finite emitted CE (NaN / +/-Inf): a
// non-finite gold log-prob must never reach host aggregation.
// P == 0 yields an empty output (the caller gates zero-position batches
// fail-closed unless the explicit lm_allow_zero_predicted opt-in is active).
inline void ce_to_gold_lp(const float* ce, size_t P, std::vector<float>& out_lp) {
    out_lp.clear();
    out_lp.reserve(P);
    for (size_t i = 0; i < P; i++) {
        const float v = ce[i];
        if (!std::isfinite(v))
            fail("non-finite emitted cross-entropy at predicted-position index " +
                 std::to_string(i) + " (fail closed)");
        out_lp.push_back(-v);
    }
}

// Deterministic fixed-order contract: the emitted position list must be
// strictly ascending (build_lm_positions appends flat b*T+t in ascending
// (b, t) order; the device chunks consume the same order). Fail-closed on
// any duplicate, descent, or negative entry.
inline void validate_ascending_positions(const int32_t* positions, size_t P) {
    for (size_t i = 0; i < P; i++) {
        if (positions[i] < 0)
            fail("negative position at index " + std::to_string(i) +
                 " (fail closed)");
        if (i > 0 && positions[i] <= positions[i - 1])
            fail("position list not strictly ascending at index " +
                 std::to_string(i) + " (fail closed)");
    }
}

// Flat b*T+t <-> (b, t) decoding for the emitted position list. Fail-closed
// on a negative flat index or a non-positive row width.
inline void decode_position(int32_t flat, int T, int* b, int* t) {
    if (T < 1) fail("decode_position: T must be positive");
    if (flat < 0) fail("decode_position: negative flat position");
    *b = flat / T;
    *t = flat % T;
}

// O2 explicit no-UNK-gold assertion (reviewer PACKET-REVIEW-VERDICT.md O2).
// Scans every row's VALID region [0, len) for the arm's UNK token id and
// fails closed if present. The arm gate is per-arm meta: unk_id < 0 (the
// incumbent arm, unk_token=-1) is INERT by design — a no-op that still
// validates lengths — while unk_id >= 0 (the nl1 arm, unk_token=1) rejects
// any UNK token in the valid region, which covers every gold/label position
// (labels are valid-region tokens at t+1) and the context-only position 0.
// Self-validating (lens range checked here) so it is safe to call before
// any other validation; defense-in-depth alongside lm_data::build_lm_positions,
// which already rejects UNK labels at predicted positions fail-closed.
inline void assert_no_unk_gold_in_valid_region(const uint16_t* tokens,
                                                const int32_t* lens,
                                                int B, int T, int unk_id) {
    if (B < 1 || T < 1) fail("batch/seq_len must be positive");
    for (int b = 0; b < B; b++) {
        if (lens[b] < 1 || lens[b] > T)
            fail("lens[" + std::to_string(b) + "]=" + std::to_string(lens[b]) +
                 " out of range [1, " + std::to_string(T) + "]");
    }
    if (unk_id < 0) return;  // incumbent arm: gate inert by design (arm meta)
    for (int b = 0; b < B; b++) {
        const uint16_t* row = tokens + (size_t)b * T;
        for (int t = 0; t < lens[b]; t++) {
            if ((int)row[t] == unk_id)
                fail("UNK gold token " + std::to_string(unk_id) +
                     " in valid region at example " + std::to_string(b) +
                     " position " + std::to_string(t) +
                     " (O2 no-UNK-gold assertion; fail closed)");
        }
    }
}

}  // namespace lm_emit
