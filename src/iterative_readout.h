#pragma once
// iterative_readout.h — host-only Arm E iterative pooled-readout checkpoint
// derivation (lead WAVE-1011, seat pod-readout-e).
//
// No CUDA includes: everything runs on the host through the exact production
// checkpoint encode/decode path (src/option_roles.h) and the exact production
// parameter layout (src/param_init.h), so the derivation is CPU-testable
// under ASan/UBSan and bit-deterministic.
//
// Contract (warm-start-style derivation for the enabled R=3 layout):
//   1. The source checkpoint must decode under the pinned V2 SOURCE context
//      (fail closed on any version / layout / identity / num_params / payload
//      mismatch). Legacy raw or role-only payloads are rejected.
//   2. Geometry must match exactly: same vocab_size, role image SHA, and
//      vocab SHA between the source context and the target config, and the
//      source layout SHA must equal the R=0 layout of that geometry (an
//      already-iterative or foreign-layout source fails closed).
//   3. Every incumbent parameter block is copied bit-exactly (all incumbent
//      offsets are verified identical between the R=0 and R>0 layouts; the
//      iterative tail is purely appended). Only the appended tail is
//      fresh-init from a dedicated deterministic stream Rng(derive_seed)
//      via param_init::draw_iterative_params (same order/scales as the
//      from-scratch fill; documented non-goal, same precedent as
//      src/warm_start.h: the derived tail is NOT the from-scratch draw
//      because the stream position differs).
//   4. The result is re-encoded under the V2 TARGET context (versioned v2
//      layout payload -> new layout SHA -> new identity). The source
//      identity no longer decodes it, and the source bytes are never
//      modified.
//   5. The target mode must be exactly the designed R (kA1IterativeDesignedR)
//      with a1_pool=1; anything else fails closed.

#include "model.h"
#include "param_init.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace iterative_readout {

[[noreturn]] inline void fail(const std::string& msg) {
    throw std::runtime_error("iterative_readout: " + msg);
}

struct DeriveResult {
    std::vector<uint8_t> bytes;       // encoded under the target V2 context
    uint64_t num_params_src = 0;
    uint64_t num_params_tgt = 0;
    uint64_t copied_prefix_floats = 0;
    uint64_t fresh_tail_floats = 0;
    std::string source_identity;
    std::string target_identity;
    std::string source_layout_sha;
    std::string target_layout_sha;
};

// Fail closed unless every incumbent layout offset is identical between the
// R=0 source layout and the R>0 target layout (the iterative tail must be
// purely appended) and the tail geometry is exactly as designed.
inline void verify_iterative_layout_append(const param_init::Layout& src,
                                           const param_init::Layout& tgt,
                                           int d, int R) {
    if (src.iterative_R != 0)
        fail("source layout already carries iterative parameters");
    if (tgt.iterative_R != R || R <= 0)
        fail("target layout iterative_R mismatch");
    auto eq = [&](int s, int t, const char* what) {
        if (s != t) fail(std::string("incumbent offset changed at ") + what);
    };
    eq(src.off_tok_emb, tgt.off_tok_emb, "tok_emb");
    const int L = (int)src.off_ln1.size();
    if ((int)tgt.off_ln1.size() != L) fail("layer count mismatch");
    for (int l = 0; l < L; l++) {
        eq(src.off_ln1[l], tgt.off_ln1[l], "ln1");
        eq(src.off_q[l], tgt.off_q[l], "q");
        eq(src.off_k[l], tgt.off_k[l], "k");
        eq(src.off_v[l], tgt.off_v[l], "v");
        eq(src.off_out[l], tgt.off_out[l], "out");
        eq(src.off_ln2[l], tgt.off_ln2[l], "ln2");
        eq(src.off_gate[l], tgt.off_gate[l], "gate");
        eq(src.off_up[l], tgt.off_up[l], "up");
        eq(src.off_down[l], tgt.off_down[l], "down");
        eq(src.off_ssm_A[l], tgt.off_ssm_A[l], "ssm_A");
        eq(src.off_ssm_D[l], tgt.off_ssm_D[l], "ssm_D");
    }
    eq(src.off_ln_final, tgt.off_ln_final, "ln_final");
    eq(src.off_head, tgt.off_head, "head");
    eq(src.off_mu, tgt.off_mu, "mu");
    eq(src.off_tau, tgt.off_tau, "tau");
    eq(src.off_ssm_wdown, tgt.off_ssm_wdown, "ssm_wdown");
    eq(src.off_ssm_Ud, tgt.off_ssm_Ud, "ssm_Ud");
    eq(src.off_ssm_Ub, tgt.off_ssm_Ub, "ssm_Ub");
    eq(src.off_ssm_Uc, tgt.off_ssm_Uc, "ssm_Uc");
    const int rb = param_init::ITER_RB;
    if (tgt.off_it_W1 != src.num_params)
        fail("iterative tail does not start at the source num_params");
    if (tgt.off_it_W2 != tgt.off_it_W1 + d * rb) fail("W2 offset mismatch");
    if (tgt.off_it_W3 != tgt.off_it_W2 + d * rb) fail("W3 offset mismatch");
    if (tgt.off_it_step != tgt.off_it_W3 + rb * d) fail("step offset mismatch");
    if (tgt.num_params != tgt.off_it_step + R * d) fail("target num_params mismatch");
    if (tgt.num_params != src.num_params + 3 * d * rb + R * d)
        fail("target num_params delta mismatch vs the Arm E envelope");
}

// Derive an Arm E (designed R=3) checkpoint from an incumbent R=0 checkpoint.
// Throws on any contract violation (fail closed). See the header contract.
inline DeriveResult derive_checkpoint(
        const std::vector<uint8_t>& source_bytes,
        const option_roles_detail::CheckpointContext& source_ctx,
        const ModelConfig& target_cfg, uint64_t derive_seed) {
    if (target_cfg.a1_iterative != kA1IterativeDesignedR)
        fail("target a1_iterative must be exactly the designed R=3");
    validate_a1_iterative_config(target_cfg);  // also requires a1_pool=1
    if (source_ctx.identity_version != 2)
        fail("source must be a V2 checkpoint context");
    // 2. Geometry binding: same vocab/role image, and the source layout must
    // be exactly the R=0 layout of the target geometry.
    if (source_ctx.vocab_size != target_cfg.vocab_size)
        fail("vocab_size mismatch (wrong geometry)");
    if (source_ctx.role_image_sha256 != target_cfg.option_roles.role_image_sha256)
        fail("role image SHA mismatch (wrong geometry)");
    if (source_ctx.vocab_sha256 != target_cfg.vocab_sha256)
        fail("vocab SHA mismatch (wrong geometry)");
    ModelConfig src_cfg = target_cfg;
    src_cfg.a1_iterative = 0;
    const param_init::Layout lay_src = param_init::compute_layout(src_cfg);
    const param_init::Layout lay_tgt = param_init::compute_layout(target_cfg);
    if (source_ctx.num_params != (uint64_t)lay_src.num_params)
        fail("source num_params mismatch vs the R=0 layout");
    if (source_ctx.layout_sha256 != param_init::layout_sha256(lay_src))
        fail("source layout SHA mismatch vs the R=0 layout (wrong layout/mode)");
    verify_iterative_layout_append(lay_src, lay_tgt, target_cfg.d_model,
                                   target_cfg.a1_iterative);

    // 1. Source must decode under the pinned source context (fail closed).
    const auto payload = option_roles_detail::decode_checkpoint(source_bytes,
                                                               source_ctx);
    if (payload.legacy_raw || payload.legacy_role_only)
        fail("legacy source checkpoints are not derivation-eligible");
    if (payload.size != (size_t)lay_src.num_params * sizeof(float))
        fail("source payload size mismatch");
    const float* src_params = (const float*)payload.data;

    // 3. Copy every incumbent block bit-exactly; fresh-init only the tail.
    std::vector<float> tgt_params((size_t)lay_tgt.num_params, 0.0f);
    std::memcpy(tgt_params.data(), src_params,
                (size_t)lay_src.num_params * sizeof(float));
    {
        Rng rng(derive_seed);
        param_init::draw_iterative_params(rng, tgt_params.data() + lay_tgt.off_it_W1,
                                          target_cfg.d_model,
                                          target_cfg.a1_iterative);
    }

    // 4. Re-encode under the V2 target context (new layout SHA + identity).
    const auto target_ctx = param_init::checkpoint_context_from_layout(target_cfg, lay_tgt);
    DeriveResult result;
    result.num_params_src = source_ctx.num_params;
    result.num_params_tgt = target_ctx.num_params;
    result.copied_prefix_floats = (uint64_t)lay_src.num_params;
    result.fresh_tail_floats = (uint64_t)(lay_tgt.num_params - lay_src.num_params);
    result.source_identity = option_roles_detail::checkpoint_identity_sha256(source_ctx);
    result.target_identity = option_roles_detail::checkpoint_identity_sha256(target_ctx);
    result.source_layout_sha = source_ctx.layout_sha256;
    result.target_layout_sha = target_ctx.layout_sha256;
    if (result.source_identity == result.target_identity)
        fail("target identity equals the source identity");
    if (result.source_layout_sha == result.target_layout_sha)
        fail("target layout SHA equals the source layout SHA");
    result.bytes = option_roles_detail::encode_checkpoint(
        target_ctx, tgt_params.data(),
        (size_t)lay_tgt.num_params * sizeof(float));
    return result;
}

// Self-check used by the CPU tests: bytes must decode under the given
// context with the exact num_params payload and no legacy flags.
inline bool derived_decode_status(const std::vector<uint8_t>& bytes,
                                  const option_roles_detail::CheckpointContext& ctx) {
    try {
        const auto payload = option_roles_detail::decode_checkpoint(bytes, ctx);
        return payload.size == (size_t)ctx.num_params * sizeof(float)
               && !payload.legacy_raw && !payload.legacy_role_only;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace iterative_readout
