#pragma once
// lm_attach_fixture.h — TEST-ONLY attach fixture (pod-nl1-lm-design).
//
// Lead ruling R3 (2026-12-27, verdict 000-VERDICT.md SHA
// 269ed69e085c9d22fbd9bfb0826eef4bbaab07f9b364dd8cdf523014ece56e69) VETOES
// attach from src/: the production header src/lm_bridge.h exposes strip only,
// and no production binary may include or mint checkpoints through attach.
// This fixture exists solely so the host proof suite can construct lm_mode
// checkpoint fixtures and exercise the strip round-trip
// (strip(attach(x, seed)) == x byte-identically, and
// attach(init_decision(seed), seed) == init_lm(seed) byte-identically,
// proving draw-last init consistency through production encode/decode).
//
// attach RE-INITIALIZES the LM head from an explicit seed via production
// fill_host_params(lm_mode=1); it never recovers a previously trained tail.
// Stage-2 entry remains exclusively strip -> reviewed decision context ->
// fresh-process --init-from at optimizer step 0.

#include "src/lm_bridge.h"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace lm_attach_fixture {

// Test-only inverse of lm_bridge::strip_checkpoint. NOT for production use.
inline lm_bridge::BridgeResult attach_checkpoint(
        const std::vector<uint8_t>& source_bytes,
        const option_roles_detail::CheckpointContext& dec_ctx,
        const option_roles_detail::CheckpointContext& lm_ctx,
        const lm_bridge::Arch& arch, uint64_t seed) {
    lm_bridge::verify_same_arm(lm_ctx, dec_ctx);
    const lm_bridge::LayoutPair pair =
        lm_bridge::derive_layouts(arch, dec_ctx.vocab_size);
    lm_bridge::verify_contexts_vs_layouts(lm_ctx, dec_ctx, pair,
                                          dec_ctx.vocab_size);

    const auto payload =
        option_roles_detail::decode_checkpoint(source_bytes, dec_ctx);
    if (payload.legacy_raw || payload.legacy_role_only)
        lm_bridge::fail("legacy source checkpoints are not bridge eligible");
    const float* src_params = (const float*)payload.data;

    // Draw-last tail via the production init at the same seed: fill_host_params
    // with lm_mode=1 draws every incumbent draw first (bit-identical sequence
    // to lm_mode=0) and the LM head last, so the tail slice is exactly the
    // draw-last continuation.
    const ModelConfig cfg_lm = lm_bridge::config_for(arch, dec_ctx.vocab_size, 1);
    std::vector<float> init_lm;
    param_init::fill_host_params(cfg_lm, pair.lm, seed, init_lm);

    std::vector<float> dst_params((size_t)pair.lm.num_params, 0.0f);
    std::memcpy(dst_params.data(), src_params,
                (size_t)pair.dec.num_params * sizeof(float));
    std::memcpy(dst_params.data() + pair.dec.num_params,
                init_lm.data() + pair.dec.num_params,
                (size_t)(pair.lm.num_params - pair.dec.num_params) *
                    sizeof(float));

    lm_bridge::BridgeResult result;
    result.num_params_src = dec_ctx.num_params;
    result.num_params_dst = lm_ctx.num_params;
    result.source_identity =
        option_roles_detail::checkpoint_identity_sha256(dec_ctx);
    result.target_identity =
        option_roles_detail::checkpoint_identity_sha256(lm_ctx);
    result.bytes = option_roles_detail::encode_checkpoint(
        lm_ctx, dst_params.data(),
        (size_t)pair.lm.num_params * sizeof(float));
    return result;
}

}  // namespace lm_attach_fixture
