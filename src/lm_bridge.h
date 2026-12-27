#pragma once
// lm_bridge.h — host-only Option A strip/attach checkpoint bridge
// (pod-nl1-lm-design, lead Stage-1 ruling 2026-12-27; design+host proofs
// only in this seat).
//
// No CUDA includes: everything here runs on the host through the exact
// production checkpoint encode/decode path (src/option_roles.h) and the exact
// production parameter layout/init (src/param_init.h), so the bridge is
// CPU-testable under ASan/UBSan and bit-deterministic.
//
// Context (Option A): lm_mode=1 appends off_lm_head [d, V] at the very END of
// the parameter layout (draw-last init). The checkpoint identity fingerprint
// formula is unchanged; the mode is pinned via num_params alone, and
// decode_checkpoint fails closed on num_params mismatch. Within one arm the
// role_image_sha256 + vocab_sha256 are identical between the decision-only
// context (num_params = base) and the lm_mode context (num_params = base +
// d*V); only num_params differs.
//
// Bridge contract:
//   strip (A2, the production Stage-1 -> Stage-2 direction):
//     1. Both contexts must belong to the SAME arm (identical role image,
//        vocab sha, vocab size); only num_params may differ.
//     2. Both contexts' num_params must match the production layouts derived
//        from the same arch+vocab with lm_mode=0 / lm_mode=1, and the lm
//        layout must place off_lm_head exactly at the tail
//        (off_lm_head == base num_params, num_params == base + d*V).
//     3. The source must decode under the pinned LM context (fail closed on
//        identity / num_params / payload-size / truncation / trailing bytes);
//        legacy payloads are rejected.
//     4. The first base num_params floats are copied VERBATIM (memcpy); the
//        LM head tail is dropped.
//     5. The result is re-encoded under the reviewed DECISION context, so it
//        loads through the normal identity-checked --init-from path
//        (fresh-process, optimizer step0 per the 2026-12-27 lead ruling).
//   attach (proof inverse / fixture constructor, NOT the production
//     direction): decodes under the decision context, appends the draw-last
//     init tail reproduced from an explicit seed via production
//     fill_host_params(lm_mode=1), and re-encodes under the LM context.
//     attach RE-INITIALIZES the LM head from the seed; it never recovers a
//     previously trained tail. strip(attach(x, seed)) == x byte-identically
//     for any decision checkpoint x, and attach(init_decision(seed), seed)
//     == init_lm(seed) byte-identically (draw-last init consistency).
//
// Deliberate non-goals (recorded for lead review):
//   - Optimizer state is NOT carried (checkpoints carry none; m/v zero at
//     model init per the incumbent fresh-load semantics).
//   - No CUDA kernel, driver, or data-pack change is made or implied here.

#include "model.h"
#include "param_init.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace lm_bridge {

struct Arch {
    int d_model = 256;
    int n_heads = 8;
    int n_layers = 4;
    int d_ff = 1024;
    int k_max = 8;
    int max_seq_len = 4096;
};

struct BridgeResult {
    std::vector<uint8_t> bytes;       // encoded under the target context
    uint64_t num_params_src = 0;
    uint64_t num_params_dst = 0;
    std::string source_identity;
    std::string target_identity;
};

[[noreturn]] inline void fail(const std::string& msg) {
    throw std::runtime_error("lm_bridge: " + msg);
}

inline ModelConfig config_for(const Arch& arch, int vocab_size, int lm_mode) {
    ModelConfig cfg;
    cfg.vocab_size = vocab_size;
    cfg.d_model = arch.d_model;
    cfg.n_heads = arch.n_heads;
    cfg.n_layers = arch.n_layers;
    cfg.d_ff = arch.d_ff;
    cfg.k_max = arch.k_max;
    cfg.max_seq_len = arch.max_seq_len;
    cfg.lm_mode = lm_mode;
    return cfg;
}

struct LayoutPair {
    param_init::Layout dec;  // lm_mode=0
    param_init::Layout lm;   // lm_mode=1
};

// Derive both layouts from the production single source of truth and verify
// the Option A tail pin: off_lm_head sits exactly at the END.
inline LayoutPair derive_layouts(const Arch& arch, int vocab_size) {
    LayoutPair pair;
    pair.dec = param_init::compute_layout(config_for(arch, vocab_size, 0));
    pair.lm = param_init::compute_layout(config_for(arch, vocab_size, 1));
    const int64_t head = (int64_t)arch.d_model * (int64_t)vocab_size;
    if (pair.dec.off_lm_head != -1)
        fail("decision layout must keep the off_lm_head -1 sentinel");
    if (pair.lm.off_lm_head != pair.dec.num_params)
        fail("off_lm_head is not at the tail of the lm layout");
    if (head <= 0 || head > std::numeric_limits<int>::max())
        fail("lm head size out of range");
    if (pair.lm.num_params != pair.dec.num_params + (int)head)
        fail("lm num_params != decision num_params + d*V");
    return pair;
}

// Both contexts must bind the SAME arm identity; only num_params may differ.
inline void verify_same_arm(
        const option_roles_detail::CheckpointContext& lm_ctx,
        const option_roles_detail::CheckpointContext& dec_ctx) {
    if (lm_ctx.role_image_sha256 != dec_ctx.role_image_sha256)
        fail("role image identity differs between lm and decision contexts");
    if (lm_ctx.vocab_sha256 != dec_ctx.vocab_sha256)
        fail("vocab identity differs between lm and decision contexts");
    if (lm_ctx.vocab_size != dec_ctx.vocab_size)
        fail("vocab size differs between lm and decision contexts");
    if (lm_ctx.num_params == dec_ctx.num_params)
        fail("lm and decision contexts must differ in num_params");
}

inline void verify_contexts_vs_layouts(
        const option_roles_detail::CheckpointContext& lm_ctx,
        const option_roles_detail::CheckpointContext& dec_ctx,
        const LayoutPair& pair, int vocab_size) {
    if (lm_ctx.vocab_size != vocab_size || dec_ctx.vocab_size != vocab_size)
        fail("context vocab_size mismatch vs bridge vocab");
    if (dec_ctx.num_params != (uint64_t)pair.dec.num_params)
        fail("decision context num_params mismatch vs derived layout");
    if (lm_ctx.num_params != (uint64_t)pair.lm.num_params)
        fail("lm context num_params mismatch vs derived layout (not-at-tail)");
}

// A2 strip: lm_mode checkpoint -> reviewed decision-context checkpoint.
inline BridgeResult strip_checkpoint(
        const std::vector<uint8_t>& source_bytes,
        const option_roles_detail::CheckpointContext& lm_ctx,
        const option_roles_detail::CheckpointContext& dec_ctx,
        const Arch& arch) {
    verify_same_arm(lm_ctx, dec_ctx);
    const LayoutPair pair = derive_layouts(arch, lm_ctx.vocab_size);
    verify_contexts_vs_layouts(lm_ctx, dec_ctx, pair, lm_ctx.vocab_size);

    // 3. Source must decode under the pinned LM context (fail closed).
    const auto payload =
        option_roles_detail::decode_checkpoint(source_bytes, lm_ctx);
    if (payload.legacy_raw || payload.legacy_role_only)
        fail("legacy source checkpoints are not bridge eligible");
    const float* src_params = (const float*)payload.data;

    // 4. Copy the first base num_params floats VERBATIM; drop the tail.
    std::vector<float> dst_params((size_t)pair.dec.num_params, 0.0f);
    std::memcpy(dst_params.data(), src_params,
                (size_t)pair.dec.num_params * sizeof(float));

    // 5. Re-encode under the reviewed decision context.
    BridgeResult result;
    result.num_params_src = lm_ctx.num_params;
    result.num_params_dst = dec_ctx.num_params;
    result.source_identity =
        option_roles_detail::checkpoint_identity_sha256(lm_ctx);
    result.target_identity =
        option_roles_detail::checkpoint_identity_sha256(dec_ctx);
    result.bytes = option_roles_detail::encode_checkpoint(
        dec_ctx, dst_params.data(),
        (size_t)pair.dec.num_params * sizeof(float));
    return result;
}

// Attach (proof inverse): decision checkpoint -> lm_mode checkpoint with the
// draw-last init tail reproduced from an explicit seed. Re-initializes the
// LM head; never recovers a trained tail.
inline BridgeResult attach_checkpoint(
        const std::vector<uint8_t>& source_bytes,
        const option_roles_detail::CheckpointContext& dec_ctx,
        const option_roles_detail::CheckpointContext& lm_ctx,
        const Arch& arch, uint64_t seed) {
    verify_same_arm(lm_ctx, dec_ctx);
    const LayoutPair pair = derive_layouts(arch, dec_ctx.vocab_size);
    verify_contexts_vs_layouts(lm_ctx, dec_ctx, pair, dec_ctx.vocab_size);

    const auto payload =
        option_roles_detail::decode_checkpoint(source_bytes, dec_ctx);
    if (payload.legacy_raw || payload.legacy_role_only)
        fail("legacy source checkpoints are not bridge eligible");
    const float* src_params = (const float*)payload.data;

    // Draw-last tail via the production init at the same seed: fill_host_params
    // with lm_mode=1 draws every incumbent draw first (bit-identical sequence
    // to lm_mode=0) and the LM head last, so the tail slice is exactly the
    // draw-last continuation.
    const ModelConfig cfg_lm = config_for(arch, dec_ctx.vocab_size, 1);
    std::vector<float> init_lm;
    param_init::fill_host_params(cfg_lm, pair.lm, seed, init_lm);

    std::vector<float> dst_params((size_t)pair.lm.num_params, 0.0f);
    std::memcpy(dst_params.data(), src_params,
                (size_t)pair.dec.num_params * sizeof(float));
    std::memcpy(dst_params.data() + pair.dec.num_params,
                init_lm.data() + pair.dec.num_params,
                (size_t)(pair.lm.num_params - pair.dec.num_params) *
                    sizeof(float));

    BridgeResult result;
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

// Self-check used by the tests: does `bytes` decode cleanly under `ctx`?
inline bool decode_status(const std::vector<uint8_t>& bytes,
                          const option_roles_detail::CheckpointContext& ctx) {
    try {
        const auto payload = option_roles_detail::decode_checkpoint(bytes, ctx);
        return payload.size == (size_t)ctx.num_params * sizeof(float) &&
               !payload.legacy_raw && !payload.legacy_role_only;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace lm_bridge
