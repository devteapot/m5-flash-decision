#pragma once
// warm_start.h — host-only append-only-vocab checkpoint warm-start expansion.
//
// No CUDA includes: everything here runs on the host through the exact
// production checkpoint encode/decode path (src/option_roles.h) and the exact
// production parameter layout (src/param_init.h), so the expansion is
// CPU-testable under ASan/UBSan and bit-deterministic.
//
// Contract (pod-oov arm 1 warm-start probe):
//   1. The source checkpoint must decode under the pinned V2 SOURCE context
//      (fail closed on any version / layout / identity / num_params / payload
//      mismatch). V1 source checkpoints require a separately reviewed migration.
//   2. The target vocab must be a strict append-only extension of the source
//      vocab, verified on the actual token maps: every source token keeps its
//      exact ID, target IDs are contiguous from 0, and the appended tokens
//      occupy exactly the tail IDs [V_src, V_tgt).
//   3. Both parameter layouts come from param_init::compute_layout with
//      identical d_model/n_layers/d_ff/k_max. tok_emb [V, d] sits at offset 0
//      and every non-embedding block keeps its exact size, shifted by exactly
//      (V_tgt - V_src) * d_model floats.
//   4. Expansion: embedding rows [0, V_src) are copied verbatim; appended rows
//      [V_src, V_tgt) are initialized from a dedicated deterministic stream
//      (Rng(append_seed), next_normal() * kEmbStd — the param_init.h embedding
//      convention); every non-embedding parameter is copied verbatim.
//   5. The result is re-encoded under the V2 TARGET context, binding the new
//      role+vocab+layout identity; the source identity no longer decodes it.
//
// Deliberate non-goals (recorded in the arm manifest):
//   - Optimizer state is NOT carried: AdamW m/v start zeroed at model init
//     (fresh optimizer over warm-started parameters).
//   - The appended-row init is NOT the values a from-scratch init would draw
//     (the from-scratch RNG draw order differs); warm-start preserves every
//     source parameter bit-exactly and only the appended rows are new.

#include "model.h"
#include "param_init.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace warm_start {

// Same embedding init scale as param_init::fill_host_params (emb_std = 0.02).
inline constexpr float kEmbStd = 0.02f;

struct Arch {
    int d_model = 128;
    int n_heads = 4;
    int n_layers = 4;
    int d_ff = 512;
    int k_max = 8;
    int max_seq_len = 1024;
};

struct ExpansionResult {
    std::vector<uint8_t> bytes;       // encoded under the target context
    uint64_t num_params_src = 0;
    uint64_t num_params_tgt = 0;
    int appended_tokens = 0;
    std::string source_identity;
    std::string target_identity;
};

[[noreturn]] inline void fail(const std::string& msg) {
    throw std::runtime_error("warm_start: " + msg);
}

inline ModelConfig config_for(const Arch& arch, int vocab_size) {
    ModelConfig cfg;
    cfg.vocab_size = vocab_size;
    cfg.d_model = arch.d_model;
    cfg.n_heads = arch.n_heads;
    cfg.n_layers = arch.n_layers;
    cfg.d_ff = arch.d_ff;
    cfg.k_max = arch.k_max;
    cfg.max_seq_len = arch.max_seq_len;
    return cfg;
}

// Fail closed unless target is a strict append-only extension of source on
// the actual token maps. Returns the appended token count.
inline int verify_append_only_prefix(
        const std::map<std::string, int>& source_vocab,
        const std::map<std::string, int>& target_vocab) {
    if (source_vocab.empty()) fail("source vocab is empty");
    if (target_vocab.size() <= source_vocab.size())
        fail("target vocab is not larger than the source vocab");
    for (const auto& item : source_vocab) {
        auto it = target_vocab.find(item.first);
        if (it == target_vocab.end())
            fail("source token missing from target vocab (not append-only)");
        if (it->second != item.second)
            fail("source token ID changed in target vocab (not append-only)");
    }
    // Target IDs must be exactly contiguous from 0 (parse_vocab guarantees
    // this for file-loaded vocabs; re-check here for programmatic callers).
    std::vector<bool> seen(target_vocab.size(), false);
    for (const auto& item : target_vocab) {
        if (item.second < 0 || (size_t)item.second >= target_vocab.size())
            fail("target vocab ID out of contiguous range");
        if (seen[(size_t)item.second]) fail("duplicate target vocab ID");
        seen[(size_t)item.second] = true;
    }
    // Appended tokens must occupy exactly the tail IDs [V_src, V_tgt).
    for (const auto& item : target_vocab) {
        if (source_vocab.count(item.first)) continue;
        if (item.second < (int)source_vocab.size())
            fail("appended token ID inside the source prefix range");
    }
    return (int)(target_vocab.size() - source_vocab.size());
}

// Assert every non-embedding layout block is size-identical and shifted by
// exactly delta floats between the source and target layouts.
inline void verify_layout_shift(const param_init::Layout& src,
                                const param_init::Layout& tgt, int delta) {
    if (src.off_tok_emb != 0 || tgt.off_tok_emb != 0)
        fail("tok_emb is not at offset 0 in both layouts");
    auto check = [&](int s, int t, const char* what) {
        if (s < 0 || t < 0) {
            if (s != t) fail(std::string("layout sentinel mismatch at ") + what);
            return;
        }
        if (t != s + delta)
            fail(std::string("layout shift mismatch at ") + what);
    };
    const int L = (int)src.off_ln1.size();
    if ((int)tgt.off_ln1.size() != L) fail("layer count mismatch");
    for (int l = 0; l < L; l++) {
        check(src.off_ln1[l], tgt.off_ln1[l], "ln1");
        check(src.off_q[l], tgt.off_q[l], "q");
        check(src.off_k[l], tgt.off_k[l], "k");
        check(src.off_v[l], tgt.off_v[l], "v");
        check(src.off_out[l], tgt.off_out[l], "out");
        check(src.off_ln2[l], tgt.off_ln2[l], "ln2");
        check(src.off_gate[l], tgt.off_gate[l], "gate");
        check(src.off_up[l], tgt.off_up[l], "up");
        check(src.off_down[l], tgt.off_down[l], "down");
        check(src.off_ssm_A[l], tgt.off_ssm_A[l], "ssm_A");
        check(src.off_ssm_D[l], tgt.off_ssm_D[l], "ssm_D");
    }
    check(src.off_ln_final, tgt.off_ln_final, "ln_final");
    check(src.off_head, tgt.off_head, "head");
    check(src.off_mu, tgt.off_mu, "mu");
    check(src.off_tau, tgt.off_tau, "tau");
    check(src.off_ssm_wdown, tgt.off_ssm_wdown, "ssm_wdown");
    check(src.off_ssm_Ud, tgt.off_ssm_Ud, "ssm_Ud");
    check(src.off_ssm_Ub, tgt.off_ssm_Ub, "ssm_Ub");
    check(src.off_ssm_Uc, tgt.off_ssm_Uc, "ssm_Uc");
}

// Expand one source checkpoint into the append-only target identity.
// source_ctx/target_ctx carry the pinned V2 role+vocab+layout identities and
// the exact num_params of each side. Both contexts are verified against the
// layouts derived from the actual vocabs and the arch. Throws on any violation
// (fail closed). Explicit V1 contexts are rejected instead of silently
// bypassing the production layout contract.
inline ExpansionResult expand_checkpoint_append_only(
        const std::vector<uint8_t>& source_bytes,
        const option_roles_detail::CheckpointContext& source_ctx,
        const option_roles_detail::CheckpointContext& target_ctx,
        const std::map<std::string, int>& source_vocab,
        const std::map<std::string, int>& target_vocab,
        const Arch& arch, uint64_t append_seed) {
    const int v_src = (int)source_vocab.size();
    const int v_tgt = (int)target_vocab.size();
    const int appended = verify_append_only_prefix(source_vocab, target_vocab);
    const int d = arch.d_model;
    const int64_t delta64 = (int64_t)(v_tgt - v_src) * (int64_t)d;
    if (delta64 <= 0 || delta64 > std::numeric_limits<int>::max())
        fail("embedding delta out of range");
    const int delta = (int)delta64;

    // Layouts from the production single source of truth.
    const param_init::Layout lay_src =
        param_init::compute_layout(config_for(arch, v_src));
    const param_init::Layout lay_tgt =
        param_init::compute_layout(config_for(arch, v_tgt));
    verify_layout_shift(lay_src, lay_tgt, delta);
    if (lay_tgt.num_params != lay_src.num_params + delta)
        fail("target num_params != source num_params + embedding delta");

    // Contexts must match the derived layouts and vocab identities.
    if (source_ctx.vocab_size != v_src || target_ctx.vocab_size != v_tgt)
        fail("context vocab_size mismatch vs actual vocabs");
    if (source_ctx.num_params != (uint64_t)lay_src.num_params)
        fail("source context num_params mismatch vs derived layout");
    if (target_ctx.num_params != (uint64_t)lay_tgt.num_params)
        fail("target context num_params mismatch vs derived layout");
    if (source_ctx.identity_version != 2 || target_ctx.identity_version != 2)
        fail("warm-start requires checkpoint identity version 2");
    if (source_ctx.layout_sha256 != param_init::layout_sha256(lay_src))
        fail("source context layout SHA mismatch vs derived layout");
    if (target_ctx.layout_sha256 != param_init::layout_sha256(lay_tgt))
        fail("target context layout SHA mismatch vs derived layout");

    // 1. Source must decode under the pinned source context (fail closed).
    const auto payload = option_roles_detail::decode_checkpoint(source_bytes,
                                                                source_ctx);
    if (payload.legacy_raw || payload.legacy_role_only)
        fail("legacy source checkpoints are not warm-start eligible");
    const float* src_params = (const float*)payload.data;

    // 4. Build the target payload.
    std::vector<float> tgt_params((size_t)lay_tgt.num_params, 0.0f);
    const size_t emb_src = (size_t)v_src * (size_t)d;
    const size_t emb_tgt = (size_t)v_tgt * (size_t)d;
    std::memcpy(tgt_params.data(), src_params, emb_src * sizeof(float));
    {
        Rng rng(append_seed);
        for (size_t i = emb_src; i < emb_tgt; i++)
            tgt_params[i] = rng.next_normal() * kEmbStd;
    }
    std::memcpy(tgt_params.data() + emb_tgt, src_params + emb_src,
                ((size_t)lay_src.num_params - emb_src) * sizeof(float));

    // 5. Re-encode under the target context.
    ExpansionResult result;
    result.num_params_src = source_ctx.num_params;
    result.num_params_tgt = target_ctx.num_params;
    result.appended_tokens = appended;
    result.source_identity =
        option_roles_detail::checkpoint_identity_sha256(source_ctx);
    result.target_identity =
        option_roles_detail::checkpoint_identity_sha256(target_ctx);
    result.bytes = option_roles_detail::encode_checkpoint(
        target_ctx, tgt_params.data(),
        (size_t)lay_tgt.num_params * sizeof(float));
    return result;
}

// Self-check used by the CLI and the CPU tests: the expanded checkpoint must
// decode under the target context and MUST NOT decode under the source
// context (the old identity fails closed on the new checkpoint).
inline bool expanded_decode_status(const std::vector<uint8_t>& bytes,
                                   const option_roles_detail::CheckpointContext& ctx) {
    try {
        const auto payload = option_roles_detail::decode_checkpoint(bytes, ctx);
        return payload.size == (size_t)ctx.num_params * sizeof(float)
               && !payload.legacy_raw && !payload.legacy_role_only;
    } catch (const std::exception&) {
        return false;
    }
}

}  // namespace warm_start
