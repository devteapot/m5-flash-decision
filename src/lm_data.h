#pragma once
// lm_data.h — Option A separate fail-closed LM entry point (pod-nl1-lm-design,
// lead Stage-1 ruling 2026-12-27, ruling R2; CUDA implementation seat
// pod-nl1-lm-cuda). Host-only; no CUDA includes.
//
// R2 requires a SEPARATE fail-closed LM entry point, distinct from the
// incumbent decision loader/train/eval path (which remains unchanged):
//
//   - LM-specific meta loading (load_lm_meta) and dataset loading (LmDataset)
//     using ONLY {split}_tokens.bin (uint16 LE) and {split}_len.bin (int32 LE).
//   - Never fabricates ks, targets, outcomes, or [DECIDE]: an LM pack carries
//     no {split}_target.bin / {split}_k.bin / {split}_outcome.bin, and this
//     loader refuses any pack that has them (cross-reject, LM->decision).
//   - Cross-reject in the other direction is already fail-closed in the
//     incumbent: Dataset::load reads {split}_k.bin unconditionally, so an LM
//     pack (no _k.bin) throws "cannot open" there (decision->LM). Proven in
//     tools/lm_entry_cpu_test.cpp both directions.
//   - Meta-level gate: an LM pack declares lm_mode_required=1; load_lm_meta
//     fail-closed-requires it (absent/0 = not an LM pack -> reject), so a
//     decision pack's meta is never silently consumed as LM data. The
//     reciprocal driver-side gate (decision entry rejects lm_mode_required=1)
//     is provided as lm_mode_required_of() for the driver to call when the
//     driver flag is exposed (separate lead GO); it is proven here as a host
//     building block.
//   - Same-arm binding: the LM pack binds the SAME arm vocab (identical
//     vocab_sha256) and role image (identical role_image_sha256) as the
//     decision pack, required by the strip-bridge same-arm rule (src/lm_bridge.h)
//     so Stage-1 -> Stage-2 transfer needs no vocab expansion. verify_same_arm
//     proves the binding.
//   - LM strict checks cover valid lengths, overlong rows, token range, and
//     PAD-right structure — NOT [DECIDE] (an LM row has no decision readout).
//   - Narrow grammar gate (R2/R4): lm_span_guard_row_allowed bypasses ONLY the
//     decision-span grammar check (validate_sequence_spans) and ONLY when LM
//     mode is explicitly active (LM meta + argv mode). Token/length/padding/
//     role validation remains fail-closed. No global guard disable; no
//     decision-path behavior change.
//
// This header adds new code only; it does not modify common.h, model.h,
// param_init.h, or option_roles.h, so the incumbent decision path stays
// byte-identical (default lm_mode=0).

#include "common.h"  // read_uint16s/read_int32s/file_exists/parse_json/meta_detail/option_roles
#include "model.h"   // ModelConfig, checkpoint_context_from_config

#include <string>
#include <vector>

namespace lm_data {

[[noreturn]] inline void fail(const std::string& msg) {
    throw std::runtime_error("lm_data: " + msg);
}

// ---------------------------------------------------------------------------
// LM meta (same-arm identity + lm_mode_required gate).
// ---------------------------------------------------------------------------

struct LmMetaInfo {
    int vocab_size = 0;       // required
    int max_seq_len = 0;      // required
    int k_max = 0;            // identity field (same-arm role image binding)
    int pad_id = -1;          // required
    int unk_id = -1;          // optional (-1 = none)
    int lm_mode_required = 0; // must be exactly 1 for an LM pack
    OptionRoles option_roles; // same-arm role image (checkpoint identity)
    std::string vocab_sha256;
    std::string role_image_sha256;
};

// Read only the lm_mode_required field from a pack's meta.json (absent -> 0).
// Provided so a decision entry point can reject an LM pack at the meta level
// (reciprocal gate) when the driver flag is exposed. Host building block.
inline int lm_mode_required_of(const std::string& dir) {
    auto bytes = read_bytes(dir + "/meta.json");
    std::string text(bytes.begin(), bytes.end());
    JsonValue root = parse_json(text);
    option_roles_detail::validate_unique_keys(root);
    return meta_detail::get_int(root, {"lm_mode_required"}, "lm_mode_required",
                                false, 0);
}

// Fail-closed LM meta loader. Requires lm_mode_required==1 (an LM pack declares
// it; absent/0 is rejected so a decision pack is never consumed as LM data).
// Loads the same-arm identity (vocab.json -> vocab_sha256; option_roles ->
// role_image_sha256) exactly like the decision arm so the strip bridge's
// same-arm rule holds. Loads NO decision data files.
inline LmMetaInfo load_lm_meta(const std::string& dir) {
    auto bytes = read_bytes(dir + "/meta.json");
    std::string text(bytes.begin(), bytes.end());
    JsonValue root = parse_json(text);
    option_roles_detail::validate_unique_keys(root);

    LmMetaInfo m;
    m.vocab_size  = meta_detail::get_int(root, {"vocab_size"}, "vocab_size", true, 0);
    m.max_seq_len = meta_detail::get_int(root, {"max_seq_len"}, "max_seq_len", true, 0);
    m.k_max       = meta_detail::get_int(root, {"k_max"}, "k_max", true, 0);
    m.pad_id      = meta_detail::get_int(root, {"pad_token", "pad_id", "pad"},
                                         "pad_token", true, -1);
    m.unk_id      = meta_detail::get_int(root, {"unk_token", "unk_id", "unk"},
                                         "unk_token", false, -1);
    m.lm_mode_required = meta_detail::get_int(root, {"lm_mode_required"},
                                              "lm_mode_required", false, 0);
    const int sep_id    = meta_detail::get_int(root, {"sep_token", "sep_id", "sep"},
                                               "sep_token", true, -1);
    const int decide_id = meta_detail::get_int(root, {"decide_token", "decide_id", "decide"},
                                               "decide_token", true, -1);

    // LM pack gate: this entry point serves ONLY packs that declare
    // lm_mode_required=1. Absent/0 (legacy decision pack) fails closed.
    if (m.lm_mode_required != 1)
        fail("meta.json does not declare lm_mode_required=1; not an LM pack");

    if (m.vocab_size < 1 || m.vocab_size > 65536)
        fail("vocab_size out of range [1, 65536]");
    if (m.max_seq_len < 1 || m.max_seq_len > 65535)
        fail("max_seq_len out of range [1, 65535]");
    if (m.k_max < 1 || m.k_max > 4096)
        fail("k_max out of range");
    if (m.pad_id < 0 || m.pad_id >= m.vocab_size)
        fail("pad token id out of range [0, vocab_size)");
    if (m.unk_id >= m.vocab_size || m.unk_id < -1)
        fail("unk token id out of range");
    if (sep_id < 0 || sep_id >= m.vocab_size)
        fail("sep token id out of range [0, vocab_size)");
    if (decide_id < 0 || decide_id >= m.vocab_size)
        fail("decide token id out of range [0, vocab_size)");

    // Same-arm identity: vocab.json bytes -> vocab_sha256; option_roles
    // validated against meta + vocab (identical to the decision arm loader).
    auto vocab_bytes = read_bytes(dir + "/vocab.json");
    std::string vocab_text(vocab_bytes.begin(), vocab_bytes.end());
    JsonValue vocab_root = parse_json(vocab_text);
    option_roles_detail::validate_unique_keys(vocab_root);
    m.vocab_sha256 = option_roles_detail::sha256_hex(vocab_bytes);
    m.option_roles = option_roles_detail::load_roles(
        root, vocab_root, m.vocab_size, m.k_max, sep_id, decide_id,
        m.vocab_sha256);
    m.role_image_sha256 = m.option_roles.role_image_sha256;
    return m;
}

// Same-arm binding proof: an LM pack and a decision pack must bind the SAME
// arm (identical vocab_sha256 and role_image_sha256) so the strip bridge can
// move Stage-1 -> Stage-2 without vocab expansion. Throws on any mismatch.
inline void verify_same_arm(const LmMetaInfo& lm, const MetaInfo& dec) {
    if (lm.vocab_sha256 != dec.vocab_sha256)
        fail("same-arm vocab_sha256 mismatch between LM and decision packs");
    if (lm.role_image_sha256 != dec.option_roles.role_image_sha256)
        fail("same-arm role image mismatch between LM and decision packs");
    if (lm.vocab_size != dec.vocab_size)
        fail("same-arm vocab_size mismatch between LM and decision packs");
}

// ---------------------------------------------------------------------------
// LM dataset: {split}_tokens.bin (uint16 LE) + {split}_len.bin (int32 LE) ONLY.
// ---------------------------------------------------------------------------

struct LmDataset {
    int num_examples = 0;
    int max_seq_len = 0;
    std::vector<uint16_t> tokens;  // [num_examples * max_seq_len] PAD-right
    std::vector<int32_t> lens;     // [num_examples]

    // Fail-closed LM load. Reads ONLY tokens+len; refuses any decision file
    // (cross-reject LM->decision). Strict checks: valid lengths, overlong rows,
    // token range, PAD-right structure. Does NOT check [DECIDE] and does NOT
    // fabricate ks/targets/outcomes.
    void load(const std::string& dir, const std::string& split,
              const LmMetaInfo& meta) {
        const std::string base = dir + "/" + split;
        auto err = [&](const std::string& msg) {
            throw std::runtime_error("lm dataset '" + split + "': " + msg);
        };
        // Cross-reject: an LM pack must NOT carry decision data files.
        if (file_exists(base + "_target.bin"))
            err("decision file _target.bin present in an LM pack");
        if (file_exists(base + "_k.bin"))
            err("decision file _k.bin present in an LM pack");
        if (file_exists(base + "_outcome.bin"))
            err("decision file _outcome.bin present in an LM pack");

        tokens = read_uint16s(base + "_tokens.bin");
        lens = read_int32s(base + "_len.bin");

        num_examples = (int)lens.size();
        if (num_examples == 0) err("empty length file");
        if (tokens.size() % (size_t)num_examples != 0)
            err("token file size " + std::to_string(tokens.size()) +
                " not divisible by num_examples " + std::to_string(num_examples));
        max_seq_len = (int)(tokens.size() / (size_t)num_examples);
        if (max_seq_len < 1) err("derived max_seq_len < 1");
        if (max_seq_len != meta.max_seq_len)
            err("dataset max_seq_len " + std::to_string(max_seq_len) +
                " != meta max_seq_len " + std::to_string(meta.max_seq_len));

        // Strict per-row validation: valid lengths, token range, PAD-right
        // structure. No [DECIDE] check (LM rows carry no decision readout).
        for (int i = 0; i < num_examples; i++) {
            const int len = lens[i];
            if (len < 1 || len > max_seq_len)
                err("example " + std::to_string(i) + ": len " +
                    std::to_string(len) + " out of range [1, " +
                    std::to_string(max_seq_len) + "]");
            const uint16_t* row = &tokens[(size_t)i * max_seq_len];
            for (int t = 0; t < max_seq_len; t++) {
                if ((int)row[t] >= meta.vocab_size)
                    err("example " + std::to_string(i) + ": token id " +
                        std::to_string((int)row[t]) + " at position " +
                        std::to_string(t) + " >= vocab_size " +
                        std::to_string(meta.vocab_size));
            }
            // PAD-right structure: every position beyond len must be pad_id.
            for (int t = len; t < max_seq_len; t++) {
                if ((int)row[t] != meta.pad_id)
                    err("example " + std::to_string(i) + ": non-PAD token " +
                        std::to_string((int)row[t]) + " in padding region at " +
                        std::to_string(t) + " (PAD-right structure violated)");
            }
        }
    }

    const uint16_t* seq_tokens(int i) const { return &tokens[(size_t)i * max_seq_len]; }
    int seq_len(int i) const { return lens[i]; }
};

// ---------------------------------------------------------------------------
// Narrow grammar gate (R2/R4).
// ---------------------------------------------------------------------------

// When LM mode is explicitly active (LM meta lm_mode_required=1 AND the argv
// mode flag), bypass ONLY the decision-span grammar check
// (validate_sequence_spans) for that row; every other validation (token range,
// length range, PAD-right, role image present) remains fail-closed and is the
// caller's responsibility. When LM mode is NOT active, this is exactly the
// incumbent span_guard_row_allowed behavior with no opt-in (fail closed on a
// malformed header). No global guard disable; no decision-path change.
//
// Returns true when the row may proceed. On a malformed header with LM mode
// active: returns true, sets *error (diagnostics), *bypassed=true. Otherwise
// mirrors the incumbent: malformed header -> false + *error.
inline bool lm_span_guard_row_allowed(const OptionRoleView& roles,
                                      const uint16_t* tokens, int len, int k,
                                      bool lm_mode_active, std::string* error,
                                      bool* bypassed) {
    *bypassed = false;
    if (option_roles_detail::validate_sequence_spans(roles, tokens, len, k, error))
        return true;  // well-formed row: never marked bypassed (default-off no-op)
    if (lm_mode_active) {
        // Narrow bypass: ONLY this grammar check is skipped, ONLY under the
        // explicit LM mode. Token/length/padding/role checks are unaffected.
        *bypassed = true;
        return true;
    }
    return false;
}

}  // namespace lm_data
