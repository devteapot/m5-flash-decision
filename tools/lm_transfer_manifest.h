#pragma once
// Manifest-bound caller for the production Option A LM->decision STRIP.
//
// O4 CPU-fixture scope: this header lives under tools/ and is not included by
// any production binary. It parses the reviewed nl1-transfer-manifest-v2
// pattern directly, derives Arch ONLY from that manifest, binds the exact
// manifest/source bytes by SHA-256, and calls the real src/lm_bridge.h strip.
// There are no caller architecture, role, vocab, or parameter-count overrides.
// Attach remains test-only in tools/lm_attach_fixture.h and is never included
// here. Actual checkpoint use and Stage-2 step-0 load remain separate gates.

#include "src/lm_bridge.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace lm_transfer_manifest {

[[noreturn]] inline void fail(const std::string& message) {
    throw std::runtime_error("lm_transfer_manifest: " + message);
}

inline bool lower_hex(const std::string& value, size_t length) {
    if (value.size() != length) return false;
    for (char c : value) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

inline void check_keys(const JsonValue& object,
                       const std::set<std::string>& required,
                       const std::string& what) {
    if (object.type != JsonValue::OBJ) fail(what + " must be an object");
    std::set<std::string> seen;
    for (const auto& item : object.obj) {
        if (!required.count(item.first))
            fail(what + " has unknown or non-required key: " + item.first);
        if (!seen.insert(item.first).second)
            fail(what + " has duplicate key: " + item.first);
    }
    for (const auto& key : required) {
        if (!seen.count(key)) fail(what + " is missing required key: " + key);
    }
}

inline const JsonValue& field(const JsonValue& object, const std::string& key) {
    for (const auto& item : object.obj) {
        if (item.first == key) return item.second;
    }
    fail("missing field: " + key);
}

inline std::string string_field(const JsonValue& object, const std::string& key) {
    const JsonValue& value = field(object, key);
    if (value.type != JsonValue::STR) fail(key + " must be a string");
    return value.str;
}

inline int int_field(const JsonValue& object, const std::string& key) {
    const JsonValue& value = field(object, key);
    if (value.type != JsonValue::NUM || !std::isfinite(value.num) ||
        std::trunc(value.num) != value.num ||
        value.num < static_cast<double>(std::numeric_limits<int>::min()) ||
        value.num > static_cast<double>(std::numeric_limits<int>::max()))
        fail(key + " must be a 32-bit integer");
    return static_cast<int>(value.num);
}

inline uint64_t u64_field(const JsonValue& object, const std::string& key) {
    const JsonValue& value = field(object, key);
    // JSON numbers are doubles in the production parser. Refuse values outside
    // exact integer range rather than silently rounding a manifest pin.
    constexpr double kMaxExactInteger = 9007199254740991.0;  // 2^53-1
    if (value.type != JsonValue::NUM || !std::isfinite(value.num) ||
        std::trunc(value.num) != value.num || value.num < 0.0 ||
        value.num > kMaxExactInteger)
        fail(key + " must be an exactly representable nonnegative integer");
    return static_cast<uint64_t>(value.num);
}

inline bool bool_field(const JsonValue& object, const std::string& key) {
    const JsonValue& value = field(object, key);
    if (value.type != JsonValue::BOOL) fail(key + " must be boolean");
    return value.boolean;
}

struct Manifest {
    std::string schema;
    std::string arm;
    std::string source_job;
    uint64_t source_step = 0;
    std::string training_head;
    uint64_t seed = 0;
    int lm_mode = 0;
    lm_bridge::Arch arch;
    int vocab_size = 0;
    uint64_t lm_num_params = 0;
    uint64_t dec_num_params = 0;
    uint64_t off_lm_head = 0;
    uint64_t lm_head_tail_floats = 0;
    std::string role_image_sha256;
    std::string vocab_sha256;
    std::string source_identity_sha256;
    std::string source_checkpoint;
    std::string source_checkpoint_sha256;
    std::string stripped_checkpoint;
    std::string stripped_checkpoint_sha256;
    std::string entry;
    std::string optimizer_state;
    bool optimizer_state_carried = true;
    bool optimizer_m_v_zero_at_init = false;
    std::string init_from_policy;
    bool stepped_load_resume_forbidden = false;
    bool fixture_only = false;
    std::string review_status;
};

inline Manifest parse(const std::vector<uint8_t>& bytes) {
    const std::string text(bytes.begin(), bytes.end());
    const JsonValue root = parse_json(text);
    option_roles_detail::validate_unique_keys(root);
    check_keys(root, {
        "schema", "arm", "source_job", "source_step", "training_head",
        "seed", "lm_mode", "architecture", "lm_num_params",
        "dec_num_params", "off_lm_head", "lm_head_tail_floats",
        "role_image_sha256", "vocab_sha256", "source_identity_sha256",
        "source_checkpoint", "source_checkpoint_sha256",
        "stripped_checkpoint", "stripped_checkpoint_sha256", "entry",
        "optimizer_state", "optimizer_state_carried",
        "optimizer_m_v_zero_at_init", "init_from_policy",
        "stepped_load_resume_forbidden", "fixture_only", "review_status"
    }, "transfer manifest");

    Manifest out;
    out.schema = string_field(root, "schema");
    out.arm = string_field(root, "arm");
    out.source_job = string_field(root, "source_job");
    out.source_step = u64_field(root, "source_step");
    out.training_head = string_field(root, "training_head");
    out.seed = u64_field(root, "seed");
    out.lm_mode = int_field(root, "lm_mode");
    out.lm_num_params = u64_field(root, "lm_num_params");
    out.dec_num_params = u64_field(root, "dec_num_params");
    out.off_lm_head = u64_field(root, "off_lm_head");
    out.lm_head_tail_floats = u64_field(root, "lm_head_tail_floats");
    out.role_image_sha256 = string_field(root, "role_image_sha256");
    out.vocab_sha256 = string_field(root, "vocab_sha256");
    out.source_identity_sha256 = string_field(root, "source_identity_sha256");
    out.source_checkpoint = string_field(root, "source_checkpoint");
    out.source_checkpoint_sha256 = string_field(root, "source_checkpoint_sha256");
    out.stripped_checkpoint = string_field(root, "stripped_checkpoint");
    out.stripped_checkpoint_sha256 = string_field(root, "stripped_checkpoint_sha256");
    out.entry = string_field(root, "entry");
    out.optimizer_state = string_field(root, "optimizer_state");
    out.optimizer_state_carried = bool_field(root, "optimizer_state_carried");
    out.optimizer_m_v_zero_at_init = bool_field(root, "optimizer_m_v_zero_at_init");
    out.init_from_policy = string_field(root, "init_from_policy");
    out.stepped_load_resume_forbidden = bool_field(root, "stepped_load_resume_forbidden");
    out.fixture_only = bool_field(root, "fixture_only");
    out.review_status = string_field(root, "review_status");

    const std::string architecture_key = "architecture";
    const JsonValue& architecture = field(root, architecture_key);
    check_keys(architecture, {
        "d_model", "n_heads", "n_layers", "d_ff", "k_max",
        "max_seq_len", "vocab_size"
    }, "transfer manifest architecture");
    out.arch.d_model = int_field(architecture, "d_model");
    out.arch.n_heads = int_field(architecture, "n_heads");
    out.arch.n_layers = int_field(architecture, "n_layers");
    out.arch.d_ff = int_field(architecture, "d_ff");
    out.arch.k_max = int_field(architecture, "k_max");
    out.arch.max_seq_len = int_field(architecture, "max_seq_len");
    out.vocab_size = int_field(architecture, "vocab_size");
    return out;
}

struct Validated {
    Manifest manifest;
    lm_bridge::LayoutPair layouts;
    option_roles_detail::CheckpointContext lm_ctx;
    option_roles_detail::CheckpointContext dec_ctx;
};

inline Validated validate_executable(
        const Manifest& manifest, const std::string& expected_arm,
        const std::string& expected_source_job,
        const std::string& expected_training_head, uint64_t expected_seed,
        bool fixture_only) {
    if (manifest.schema != "nl1-transfer-manifest-v2")
        fail("schema mismatch");
    if (manifest.arm != expected_arm) fail("arm mismatch");
    if (manifest.source_job != expected_source_job) fail("source job mismatch");
    if (manifest.training_head != expected_training_head)
        fail("training HEAD mismatch");
    if (!lower_hex(manifest.training_head, 40)) fail("malformed training HEAD");
    if (manifest.seed != expected_seed) fail("seed mismatch");
    if (manifest.lm_mode != 1) fail("source lm_mode must be exactly 1");
    if (!lower_hex(manifest.role_image_sha256, 64) ||
        !lower_hex(manifest.vocab_sha256, 64) ||
        !lower_hex(manifest.source_identity_sha256, 64))
        fail("malformed role/vocab/source identity SHA-256");
    const std::string identity = option_roles_detail::checkpoint_identity_sha256(
        manifest.role_image_sha256, manifest.vocab_sha256);
    if (manifest.source_identity_sha256 != identity)
        fail("source identity does not match role+vocab identity");
    if (manifest.entry !=
        "fresh-process --init-from at optimizer step 0 (lead ruling R3)")
        fail("entry policy mismatch");
    if (manifest.optimizer_state != "fresh_optimizer" ||
        manifest.optimizer_state_carried ||
        !manifest.optimizer_m_v_zero_at_init ||
        manifest.init_from_policy != "fresh_process_only_optimizer_step0" ||
        !manifest.stepped_load_resume_forbidden)
        fail("fresh-optimizer/step-0 semantics mismatch");
    // This assignment executes only fixture_only mode. The non-fixture branch
    // is deliberately inert here: a real checkpoint still requires collection,
    // a LEAD_REVIEWED completed manifest, and a separate exact production GO.
    if (fixture_only) {
        if (!manifest.fixture_only || manifest.review_status != "CPU_FIXTURE_ONLY")
            fail("manifest is not an authorized CPU_FIXTURE_ONLY input");
    } else {
        if (manifest.fixture_only || manifest.review_status != "LEAD_REVIEWED")
            fail("production strip requires a LEAD_REVIEWED non-fixture manifest");
    }
    if (!lower_hex(manifest.source_checkpoint_sha256, 64))
        fail("source checkpoint SHA-256 is pending or malformed");
    if (manifest.stripped_checkpoint_sha256 != "PENDING_STRIP" &&
        !lower_hex(manifest.stripped_checkpoint_sha256, 64))
        fail("stripped checkpoint SHA-256 is malformed");

    const lm_bridge::Arch& arch = manifest.arch;
    if (arch.d_model <= 0 || arch.n_heads <= 0 || arch.n_layers <= 0 ||
        arch.d_ff <= 0 || arch.k_max <= 0 || arch.max_seq_len <= 0 ||
        manifest.vocab_size <= 0 || manifest.vocab_size > 65536)
        fail("architecture field outside positive contract");
    if (arch.d_model % arch.n_heads != 0)
        fail("d_model is not divisible by n_heads");

    Validated out;
    out.manifest = manifest;
    out.layouts = lm_bridge::derive_layouts(arch, manifest.vocab_size);
    const uint64_t dec = static_cast<uint64_t>(out.layouts.dec.num_params);
    const uint64_t lm = static_cast<uint64_t>(out.layouts.lm.num_params);
    const uint64_t off = static_cast<uint64_t>(out.layouts.lm.off_lm_head);
    const uint64_t tail = lm - dec;
    if (manifest.dec_num_params != dec) fail("decision num_params mismatch");
    if (manifest.lm_num_params != lm) fail("LM num_params mismatch");
    if (manifest.off_lm_head != off || off != dec)
        fail("off_lm_head is not the derived decision tail");
    if (manifest.lm_head_tail_floats != tail)
        fail("LM head tail float count mismatch");

    out.lm_ctx.vocab_size = manifest.vocab_size;
    out.lm_ctx.num_params = lm;
    out.lm_ctx.role_image_sha256 = manifest.role_image_sha256;
    out.lm_ctx.vocab_sha256 = manifest.vocab_sha256;
    out.lm_ctx.allow_pinned_v162_raw = false;
    out.dec_ctx = out.lm_ctx;
    out.dec_ctx.num_params = dec;
    return out;
}

struct StripOutcome {
    lm_bridge::BridgeResult bridge;
    Manifest manifest;
    std::string manifest_sha256;
    std::string source_sha256;
    std::string stripped_sha256;
    uint64_t lm_num_params = 0;
    uint64_t dec_num_params = 0;
    uint64_t off_lm_head = 0;
    uint64_t dropped_tail_floats = 0;
};

inline StripOutcome strip_bytes(
        const std::vector<uint8_t>& manifest_bytes,
        const std::string& expected_manifest_sha256,
        const std::vector<uint8_t>& source_bytes,
        const std::string& expected_arm,
        const std::string& expected_source_job,
        const std::string& expected_training_head, uint64_t expected_seed,
        bool fixture_only) {
    StripOutcome out;
    out.manifest_sha256 = option_roles_detail::sha256_hex(manifest_bytes);
    if (!lower_hex(expected_manifest_sha256, 64) ||
        out.manifest_sha256 != expected_manifest_sha256)
        fail("manifest SHA-256 mismatch");
    const Manifest parsed = parse(manifest_bytes);
    Validated validated = validate_executable(
        parsed, expected_arm, expected_source_job,
        expected_training_head, expected_seed, fixture_only);
    out.manifest = validated.manifest;

    out.source_sha256 = option_roles_detail::sha256_hex(source_bytes);
    if (out.source_sha256 != validated.manifest.source_checkpoint_sha256)
        fail("source checkpoint SHA-256 mismatch");

    if (!lm_bridge::decode_status(source_bytes, validated.lm_ctx))
        fail("source does not decode under the manifest LM context");
    if (lm_bridge::decode_status(source_bytes, validated.dec_ctx))
        fail("source unexpectedly decodes under the decision context");

    out.bridge = lm_bridge::strip_checkpoint(
        source_bytes, validated.lm_ctx, validated.dec_ctx, validated.manifest.arch);
    out.lm_num_params = validated.layouts.lm.num_params;
    out.dec_num_params = validated.layouts.dec.num_params;
    out.off_lm_head = validated.layouts.lm.off_lm_head;
    out.dropped_tail_floats = out.lm_num_params - out.dec_num_params;
    if (out.bridge.num_params_src != out.lm_num_params ||
        out.bridge.num_params_dst != out.dec_num_params)
        fail("strip result parameter counts mismatch");

    const auto source_payload = option_roles_detail::decode_checkpoint(
        source_bytes, validated.lm_ctx);
    const auto output_payload = option_roles_detail::decode_checkpoint(
        out.bridge.bytes, validated.dec_ctx);
    const size_t dec_bytes = static_cast<size_t>(out.dec_num_params) * sizeof(float);
    const size_t tail_bytes = static_cast<size_t>(out.dropped_tail_floats) * sizeof(float);
    if (source_payload.size != dec_bytes + tail_bytes ||
        output_payload.size != dec_bytes ||
        source_payload.size - output_payload.size != tail_bytes)
        fail("strip payload/tail sizes mismatch");
    if (dec_bytes && std::memcmp(output_payload.data, source_payload.data, dec_bytes) != 0)
        fail("strip prefix is not byte-verbatim");
    if (!lm_bridge::decode_status(out.bridge.bytes, validated.dec_ctx) ||
        lm_bridge::decode_status(out.bridge.bytes, validated.lm_ctx))
        fail("strip output cross-context acceptance matrix mismatch");

    out.stripped_sha256 = option_roles_detail::sha256_hex(out.bridge.bytes);
    return out;
}

}  // namespace lm_transfer_manifest
