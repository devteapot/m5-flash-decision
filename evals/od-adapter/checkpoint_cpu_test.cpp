// Built and driven by test_expanded_infrastructure.py; no CUDA/device is used.

#include "src/model.h"
#include "src/param_init.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace roles = option_roles_detail;

int failures = 0;

void check(bool condition, const std::string& name) {
    if (condition) {
        std::cout << "ok: " << name << "\n";
    } else {
        std::cerr << "FAIL: " << name << "\n";
        failures++;
    }
}

void expect_throw(const std::function<void()>& fn, const std::string& name) {
    try {
        fn();
        check(false, name + " (did not throw)");
    } catch (const std::exception&) {
        check(true, name);
    }
}

// Independent host arithmetic for the canonical Gem4 d=128, ff=512, L=4,
// K=8, r=32 layout. Layers 0, 1, and 3 are scan layers; layer 2 is full.
uint64_t canonical_num_params(int vocab_size) {
    const int64_t d = 128;
    const int64_t ff = 512;
    const int64_t layers = 4;
    const int64_t k_max = 8;
    const int64_t r = 32;
    const int64_t n_scan = 3;
    const int64_t incumbent = (int64_t)vocab_size * d +
        layers * (2 * d + 4 * d * d + 3 * d * ff) + d + d * k_max + 2 * d;
    const int64_t gem4_delta = -n_scan * 3 * d * d + d * r + 3 * r * d +
        n_scan * 2 * d;
    return (uint64_t)(incumbent + gem4_delta);
}

roles::CheckpointContext make_context(int vocab_size, uint64_t num_params,
                                      const std::string& role,
                                      const std::string& vocab,
                                      bool allow_raw = false) {
    roles::CheckpointContext ctx;
    ctx.vocab_size = vocab_size;
    ctx.num_params = num_params;
    ctx.role_image_sha256 = role;
    ctx.vocab_sha256 = vocab;
    ctx.allow_pinned_v162_raw = allow_raw;
    return ctx;
}

void store_u64(std::vector<uint8_t>& data, size_t offset, uint64_t value) {
    for (int i = 0; i < 8; i++) data[offset + (size_t)i] = (uint8_t)(value >> (8 * i));
}

std::vector<uint8_t> with_header_fingerprint(std::vector<uint8_t> encoded,
                                             const std::string& fingerprint) {
    check(fingerprint.size() == 64 && encoded.size() >= 76,
          "legacy-header test precondition");
    std::copy(fingerprint.begin(), fingerprint.end(), encoded.begin() + 12);
    return encoded;
}

void self_test() {
    check(std::string(roles::kLegacyV162VocabSha256) ==
              "6694770a6dc46ea67fb407b25598acbf9bf65e2e48755c7da209eda9d036ab9a",
          "pinned V162 vocab SHA256 constant");
    check(std::string(roles::kLegacyV162RoleImageSha256) ==
              "95b408ac11581e3bce3416ae2b1f02c5f29ce1d3ef87d9073e809e9bbd4066e4",
          "pinned V162 role-image SHA256 constant");
    check(canonical_num_params(162) == 941440ULL, "canonical Gem4 V162 num_params");
    check(canonical_num_params(180) == 943744ULL, "canonical Gem4 V180 num_params");
    check(canonical_num_params(34282) == 5308800ULL, "canonical Gem4 V34282 num_params");
    check(roles::checked_checkpoint_payload_size(canonical_num_params(162)) == 3765760ULL,
          "Gem4 V162 payload bytes");
    check(roles::checked_checkpoint_payload_size(canonical_num_params(180)) == 3774976ULL,
          "Gem4 V180 payload bytes");
    check(roles::checked_checkpoint_payload_size(canonical_num_params(34282)) == 21235200ULL,
          "Gem4 V34282 payload bytes");
    for (int vocab_size : std::array<int, 3>{162, 180, 34282}) {
        ModelConfig cfg;
        cfg.vocab_size = vocab_size;
        check((uint64_t)param_init::compute_layout(cfg).num_params ==
                  canonical_num_params(vocab_size),
              "real param_init layout matches independent count V=" +
                  std::to_string(vocab_size));
    }

    const std::string role(64, 'a');
    const std::string vocab(64, 'b');
    const std::array<float, 3> payload = {1.0f, 2.0f, 3.0f};
    const auto ctx = make_context(130, payload.size(), role, vocab);
    const auto encoded = roles::encode_checkpoint(ctx, payload.data(), sizeof(payload));
    const std::string identity = roles::checkpoint_identity_sha256(ctx);
    check(identity != role && identity.size() == 64,
          "new checkpoint identity is domain-separated from role image");
    check(encoded.size() == 92 + sizeof(payload), "checkpoint header is 92 bytes");
    check(std::equal(roles::kCheckpointMagic.begin(), roles::kCheckpointMagic.end(),
                     encoded.begin()),
          "checkpoint magic bytes");
    check(roles::read_u32(encoded, 8) == 64, "fingerprint width header");
    check(std::string((const char*)encoded.data() + 12, 64) == identity,
          "bound identity header bytes");
    check(roles::read_u64(encoded, 76) == payload.size(), "num_params header");
    check(roles::read_u64(encoded, 84) == sizeof(payload), "payload-size header");

    const auto decoded = roles::decode_checkpoint(encoded, ctx);
    check(!decoded.legacy_raw && !decoded.legacy_role_only &&
              decoded.size == sizeof(payload) &&
              std::memcmp(decoded.data, payload.data(), sizeof(payload)) == 0,
          "checkpoint round-trip payload");

    auto bad_role = ctx;
    bad_role.role_image_sha256 = std::string(63, 'a');
    expect_throw([&] { (void)roles::encode_checkpoint(bad_role, payload.data(), 12); },
                 "short role identity rejected");
    bad_role = ctx;
    bad_role.role_image_sha256 = std::string(64, 'A');
    expect_throw([&] { (void)roles::encode_checkpoint(bad_role, payload.data(), 12); },
                 "uppercase role identity rejected");
    auto bad_vocab = ctx;
    bad_vocab.vocab_sha256 = std::string(63, 'b');
    expect_throw([&] { (void)roles::encode_checkpoint(bad_vocab, payload.data(), 12); },
                 "short vocab identity rejected");
    expect_throw([&] { (void)roles::encode_checkpoint(ctx, payload.data(), 8); },
                 "encode parameter/payload mismatch rejected");
    expect_throw([&] { (void)roles::encode_checkpoint(ctx, nullptr, 12); },
                 "null payload rejected");

    // Direct regression for the reproduced cross-vocab acceptance: role image,
    // vocab size, and parameter count stay fixed while vocab.json bytes change.
    auto cross_vocab = ctx;
    cross_vocab.vocab_sha256 = std::string(64, 'c');
    expect_throw([&] { (void)roles::decode_checkpoint(encoded, cross_vocab); },
                 "same-role cross-vocab checkpoint rejected");
    auto cross_role = ctx;
    cross_role.role_image_sha256 = std::string(64, 'd');
    expect_throw([&] { (void)roles::decode_checkpoint(encoded, cross_role); },
                 "same-vocab cross-role checkpoint rejected");
    auto wrong_count = ctx;
    wrong_count.num_params = 4;
    expect_throw([&] { (void)roles::decode_checkpoint(encoded, wrong_count); },
                 "wrong checkpoint parameter count rejected");
    auto truncated = encoded;
    truncated.pop_back();
    expect_throw([&] { (void)roles::decode_checkpoint(truncated, ctx); },
                 "truncated checkpoint payload rejected");
    auto trailing = encoded;
    trailing.push_back(0);
    expect_throw([&] { (void)roles::decode_checkpoint(trailing, ctx); },
                 "trailing checkpoint bytes rejected");
    auto bad_payload_size = encoded;
    store_u64(bad_payload_size, 84, sizeof(payload) + 4);
    expect_throw([&] { (void)roles::decode_checkpoint(bad_payload_size, ctx); },
                 "header payload-size mismatch rejected");
    auto bad_fingerprint_size = encoded;
    bad_fingerprint_size[8] = 63;
    expect_throw([&] { (void)roles::decode_checkpoint(bad_fingerprint_size, ctx); },
                 "malformed fingerprint width rejected");

    const auto pinned162 = make_context(162, payload.size(),
                                        roles::kLegacyV162RoleImageSha256,
                                        roles::kLegacyV162VocabSha256);
    const auto encoded162 = roles::encode_checkpoint(pinned162, payload.data(), sizeof(payload));
    const auto role_only162 = with_header_fingerprint(
        encoded162, roles::kLegacyV162RoleImageSha256);
    const auto legacy162 = roles::decode_checkpoint(role_only162, pinned162);
    check(legacy162.legacy_role_only && !legacy162.legacy_raw,
          "exact pinned V162 role-only header accepted and labeled");
    auto cross162 = pinned162;
    cross162.vocab_sha256 = std::string(64, 'c');
    expect_throw([&] { (void)roles::decode_checkpoint(role_only162, cross162); },
                 "V162 role-only header rejected under cross-vocab identity");
    expect_throw([&] { (void)roles::decode_checkpoint(encoded162, cross162); },
                 "new V162 checkpoint rejected under cross-vocab identity");
    auto wrong_size162 = pinned162;
    wrong_size162.vocab_size = 130;
    expect_throw([&] { (void)roles::decode_checkpoint(role_only162, wrong_size162); },
                 "role-only pin requires exact vocab size");

    const std::string v180_role =
        "c37cc58c197fb514d0b9d0527e0c4a6afc3d0435327a984a56b36399ebadf03b";
    const std::string v180_vocab =
        "50ac3558ab206b32ce888828980cfb2cf04277d6d7212fe4c011b28a507677dc";
    const auto pinned180 = make_context(180, payload.size(), v180_role, v180_vocab);
    const auto encoded180 = roles::encode_checkpoint(pinned180, payload.data(), sizeof(payload));
    check(!roles::decode_checkpoint(encoded180, pinned180).legacy_role_only,
          "new V180 identity checkpoint round-trip is not legacy");
    const auto role_only180 = with_header_fingerprint(encoded180, v180_role);
    expect_throw([&] { (void)roles::decode_checkpoint(role_only180, pinned180); },
                 "V180 role-only header rejected; legacy compatibility is V162-only");
    auto nonpinned = ctx;
    const auto nonpinned_role_only = with_header_fingerprint(encoded, role);
    expect_throw([&] { (void)roles::decode_checkpoint(nonpinned_role_only, nonpinned); },
                 "non-pinned role-only header rejected");

    const uint64_t legacy_params = canonical_num_params(162);
    std::vector<uint8_t> legacy_raw(roles::checked_checkpoint_payload_size(legacy_params), 0);
    const auto raw162 = make_context(162, legacy_params,
                                     roles::kLegacyV162RoleImageSha256,
                                     roles::kLegacyV162VocabSha256, true);
    const auto legacy = roles::decode_checkpoint(legacy_raw, raw162);
    check(legacy.legacy_raw && legacy.size == legacy_raw.size(),
          "pinned V162 raw checkpoint accepted only with exact identity and gate");
    auto no_gate = raw162;
    no_gate.allow_pinned_v162_raw = false;
    expect_throw([&] { (void)roles::decode_checkpoint(legacy_raw, no_gate); },
                 "pinned raw checkpoint rejected without gate");
    auto raw_cross = raw162;
    raw_cross.vocab_sha256 = std::string(64, 'c');
    expect_throw([&] { (void)roles::decode_checkpoint(legacy_raw, raw_cross); },
                 "raw checkpoint rejected for cross-vocab identity");
    std::vector<uint8_t> old_layout(4286464ULL, 0);  // Pre-Gem4 REF payload bytes.
    expect_throw([&] { (void)roles::decode_checkpoint(old_layout, raw162); },
                 "pre-Gem4 raw checkpoint rejected by current layout size");

    std::cout << "CHECKPOINT_CPU_OK\n";
}

int expanded_contract(const std::string& dir, const std::string& expected_fingerprint,
                      const std::string& expected_vocab_sha256) {
    const MetaInfo meta = load_meta(dir);
    const ModelConfig cfg = model_config_from_meta(meta);
    const OptionRoleImage image(cfg.option_roles, cfg.vocab_size, cfg.k_max,
                                cfg.sep_id, cfg.decide_id);
    check(meta.option_roles.role_image_sha256 == expected_fingerprint,
          "Python/C++ expanded role fingerprint match");
    check(meta.vocab_sha256 == expected_vocab_sha256 && cfg.vocab_sha256 == expected_vocab_sha256,
          "C++ expanded vocab file SHA256 match and ModelConfig propagation");
    check(cfg.vocab_size == meta.vocab_size && cfg.max_seq_len == meta.max_seq_len &&
              cfg.k_max == meta.k_max && cfg.sep_id == meta.sep_id &&
              cfg.decide_id == meta.decide_id,
          "MetaInfo to ModelConfig expanded fields");
    check(cfg.d_model == 128 && cfg.n_heads == 4 && cfg.n_layers == 4 &&
              cfg.d_ff == 512 && cfg.k_max == 8,
          "canonical architecture test precondition");

    std::vector<uint64_t> expected_mask(((size_t)cfg.vocab_size + 63U) / 64U, 0ULL);
    for (int id : meta.option_roles.numeric_value_ids)
        expected_mask[(size_t)id >> 6] |= 1ULL << (id & 63);
    check(image.numeric_value_mask == expected_mask,
          "expanded numeric mask bits including word boundaries");
    check(image.view.mask_words == (int)expected_mask.size() &&
              image.view.numeric_value_mask == image.numeric_value_mask.data(),
          "expanded numeric mask view");

    const uint64_t num_params = (uint64_t)param_init::compute_layout(cfg).num_params;
    check(num_params == canonical_num_params(cfg.vocab_size),
          "expanded checkpoint uses real Gem4 parameter layout");
    const size_t payload_bytes = roles::checked_checkpoint_payload_size(num_params);
    std::vector<float> params((size_t)num_params);
    for (size_t i = 0; i < params.size(); i++) params[i] = (float)((i * 17U) % 31U);
    const auto ctx = checkpoint_context_from_meta(meta, num_params);
    const auto encoded = roles::encode_checkpoint(ctx, params.data(), payload_bytes);
    const auto decoded = roles::decode_checkpoint(encoded, ctx);
    check(!decoded.legacy_raw && !decoded.legacy_role_only && decoded.size == payload_bytes &&
              std::memcmp(decoded.data, params.data(), payload_bytes) == 0,
          "expanded checkpoint round-trip");

    auto cross_vocab = ctx;
    cross_vocab.vocab_sha256[0] = cross_vocab.vocab_sha256[0] == '0' ? '1' : '0';
    expect_throw([&] { (void)roles::decode_checkpoint(encoded, cross_vocab); },
                 "expanded same-role cross-vocab checkpoint rejected");
    auto cross_role = ctx;
    cross_role.role_image_sha256[0] = cross_role.role_image_sha256[0] == '0' ? '1' : '0';
    expect_throw([&] { (void)roles::decode_checkpoint(encoded, cross_role); },
                 "expanded wrong role identity rejected");
    auto wrong_count = ctx;
    wrong_count.num_params++;
    expect_throw([&] { (void)roles::decode_checkpoint(encoded, wrong_count); },
                 "expanded wrong parameter count rejected");
    auto truncated = encoded;
    truncated.pop_back();
    expect_throw([&] { (void)roles::decode_checkpoint(truncated, ctx); },
                 "expanded truncated payload rejected");
    auto trailing = encoded;
    trailing.push_back(0);
    expect_throw([&] { (void)roles::decode_checkpoint(trailing, ctx); },
                 "expanded trailing payload rejected");
    auto bad_payload_size = encoded;
    store_u64(bad_payload_size, 84, payload_bytes + 4);
    expect_throw([&] { (void)roles::decode_checkpoint(bad_payload_size, ctx); },
                 "expanded header payload-size mismatch rejected");
    std::vector<uint8_t> raw(payload_bytes, 0);
    auto raw_gate = ctx;
    raw_gate.allow_pinned_v162_raw = true;
    expect_throw([&] { (void)roles::decode_checkpoint(raw, raw_gate); },
                 "raw expanded checkpoint rejected even with legacy gate requested");
    const auto role_only = with_header_fingerprint(encoded, meta.option_roles.role_image_sha256);
    expect_throw([&] { (void)roles::decode_checkpoint(role_only, ctx); },
                 "non-pinned expanded role-only header rejected");

    std::cout << "expanded vocab=" << cfg.vocab_size
              << " num_params=" << num_params
              << " payload_bytes=" << payload_bytes
              << " mask_words=" << image.view.mask_words
              << " fingerprint=" << meta.option_roles.role_image_sha256
              << " vocab_sha256=" << meta.vocab_sha256 << "\n";
    std::cout << "CHECKPOINT_EXPANDED_OK\n";
    return failures == 0 ? 0 : 1;
}

int cross_vocab_contract(const std::string& dir_a, const std::string& dir_b) {
    const MetaInfo a = load_meta(dir_a);
    const MetaInfo b = load_meta(dir_b);
    const ModelConfig cfg_a = model_config_from_meta(a);
    const ModelConfig cfg_b = model_config_from_meta(b);
    const uint64_t num_params_a = (uint64_t)param_init::compute_layout(cfg_a).num_params;
    const uint64_t num_params_b = (uint64_t)param_init::compute_layout(cfg_b).num_params;
    const bool compatible = a.vocab_size == b.vocab_size &&
        a.option_roles.role_image_sha256 == b.option_roles.role_image_sha256 &&
        a.vocab_sha256 != b.vocab_sha256 && num_params_a == num_params_b;
    check(compatible,
          "A/B load_meta precondition: same role/size/count, different vocab bytes");
    if (!compatible) return 1;

    std::vector<float> params((size_t)num_params_a, 0.25f);
    const size_t payload_bytes = roles::checked_checkpoint_payload_size(num_params_a);
    const auto ctx_a = checkpoint_context_from_meta(a, num_params_a);
    const auto ctx_b = checkpoint_context_from_meta(b, num_params_b);
    const auto encoded = roles::encode_checkpoint(ctx_a, params.data(), payload_bytes);
    const auto control = roles::decode_checkpoint(encoded, ctx_a);
    check(control.size == payload_bytes &&
              std::memcmp(control.data, params.data(), payload_bytes) == 0,
          "A/A checkpoint control accepted");
    expect_throw([&] { (void)roles::decode_checkpoint(encoded, ctx_b); },
                 "A checkpoint encoded under A rejected end-to-end under B");
    std::cout << "cross_vocab: vocab_sha_differs=1 role_image_matches=1 num_params="
              << num_params_a << " cross_vocab_decode_accepted=0\n";
    std::cout << "CROSS_VOCAB_REJECTED\n";
    return failures == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "self-test") {
            self_test();
            return failures == 0 ? 0 : 1;
        }
        if (argc == 5 && std::string(argv[1]) == "expanded")
            return expanded_contract(argv[2], argv[3], argv[4]);
        if (argc == 4 && std::string(argv[1]) == "cross")
            return cross_vocab_contract(argv[2], argv[3]);
        std::cerr << "usage: checkpoint_cpu_test self-test | "
                     "expanded DIR EXPECTED_ROLE_SHA256 EXPECTED_VOCAB_FILE_SHA256 | "
                     "cross DIR_A DIR_B\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "checkpoint test error: " << e.what() << "\n";
        return 1;
    }
}
