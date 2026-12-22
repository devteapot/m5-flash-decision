// CPU-only expanded-role and checkpoint-contract tests.
// Built and driven by test_expanded_infrastructure.py; no CUDA/device is used.

#include "src/model.h"

#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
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

// Independent host arithmetic for the canonical d=128, ff=512, L=4, K=8
// layout walked by CudaModel::init. This is a test oracle, not a replacement
// for the CUDA init offset walk.
uint64_t canonical_num_params(int vocab_size) {
    const uint64_t d = 128;
    const uint64_t ff = 512;
    const uint64_t layers = 4;
    const uint64_t k_max = 8;
    const uint64_t per_layer = 2 * d + 4 * d * d + 3 * d * ff;
    return (uint64_t)vocab_size * d + layers * per_layer + 3 * d + d * k_max;
}

void store_u64(std::vector<uint8_t>& data, size_t offset, uint64_t value) {
    for (int i = 0; i < 8; i++) data[offset + (size_t)i] = (uint8_t)(value >> (8 * i));
}

std::vector<uint8_t> make_legacy_v1(const std::string& fingerprint,
                                    uint64_t num_params,
                                    const void* payload,
                                    size_t payload_bytes) {
    std::vector<uint8_t> out;
    out.insert(out.end(), roles::kLegacyCheckpointMagicV1.begin(),
               roles::kLegacyCheckpointMagicV1.end());
    roles::append_u32(out, 64);
    out.insert(out.end(), fingerprint.begin(), fingerprint.end());
    roles::append_u64(out, num_params);
    roles::append_u64(out, payload_bytes);
    const uint8_t* bytes = (const uint8_t*)payload;
    if (payload_bytes) out.insert(out.end(), bytes, bytes + payload_bytes);
    return out;
}

void self_test() {
    check(std::string(roles::kLegacyV162VocabSha256) ==
              "6694770a6dc46ea67fb407b25598acbf9bf65e2e48755c7da209eda9d036ab9a",
          "pinned V162 vocab SHA256 constant");
    check(std::string(roles::kLegacyV162RoleImageSha256) ==
              "95b408ac11581e3bce3416ae2b1f02c5f29ce1d3ef87d9073e809e9bbd4066e4",
          "pinned V162 role-image SHA256 constant");
    check(canonical_num_params(162) == 1071744ULL, "canonical V162 num_params");
    check(canonical_num_params(180) == 1074048ULL, "canonical V180 num_params");
    check(canonical_num_params(34282) == 5439104ULL, "canonical V34282 num_params");
    check(roles::checked_checkpoint_payload_size(canonical_num_params(162)) == 4286976ULL,
          "V162 payload bytes");
    check(roles::checked_checkpoint_payload_size(canonical_num_params(180)) == 4296192ULL,
          "V180 payload bytes");
    check(roles::checked_checkpoint_payload_size(canonical_num_params(34282)) == 21756416ULL,
          "V34282 payload bytes");

    const std::string fingerprint(64, 'a');
    const std::string vocab_sha256(64, '1');
    const std::string wrong_vocab_sha256(64, '2');
    const std::array<float, 3> payload = {1.0f, 2.0f, 3.0f};
    const auto encoded = roles::encode_checkpoint(
        fingerprint, vocab_sha256, payload.size(), payload.data(), sizeof(payload));
    const std::string binding = roles::checkpoint_binding_sha256(fingerprint, vocab_sha256);
    check(binding == "33f3146c87851c055324bfe675e9092067bacdc077192664884d46dd50d57495",
          "domain-separated binding known answer");
    check(roles::kCheckpointHeaderSize == 92, "M5CKPT2 header constant is 92 bytes");
    check(encoded.size() == roles::kCheckpointHeaderSize + sizeof(payload),
          "M5CKPT2 header is 92 bytes");
    check(std::equal(roles::kCheckpointMagic.begin(), roles::kCheckpointMagic.end(),
                     encoded.begin()),
          "M5CKPT2 magic bytes");
    check(roles::read_u32(encoded, 8) == 64, "binding hash width header");
    check(std::string((const char*)encoded.data() + 12, 64) == binding,
          "domain-separated binding header bytes");
    check(roles::read_u64(encoded, 76) == payload.size(), "num_params header");
    check(roles::read_u64(encoded, 84) == sizeof(payload), "payload-size header");

    const auto decoded = roles::decode_checkpoint(
        encoded, fingerprint, vocab_sha256, payload.size(), false);
    check(!decoded.legacy_raw && !decoded.legacy_role_only &&
              decoded.size == sizeof(payload) &&
              std::memcmp(decoded.data, payload.data(), sizeof(payload)) == 0,
          "checkpoint round-trip payload");

    expect_throw([&] {
        (void)roles::encode_checkpoint(std::string(63, 'a'), vocab_sha256, 3, payload.data(), 12);
    }, "short fingerprint rejected");
    expect_throw([&] {
        (void)roles::encode_checkpoint(std::string(64, 'A'), vocab_sha256, 3, payload.data(), 12);
    }, "uppercase fingerprint rejected");
    expect_throw([&] {
        (void)roles::encode_checkpoint(fingerprint, std::string(63, '1'), 3, payload.data(), 12);
    }, "short vocab SHA256 rejected");
    expect_throw([&] {
        (void)roles::encode_checkpoint(fingerprint, std::string(64, 'A'), 3, payload.data(), 12);
    }, "uppercase vocab SHA256 rejected");
    expect_throw([&] {
        (void)roles::encode_checkpoint(fingerprint, vocab_sha256, 3, payload.data(), 8);
    }, "encode parameter/payload mismatch rejected");
    expect_throw([&] {
        (void)roles::encode_checkpoint(fingerprint, vocab_sha256, 3, nullptr, 12);
    }, "null payload rejected");

    std::string wrong_fingerprint = fingerprint;
    wrong_fingerprint[0] = 'b';
    expect_throw([&] {
        (void)roles::decode_checkpoint(encoded, wrong_fingerprint, vocab_sha256, 3, false);
    }, "wrong checkpoint fingerprint rejected");
    expect_throw([&] {
        (void)roles::decode_checkpoint(encoded, fingerprint, wrong_vocab_sha256, 3, false);
    }, "same role with different vocab SHA256 rejected");
    expect_throw([&] {
        (void)roles::decode_checkpoint(encoded, fingerprint, vocab_sha256, 4, false);
    }, "wrong checkpoint parameter count rejected");
    auto truncated = encoded;
    truncated.pop_back();
    expect_throw([&] {
        (void)roles::decode_checkpoint(truncated, fingerprint, vocab_sha256, 3, false);
    }, "truncated checkpoint payload rejected");
    auto trailing = encoded;
    trailing.push_back(0);
    expect_throw([&] {
        (void)roles::decode_checkpoint(trailing, fingerprint, vocab_sha256, 3, false);
    }, "trailing checkpoint bytes rejected");
    auto bad_payload_size = encoded;
    store_u64(bad_payload_size, 84, sizeof(payload) + 4);
    expect_throw([&] {
        (void)roles::decode_checkpoint(bad_payload_size, fingerprint, vocab_sha256, 3, false);
    }, "header payload-size mismatch rejected");
    auto bad_fingerprint_size = encoded;
    bad_fingerprint_size[8] = 63;
    expect_throw([&] {
        (void)roles::decode_checkpoint(bad_fingerprint_size, fingerprint, vocab_sha256, 3, false);
    }, "malformed fingerprint width rejected");
    auto bad_binding = encoded;
    bad_binding[12] = 'A';
    expect_throw([&] {
        (void)roles::decode_checkpoint(bad_binding, fingerprint, vocab_sha256, 3, false);
    }, "malformed binding hash rejected");

    const auto legacy_v1 = make_legacy_v1(fingerprint, 3, payload.data(), sizeof(payload));
    expect_throw([&] {
        (void)roles::decode_checkpoint(legacy_v1, fingerprint, vocab_sha256, 3, true);
    }, "non-pinned legacy role-only header rejected despite allowance");
    const auto pinned_v162_v1 = make_legacy_v1(
        roles::kLegacyV162RoleImageSha256, 3, payload.data(), sizeof(payload));
    const auto legacy_v162 = roles::decode_checkpoint(
        pinned_v162_v1, roles::kLegacyV162RoleImageSha256,
        roles::kLegacyV162VocabSha256, 3, true);
    check(legacy_v162.legacy_role_only && !legacy_v162.legacy_raw,
          "pinned V162 role-only legacy control accepted");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            pinned_v162_v1, roles::kLegacyV162RoleImageSha256,
            roles::kLegacyV162VocabSha256, 3, false);
    }, "pinned V162 role-only header rejected without allowance");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            pinned_v162_v1, roles::kLegacyV162RoleImageSha256,
            wrong_vocab_sha256, 3, true);
    }, "pinned V162 role-only header rejected with wrong vocab SHA");

    check(roles::checkpoint_binding_sha256(
              roles::kPinnedV180RoleImageSha256, roles::kPinnedV180VocabSha256) ==
          "ebe938aa85d52cfaeb60d4b778378862cae164ebe25c2c6668e7d0cdfff34124",
          "pinned V180 domain-separated binding known answer");
    const auto pinned_v180_v1 = make_legacy_v1(
        roles::kPinnedV180RoleImageSha256, 3, payload.data(), sizeof(payload));
    const auto legacy_v180 = roles::decode_checkpoint(
        pinned_v180_v1, roles::kPinnedV180RoleImageSha256,
        roles::kPinnedV180VocabSha256, 3, true);
    check(legacy_v180.legacy_role_only && !legacy_v180.legacy_raw,
          "pinned V180 role-only legacy control accepted");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            pinned_v180_v1, roles::kPinnedV180RoleImageSha256,
            wrong_vocab_sha256, 3, true);
    }, "pinned V180 role-only header rejected with wrong vocab SHA");

    const uint64_t legacy_params = canonical_num_params(162);
    std::vector<uint8_t> legacy_raw(roles::checked_checkpoint_payload_size(legacy_params), 0);
    const auto legacy = roles::decode_checkpoint(
        legacy_raw, roles::kLegacyV162RoleImageSha256,
        roles::kLegacyV162VocabSha256, legacy_params, true);
    check(legacy.legacy_raw && legacy.size == legacy_raw.size(),
          "pinned V162 raw checkpoint accepted with exact vocab and role");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            legacy_raw, roles::kLegacyV162RoleImageSha256,
            roles::kLegacyV162VocabSha256, legacy_params, false);
    }, "pinned raw checkpoint rejected without gate");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            legacy_raw, fingerprint, roles::kLegacyV162VocabSha256, legacy_params, true);
    }, "raw checkpoint rejected for non-pinned fingerprint");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            legacy_raw, roles::kLegacyV162RoleImageSha256,
            wrong_vocab_sha256, legacy_params, true);
    }, "raw checkpoint rejected for non-pinned vocab SHA256");
    std::vector<uint8_t> old_layout(4286464ULL, 0);  // REF: 1,071,616 floats.
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            old_layout, roles::kLegacyV162RoleImageSha256,
            roles::kLegacyV162VocabSha256, legacy_params, true);
    }, "old-layout raw checkpoint rejected by current V162 size");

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
    check(meta.vocab_sha256 == expected_vocab_sha256 && cfg.vocab_sha256 == meta.vocab_sha256,
          "C++ expanded vocab file SHA256 match and ModelConfig binding");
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

    const uint64_t num_params = canonical_num_params(cfg.vocab_size);
    const size_t payload_bytes = roles::checked_checkpoint_payload_size(num_params);
    std::vector<float> params((size_t)num_params);
    for (size_t i = 0; i < params.size(); i++) params[i] = (float)((i * 17U) % 31U);
    const auto encoded = roles::encode_checkpoint(
        meta.option_roles.role_image_sha256, meta.vocab_sha256,
        num_params, params.data(), payload_bytes);
    const auto decoded = roles::decode_checkpoint(
        encoded, meta.option_roles.role_image_sha256, meta.vocab_sha256, num_params, false);
    check(!decoded.legacy_raw && decoded.size == payload_bytes &&
              std::memcmp(decoded.data, params.data(), payload_bytes) == 0,
          "expanded checkpoint round-trip");

    std::string wrong_fingerprint = meta.option_roles.role_image_sha256;
    wrong_fingerprint[0] = wrong_fingerprint[0] == '0' ? '1' : '0';
    std::string wrong_vocab_sha256 = meta.vocab_sha256;
    wrong_vocab_sha256[0] = wrong_vocab_sha256[0] == '0' ? '1' : '0';
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            encoded, wrong_fingerprint, meta.vocab_sha256, num_params, false);
    }, "expanded wrong fingerprint rejected");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            encoded, meta.option_roles.role_image_sha256, wrong_vocab_sha256, num_params, false);
    }, "expanded wrong vocab SHA256 rejected");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            encoded, meta.option_roles.role_image_sha256, meta.vocab_sha256,
            num_params + 1, false);
    }, "expanded wrong parameter count rejected");
    auto truncated = encoded;
    truncated.pop_back();
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            truncated, meta.option_roles.role_image_sha256, meta.vocab_sha256, num_params, false);
    }, "expanded truncated payload rejected");
    auto trailing = encoded;
    trailing.push_back(0);
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            trailing, meta.option_roles.role_image_sha256, meta.vocab_sha256, num_params, false);
    }, "expanded trailing payload rejected");
    auto bad_payload_size = encoded;
    store_u64(bad_payload_size, 84, payload_bytes + 4);
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            bad_payload_size, meta.option_roles.role_image_sha256,
            meta.vocab_sha256, num_params, false);
    }, "expanded header payload-size mismatch rejected");
    std::vector<uint8_t> raw(payload_bytes, 0);
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            raw, meta.option_roles.role_image_sha256, meta.vocab_sha256, num_params, false);
    }, "raw expanded checkpoint rejected");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            raw, meta.option_roles.role_image_sha256, meta.vocab_sha256, num_params, true);
    }, "raw expanded checkpoint rejected even with legacy gate requested");

    std::cout << "expanded vocab=" << cfg.vocab_size
              << " num_params=" << num_params
              << " payload_bytes=" << payload_bytes
              << " mask_words=" << image.view.mask_words
              << " fingerprint=" << meta.option_roles.role_image_sha256
              << " vocab_sha256=" << meta.vocab_sha256 << "\n";
    std::cout << "CHECKPOINT_EXPANDED_OK\n";
    return failures == 0 ? 0 : 1;
}

int cross_vocab(const std::string& dir_a, const std::string& dir_b) {
    const MetaInfo a = load_meta(dir_a);
    const MetaInfo b = load_meta(dir_b);
    const ModelConfig cfg_a = model_config_from_meta(a);
    const ModelConfig cfg_b = model_config_from_meta(b);
    check(a.option_roles.role_image_sha256 == b.option_roles.role_image_sha256,
          "cross-vocab precondition: identical role fingerprints");
    check(a.vocab_sha256 != b.vocab_sha256,
          "cross-vocab precondition: different vocab file hashes");
    check(cfg_a.vocab_size == cfg_b.vocab_size && cfg_a.k_max == cfg_b.k_max,
          "cross-vocab precondition: identical model shapes");
    const uint64_t num_params = canonical_num_params(cfg_a.vocab_size);
    check(num_params == canonical_num_params(cfg_b.vocab_size),
          "cross-vocab precondition: identical parameter counts");
    std::vector<float> params((size_t)num_params, 0.0f);
    const size_t payload_bytes = roles::checked_checkpoint_payload_size(num_params);
    const auto encoded_a = roles::encode_checkpoint(
        a.option_roles.role_image_sha256, a.vocab_sha256,
        num_params, params.data(), payload_bytes);
    const auto encoded_b = roles::encode_checkpoint(
        b.option_roles.role_image_sha256, b.vocab_sha256,
        num_params, params.data(), payload_bytes);
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            encoded_a, b.option_roles.role_image_sha256, b.vocab_sha256, num_params, false);
    }, "cross-vocab checkpoint rejected");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            encoded_b, a.option_roles.role_image_sha256, a.vocab_sha256, num_params, false);
    }, "reverse cross-vocab checkpoint rejected");
    const auto control = roles::decode_checkpoint(
        encoded_b, b.option_roles.role_image_sha256, b.vocab_sha256, num_params, false);
    check(control.size == payload_bytes && !control.legacy_role_only,
          "same-vocab control accepted");
    const auto legacy_a = make_legacy_v1(
        a.option_roles.role_image_sha256, num_params, params.data(), payload_bytes);
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            legacy_a, a.option_roles.role_image_sha256, a.vocab_sha256, num_params, true);
    }, "non-pinned legacy role-only control rejected");
    expect_throw([&] {
        (void)roles::decode_checkpoint(
            legacy_a, b.option_roles.role_image_sha256, b.vocab_sha256, num_params, true);
    }, "cross-vocab legacy role-only checkpoint rejected");
    std::cout << "cross_vocab role=" << a.option_roles.role_image_sha256
              << " vocab_a=" << a.vocab_sha256
              << " vocab_b=" << b.vocab_sha256 << "\n";
    std::cout << "CROSS_VOCAB_REJECT_OK\n";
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
            return cross_vocab(argv[2], argv[3]);
        std::cerr << "usage: checkpoint_cpu_test self-test | "
                     "expanded DIR EXPECTED_ROLE_SHA256 EXPECTED_VOCAB_FILE_SHA256 | "
                     "cross DIR_A DIR_B\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "unexpected reject: " << error.what() << "\n";
        return 5;
    }
}
