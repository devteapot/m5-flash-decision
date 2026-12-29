// Actual-size O4 synthetic fixture generator (CPU host only).
//
// Uses the production param_init::fill_host_params/layout and
// option_roles_detail::encode_checkpoint/decode_checkpoint at the exact Line-3
// V16645 d512/H16/L4/ff2048/K8/T1024 architecture. The test-only attach in
// tools/lm_attach_fixture.h constructs a synthetic LM checkpoint from a fresh
// decision initialization; an independent direct LM initialization must match
// it byte-for-byte. No real checkpoint, vocab file, dataset, OD, GPU, provider,
// or production attach path is used.
//
// Usage: lm_strip_fixture_gen gen EMPTY_OUTPUT_DIRECTORY

#include "src/lm_bridge.h"
#include "src/param_init.h"
#include "tools/lm_attach_fixture.h"

#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kVocab = 16645;
constexpr uint64_t kSeed = 42;
constexpr uint64_t kDecisionParams = 23018496;
constexpr uint64_t kLmParams = 31540736;
constexpr uint64_t kTailFloats = 8522240;
const lm_bridge::Arch kArch{512, 16, 4, 2048, 8, 1024};
const char* kRoleSha = "87aad0be8a3be488e8333f13ec080a2eaf4350ae6e4a7d21dd7c823c91571b57";
const char* kVocabSha = "2bdb3d883edcf047974ef3081678ca983a14327c6a3a5770ff80c5703698679c";

void check(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error("lm_strip_fixture_gen: " + message);
}

option_roles_detail::CheckpointContext context(uint64_t num_params) {
    option_roles_detail::CheckpointContext ctx;
    ctx.vocab_size = kVocab;
    ctx.num_params = num_params;
    ctx.role_image_sha256 = kRoleSha;
    ctx.vocab_sha256 = kVocabSha;
    ctx.allow_pinned_v162_raw = false;
    return ctx;
}

ModelConfig field_default_decision_config() {
    ModelConfig cfg;  // lm_mode is deliberately left at its field default.
    cfg.vocab_size = kVocab;
    cfg.d_model = kArch.d_model;
    cfg.n_heads = kArch.n_heads;
    cfg.n_layers = kArch.n_layers;
    cfg.d_ff = kArch.d_ff;
    cfg.k_max = kArch.k_max;
    cfg.max_seq_len = kArch.max_seq_len;
    return cfg;
}

std::vector<uint8_t> make_decision_reference(
        const lm_bridge::LayoutPair& pair,
        const option_roles_detail::CheckpointContext& dec_ctx) {
    const ModelConfig field_default = field_default_decision_config();
    const ModelConfig explicit_zero = lm_bridge::config_for(kArch, kVocab, 0);
    check(field_default.lm_mode == 0 && explicit_zero.lm_mode == 0,
          "decision lm_mode default/explicit zero mismatch");
    std::vector<float> from_field_default;
    std::vector<float> from_explicit_zero;
    param_init::fill_host_params(
        field_default, pair.dec, kSeed, from_field_default);
    param_init::fill_host_params(
        explicit_zero, pair.dec, kSeed, from_explicit_zero);
    check(from_field_default == from_explicit_zero,
          "field-default vs explicit-zero host init differs");
    const std::vector<uint8_t> bytes_field_default =
        option_roles_detail::encode_checkpoint(
            dec_ctx, from_field_default.data(),
            from_field_default.size() * sizeof(float));
    const std::vector<uint8_t> bytes_explicit_zero =
        option_roles_detail::encode_checkpoint(
            dec_ctx, from_explicit_zero.data(),
            from_explicit_zero.size() * sizeof(float));
    check(bytes_field_default == bytes_explicit_zero,
          "field-default vs explicit-zero checkpoint bytes differ");
    return bytes_field_default;
}

std::vector<uint8_t> make_direct_lm(
        const lm_bridge::LayoutPair& pair,
        const option_roles_detail::CheckpointContext& lm_ctx) {
    const ModelConfig cfg = lm_bridge::config_for(kArch, kVocab, 1);
    std::vector<float> params;
    param_init::fill_host_params(cfg, pair.lm, kSeed, params);
    return option_roles_detail::encode_checkpoint(
        lm_ctx, params.data(), params.size() * sizeof(float));
}

void write_oexcl_0600(const std::string& path, const std::vector<uint8_t>& bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
    if (fd < 0)
        throw std::runtime_error("lm_strip_fixture_gen: O_EXCL create failed: " +
                                 std::string(std::strerror(errno)));
    size_t offset = 0;
    bool ok = true;
    while (offset < bytes.size()) {
        const ssize_t written = ::write(fd, bytes.data() + offset, bytes.size() - offset);
        if (written < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (written == 0) {
            ok = false;
            break;
        }
        offset += static_cast<size_t>(written);
    }
    if (::close(fd) != 0) ok = false;
    if (!ok) {
        ::unlink(path.c_str());
        throw std::runtime_error("lm_strip_fixture_gen: output write/close failed");
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3 || std::string(argv[1]) != "gen")
            throw std::runtime_error("usage: lm_strip_fixture_gen gen EMPTY_OUTPUT_DIRECTORY");
        const std::string dir = argv[2];
        const std::string source_path = dir + "/lm-source.bin";
        const std::string decision_path = dir + "/decision-reference.bin";
        if (file_exists(source_path) || file_exists(decision_path))
            throw std::runtime_error("lm_strip_fixture_gen: output already exists");

        const lm_bridge::LayoutPair pair = lm_bridge::derive_layouts(kArch, kVocab);
        check(static_cast<uint64_t>(pair.dec.num_params) == kDecisionParams,
              "decision layout count mismatch");
        check(static_cast<uint64_t>(pair.lm.num_params) == kLmParams,
              "LM layout count mismatch");
        check(static_cast<uint64_t>(pair.lm.off_lm_head) == kDecisionParams,
              "off_lm_head tail mismatch");
        check(static_cast<uint64_t>(pair.lm.num_params - pair.dec.num_params) == kTailFloats,
              "LM tail count mismatch");
        const auto dec_ctx = context(kDecisionParams);
        const auto lm_ctx = context(kLmParams);

        const std::vector<uint8_t> decision_bytes =
            make_decision_reference(pair, dec_ctx);
        const lm_bridge::BridgeResult attached =
            lm_attach_fixture::attach_checkpoint(
                decision_bytes, dec_ctx, lm_ctx, kArch, kSeed);
        const std::vector<uint8_t>& source_bytes = attached.bytes;
        const std::vector<uint8_t> direct_lm_bytes = make_direct_lm(pair, lm_ctx);
        check(source_bytes == direct_lm_bytes,
              "test-only attach differs from direct production LM init");
        check(lm_bridge::decode_status(source_bytes, lm_ctx) &&
                  !lm_bridge::decode_status(source_bytes, dec_ctx),
              "synthetic LM source cross-context matrix mismatch");
        check(lm_bridge::decode_status(decision_bytes, dec_ctx) &&
                  !lm_bridge::decode_status(decision_bytes, lm_ctx),
              "decision reference cross-context matrix mismatch");

        write_oexcl_0600(source_path, source_bytes);
        write_oexcl_0600(decision_path, decision_bytes);
        std::cout << "LM_STRIP_FIXTURE_GEN_OK\n"
                  << "vocab_size=" << kVocab << "\n"
                  << "arch=d512,H16,L4,ff2048,K8,T1024,lm1\n"
                  << "seed=" << kSeed << "\n"
                  << "lm_num_params=" << pair.lm.num_params << "\n"
                  << "dec_num_params=" << pair.dec.num_params << "\n"
                  << "off_lm_head=" << pair.lm.off_lm_head << "\n"
                  << "dropped_tail_floats=" << (pair.lm.num_params - pair.dec.num_params) << "\n"
                  << "role_image_sha256=" << kRoleSha << "\n"
                  << "vocab_sha256=" << kVocabSha << "\n"
                  << "source_sha256=" << option_roles_detail::sha256_hex(source_bytes) << "\n"
                  << "decision_reference_sha256="
                  << option_roles_detail::sha256_hex(decision_bytes) << "\n"
                  << "production_fill_host_params=PASS\n"
                  << "production_encode_decode=PASS\n"
                  << "default_off_field_vs_explicit_zero=PASS\n"
                  << "default_off_checkpoint_byte_identity=PASS\n"
                  << "attach_direct_lm_byte_identity=PASS\n"
                  << "source_lm_decode=PASS source_decision_reject=PASS\n"
                  << "reference_decision_decode=PASS reference_lm_reject=PASS\n"
                  << "tiny_synthetic_fixture=1\n"
                  << "real_checkpoint_used=0\n"
                  << "od_used=0 gpu_used=0\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << "\n";
        return 1;
    }
}
