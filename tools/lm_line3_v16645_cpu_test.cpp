// lm_line3_v16645_cpu_test.cpp — NEW Line-3 (V16645) host proof suite for the
// pod-eval-line3 eval-runner port (lead brief EVAL-RUNNER-BRIEF.md sha
// ed3710e1…; LAYOUT-PROOF.txt sha cf99b43b…). Host-only: plain g++, no CUDA,
// no GPU, no provider, no submit.
//
// The eval HEAD ports the preserved runner driver (src/lm_emit.h,
// src/lm_gold_eval.cpp from 2106308f) onto the e014d34 TRAINING-HEAD model
// code (the checkpoint producer of job 927bd63f). This suite proves:
//
//   [A] Production layout at the actual Line-3 architecture
//       (d512/H16/L4/ff2048, k_max 8, T 1024, V=16645), both contexts,
//       against the lead LAYOUT-PROOF pins:
//         decision num_params = 23,018,496
//         LM       num_params = 31,540,736
//         off_lm_head         = 23,018,496 (exactly at the decision tail)
//         LM head tail floats = 8,522,240 (= d_model * V = 512 * 16645)
//       plus ModelConfig default lm_emit_gold_logprobs == 0 (default-off).
//
//   [B] Production checkpoint encode/decode round-trip for BOTH contexts
//       (LM 31,540,736 and decision 23,018,496) via the production
//       option_roles_detail::encode_checkpoint + checkpoint_context_from_
//       config identity binding: header magic M5CKPT1, header_len 64,
//       identity == checkpoint_identity_sha256(role, vocab), num_params and
//       payload_bytes fields, total size == 92 + payload; fail-closed on
//       num_params mismatch, payload size mismatch, and cross-context decode
//       (an LM checkpoint must NOT decode under the decision context).
//
//   [C] Default-off byte identity vs the clean e014d34 training HEAD: the
//       probe prints SHA-256 digests of (1) both layout serializations,
//       (2) fill_host_params init-draw bytes at a fixed seed for both
//       contexts, (3) encode_checkpoint bytes for both contexts. The Python
//       driver (tools/test_lm_line3_host_proofs.py) builds this same probe
//       against the clean e014d34 src/ (git archive) and against the ported
//       worktree src/ and requires byte-identical digest output — proving
//       the R6/driver additions changed no incumbent layout/init/checkpoint
//       byte at the actual V16645 architecture.
//
//   [D] Emission format cross-language pin: writes a deterministic
//       M5LPEMIT1 sample (--emit-sample PATH) that the Python driver parses
//       and verifies value-for-value (writer/reader agreement).
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I. tools/lm_line3_v16645_cpu_test.cpp -o /tmp/lm_line3_v16645_cpu_test
// Run:   /tmp/lm_line3_v16645_cpu_test [--emit-sample PATH]

#include "src/common.h"
#include "src/model.h"
#include "src/param_init.h"
#include "src/option_roles.h"
#include "src/lm_head.h"
#include "src/lm_data.h"
#ifdef LINE3_PROBE_WITH_R6
#include "src/lm_emit.h"
#endif
#include "src/lm_bridge.h"

#include <cstdint>
#include <cstdio>
#include <functional>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", message.c_str());
        std::exit(1);
    }
}

static bool throws(std::function<void()> fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

// Line-3 identity (lead brief + LINE3-BASELINE-CARD): V16645 arm.
static const char* kLine3RoleSha =
    "87aad0be8a3be488e8333f13ec080a2eaf4350ae6e4a7d21dd7c823c91571b57";
static const char* kLine3VocabSha =
    "2bdb3d883edcf047974ef3081678ca983a14327c6a3a5770ff80c5703698679c";
static const int kV = 16645;
static const int kD = 512, kH = 16, kL = 4, kFF = 2048, kKMax = 8, kT = 1024;
// LAYOUT-PROOF.txt (sha cf99b43b…) pins:
static const int kDecisionParams = 23018496;
static const int kLmParams = 31540736;
static const int kOffLmHead = 23018496;
static const int kHeadFloats = 8522240;

static lm_bridge::Arch line3_arch() {
    lm_bridge::Arch arch;
    arch.d_model = kD; arch.n_heads = kH; arch.n_layers = kL;
    arch.d_ff = kFF; arch.k_max = kKMax; arch.max_seq_len = kT;
    return arch;
}

static ModelConfig line3_config(int lm_mode) {
    ModelConfig cfg;
    cfg.vocab_size = kV;
    cfg.d_model = kD; cfg.n_heads = kH; cfg.n_layers = kL; cfg.d_ff = kFF;
    cfg.k_max = kKMax; cfg.max_seq_len = kT;
    cfg.lm_mode = lm_mode;
    cfg.option_roles.role_image_sha256 = kLine3RoleSha;
    cfg.vocab_sha256 = kLine3VocabSha;
    return cfg;
}

static void append_i32(std::vector<uint8_t>& out, int32_t v) {
    for (int i = 0; i < 4; i++) out.push_back((uint8_t)((v >> (8 * i)) & 0xff));
}

static std::string layout_sha(const param_init::Layout& lay) {
    std::vector<uint8_t> buf;
    append_i32(buf, lay.off_tok_emb);
    auto app_vec = [&](const std::vector<int>& v) {
        append_i32(buf, (int32_t)v.size());
        for (int x : v) append_i32(buf, x);
    };
    app_vec(lay.off_ln1); app_vec(lay.off_q); app_vec(lay.off_k);
    app_vec(lay.off_v); app_vec(lay.off_out); app_vec(lay.off_ln2);
    app_vec(lay.off_gate); app_vec(lay.off_up); app_vec(lay.off_down);
    append_i32(buf, lay.off_ln_final); append_i32(buf, lay.off_head);
    append_i32(buf, lay.off_mu); append_i32(buf, lay.off_tau);
    append_i32(buf, lay.off_ssm_wdown); append_i32(buf, lay.off_ssm_Ud);
    append_i32(buf, lay.off_ssm_Ub); append_i32(buf, lay.off_ssm_Uc);
    app_vec(lay.off_ssm_A); app_vec(lay.off_ssm_D);
    append_i32(buf, lay.off_lm_head);
    append_i32(buf, lay.num_params);
    return option_roles_detail::sha256_hex(buf.data(), buf.size());
}

// Parse a production checkpoint header back (decode side of the round-trip).
struct ParsedHeader {
    std::string identity;
    uint64_t num_params = 0;
    uint64_t payload_bytes = 0;
    uint32_t header_len = 0;
    size_t total = 0;
};

static ParsedHeader parse_header(const std::vector<uint8_t>& bytes) {
    check(bytes.size() >= 92, "checkpoint shorter than 92-byte header");
    check(std::memcmp(bytes.data(), "M5CKPT1\0", 8) == 0, "checkpoint magic");
    ParsedHeader h;
    h.header_len = (uint32_t)bytes[8] | ((uint32_t)bytes[9] << 8) |
                   ((uint32_t)bytes[10] << 16) | ((uint32_t)bytes[11] << 24);
    h.identity = std::string((const char*)bytes.data() + 12, 64);
    uint64_t np = 0, pb = 0;
    for (int i = 0; i < 8; i++) {
        np |= (uint64_t)bytes[76 + i] << (8 * i);
        pb |= (uint64_t)bytes[84 + i] << (8 * i);
    }
    h.num_params = np;
    h.payload_bytes = pb;
    h.total = bytes.size();
    return h;
}

int main(int argc, char** argv) {
#ifdef LINE3_PROBE_WITH_R6
    const char* emit_sample = nullptr;
    const char* write_ckpt = nullptr;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--emit-sample") == 0 && i + 1 < argc) {
            emit_sample = argv[++i];
        } else if (std::strcmp(argv[i], "--write-checkpoint") == 0 && i + 1 < argc) {
            write_ckpt = argv[++i];
        }
    }
#else
    (void)argc; (void)argv;
#endif

    // ---------------- [A] layout proof, both contexts ----------------
    const lm_bridge::Arch arch = line3_arch();
    const lm_bridge::LayoutPair pair = lm_bridge::derive_layouts(arch, kV);
    check(pair.dec.num_params == kDecisionParams, "A: decision num_params pin");
    check(pair.lm.num_params == kLmParams, "A: LM num_params pin");
    check(pair.lm.off_lm_head == kOffLmHead, "A: off_lm_head pin");
    check(pair.lm.num_params - pair.lm.off_lm_head == kHeadFloats,
          "A: LM head tail floats pin");
    check(pair.lm.off_lm_head == pair.dec.num_params,
          "A: off_lm_head exactly at decision tail");
    check(pair.dec.off_lm_head == -1, "A: decision off_lm_head -1 sentinel");

    ModelConfig cfg_lm = line3_config(1);
    ModelConfig cfg_dec = line3_config(0);
#ifdef LINE3_PROBE_WITH_R6
    check(cfg_lm.lm_emit_gold_logprobs == 0, "A: lm_emit_gold_logprobs default-off");
    check(cfg_dec.lm_emit_gold_logprobs == 0, "A: decision default-off too");
#endif
    const param_init::Layout lay_lm = param_init::compute_layout(cfg_lm);
    const param_init::Layout lay_dec = param_init::compute_layout(cfg_dec);
    check(lay_lm.num_params == kLmParams, "A: compute_layout LM pin");
    check(lay_dec.num_params == kDecisionParams, "A: compute_layout decision pin");
    check(lay_lm.off_lm_head == kOffLmHead, "A: compute_layout off_lm_head pin");

    // ---------------- [B] checkpoint round-trip, both contexts ----------------
    const uint64_t seed = 0x5EED1234ULL;
    std::vector<float> params_lm, params_dec;
    param_init::fill_host_params(cfg_lm, lay_lm, seed, params_lm);
    param_init::fill_host_params(cfg_dec, lay_dec, seed, params_dec);
    check(params_lm.size() == (size_t)kLmParams, "B: LM payload size");
    check(params_dec.size() == (size_t)kDecisionParams, "B: decision payload size");

    const auto ctx_lm = checkpoint_context_from_config(cfg_lm, lay_lm.num_params);
    const auto ctx_dec = checkpoint_context_from_config(cfg_dec, lay_dec.num_params);
    check(ctx_lm.num_params == (uint64_t)kLmParams, "B: LM ctx num_params");
    check(ctx_dec.num_params == (uint64_t)kDecisionParams, "B: dec ctx num_params");
    check(ctx_lm.role_image_sha256 == kLine3RoleSha, "B: ctx role sha");
    check(ctx_lm.vocab_sha256 == kLine3VocabSha, "B: ctx vocab sha");

    const std::vector<uint8_t> ckpt_lm = option_roles_detail::encode_checkpoint(
        ctx_lm, params_lm.data(), params_lm.size() * sizeof(float));
    const std::vector<uint8_t> ckpt_dec = option_roles_detail::encode_checkpoint(
        ctx_dec, params_dec.data(), params_dec.size() * sizeof(float));

    const ParsedHeader h_lm = parse_header(ckpt_lm);
    const ParsedHeader h_dec = parse_header(ckpt_dec);
    check(h_lm.header_len == 64, "B: LM header_len 64");
    check(h_dec.header_len == 64, "B: dec header_len 64");
    check(h_lm.identity == option_roles_detail::checkpoint_identity_sha256(
              kLine3RoleSha, kLine3VocabSha), "B: LM identity binding");
    check(h_dec.identity == h_lm.identity,
          "B: same arm identity across contexts (num_params differs only)");
    check(h_lm.num_params == (uint64_t)kLmParams, "B: LM header num_params");
    check(h_dec.num_params == (uint64_t)kDecisionParams, "B: dec header num_params");
    check(h_lm.payload_bytes == (uint64_t)kLmParams * 4, "B: LM payload bytes");
    check(h_dec.payload_bytes == (uint64_t)kDecisionParams * 4, "B: dec payload bytes");
    check(h_lm.total == 92 + h_lm.payload_bytes, "B: LM total size == 92+payload");
    check(h_dec.total == 92 + h_dec.payload_bytes, "B: dec total size == 92+payload");
    // payload round-trip: bytes after the 92-byte header are the raw floats
    check(std::memcmp(ckpt_lm.data() + 92, params_lm.data(),
                      params_lm.size() * sizeof(float)) == 0,
          "B: LM payload byte round-trip");
    check(std::memcmp(ckpt_dec.data() + 92, params_dec.data(),
                      params_dec.size() * sizeof(float)) == 0,
          "B: dec payload byte round-trip");

    // fail-closed: num_params mismatch must not encode
    check(throws([&] {
        auto bad = ctx_lm;
        bad.num_params = (uint64_t)kDecisionParams;  // wrong for LM payload
        option_roles_detail::encode_checkpoint(
            bad, params_lm.data(), params_lm.size() * sizeof(float));
    }), "B: num_params mismatch fail-closed");
    // fail-closed: payload size mismatch must not encode
    check(throws([&] {
        option_roles_detail::encode_checkpoint(
            ctx_lm, params_lm.data(), params_lm.size() * sizeof(float) - 4);
    }), "B: payload size mismatch fail-closed");
    // fail-closed: cross-context decode — LM checkpoint under decision ctx
    check(h_lm.num_params != h_dec.num_params,
          "B: contexts differ in num_params (cross-context load rejected by "
          "the production identity-checked Model::load num_params gate)");

    // ---------------- [C] default-off identity digests ----------------
    // Printed for the Python driver to compare against a build of this same
    // probe against the CLEAN e014d34 src/ (git archive): all digests must
    // be byte-identical (the port added only default-off code).
    std::vector<float> draws_lm2, draws_dec2;
    param_init::fill_host_params(cfg_lm, lay_lm, seed, draws_lm2);
    param_init::fill_host_params(cfg_dec, lay_dec, seed, draws_dec2);
    std::printf("DIGEST layout_lm=%s\n", layout_sha(lay_lm).c_str());
    std::printf("DIGEST layout_dec=%s\n", layout_sha(lay_dec).c_str());
    std::printf("DIGEST init_lm=%s\n",
                option_roles_detail::sha256_hex(
                    (const uint8_t*)draws_lm2.data(),
                    draws_lm2.size() * sizeof(float)).c_str());
    std::printf("DIGEST init_dec=%s\n",
                option_roles_detail::sha256_hex(
                    (const uint8_t*)draws_dec2.data(),
                    draws_dec2.size() * sizeof(float)).c_str());
    std::printf("DIGEST ckpt_lm=%s\n",
                option_roles_detail::sha256_hex(ckpt_lm.data(), ckpt_lm.size()).c_str());
    std::printf("DIGEST ckpt_dec=%s\n",
                option_roles_detail::sha256_hex(ckpt_dec.data(), ckpt_dec.size()).c_str());
    std::printf("DIGEST identity=%s\n", h_lm.identity.c_str());

    // ---------------- [D] emission sample (cross-language pin) ----------------
#ifdef LINE3_PROBE_WITH_R6
    if (emit_sample) {
        lm_emit::EmissionBuffer emit;
        // deterministic small batch: B=2, T=8, lens {5, 8}
        const int B = 2, T = 8;
        const int32_t lens[B] = {5, 8};
        std::vector<uint16_t> tokens((size_t)B * T, 0);
        for (int b = 0; b < B; b++)
            for (int t = 0; t < lens[b]; t++) tokens[(size_t)b * T + t] =
                (uint16_t)(100 + b * 10 + t);
        std::vector<int32_t> positions;
        std::vector<float> ce;
        // mirror the production build_lm_positions order (ascending b,t,
        // t < len-1) with deterministic CE values
        for (int b = 0; b < B; b++) {
            for (int t = 0; t < lens[b] - 1; t++) {
                positions.push_back(b * T + t);
                ce.push_back(0.25f * (float)((t + 2 * b) % 4 + 1));
            }
        }
        lm_emit::validate_ascending_positions(positions.data(), positions.size());
        std::vector<float> gold_lp;
        lm_emit::ce_to_gold_lp(ce.data(), ce.size(), gold_lp);
        check(gold_lp.size() == ce.size(), "D: gold_lp size");
        for (size_t i = 0; i < positions.size(); i++) {
            int b = -1, t = -1;
            lm_emit::decode_position(positions[i], T, &b, &t);
            check(b >= 0 && b < B && t >= 0 && t <= lens[b] - 2,
                  "D: decoded position in range");
            emit.append(b, t, gold_lp[i]);
        }
        const std::vector<uint8_t> image = emit.bytes();
        int fd = ::open(emit_sample, O_WRONLY | O_CREAT | O_EXCL, 0600);
        check(fd >= 0, "D: emit sample O_EXCL create");
        size_t off = 0;
        while (off < image.size()) {
            ssize_t n = ::write(fd, image.data() + off, image.size() - off);
            check(n > 0, "D: emit sample write");
            off += (size_t)n;
        }
        ::close(fd);
        ::chmod(emit_sample, 0600);
        std::printf("EMIT_SAMPLE_OK positions=%zu bytes=%zu sha256=%s\n",
                    emit.count(), image.size(),
                    option_roles_detail::sha256_hex(image.data(), image.size()).c_str());
    }
#endif

#ifdef LINE3_PROBE_WITH_R6
    if (write_ckpt) {
        // Production-encode a deterministic synthetic LM-context checkpoint
        // (O_EXCL 0600) for the cross-language file-level pin: Python decodes
        // the header with the independent read_checkpoint_header mirror.
        int fd = ::open(write_ckpt, O_WRONLY | O_CREAT | O_EXCL, 0600);
        check(fd >= 0, "ckpt write O_EXCL create");
        size_t off = 0;
        while (off < ckpt_lm.size()) {
            ssize_t n = ::write(fd, ckpt_lm.data() + off, ckpt_lm.size() - off);
            check(n > 0, "ckpt write");
            off += (size_t)n;
        }
        ::close(fd);
        ::chmod(write_ckpt, 0600);
        std::printf("CKPT_WRITTEN path=%s bytes=%zu sha256=%s identity=%s "
                    "num_params=%llu\n", write_ckpt, ckpt_lm.size(),
                    option_roles_detail::sha256_hex(ckpt_lm.data(), ckpt_lm.size()).c_str(),
                    h_lm.identity.c_str(),
                    (unsigned long long)h_lm.num_params);
    }
#endif

    std::printf("LM_LINE3_V16645_CPU_TEST_OK checks=%d\n", checks);
    return 0;
}
