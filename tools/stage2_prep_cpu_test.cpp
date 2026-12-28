// stage2_prep_cpu_test.cpp — host-only Stage-2 prep proof harness
// (seat pod-stage2-prep, HEAD cef509c7dc0a0f60868e3e74164728e45a0b92b7).
//
// Exercises the EXACT production code paths on the REAL verified Stage-1
// artifacts (read-only): no re-implementation, no CUDA, no GPU, no provider.
//
//   src/lm_data.h       load_lm_meta (real pack meta.json + vocab.json)
//   src/model.h         model_config_from_lm_meta, checkpoint_context_from_config
//   src/param_init.h    compute_layout (layout-derived num_params binding)
//   src/option_roles.h  sha256_hex, encode_checkpoint / decode_checkpoint
//   src/lm_bridge.h     strip_checkpoint (lead ruling R3: strip only)
//
// Context derivation mirrors src/train.cpp run_lm_training exactly:
// model_config_from_lm_meta(lm_meta) with d_model/n_heads/n_layers/d_ff
// overridden from argv (k_max/max_seq_len come from the pack meta), then
// param_init::compute_layout — the same layout-derived num_params binding
// CudaModel::load checks (src/model.cu:3573-3580).
//
// Modes (exit 0 = mode goal met; 1 = verification failure; 2 = usage;
// 3 = decode threw where the mode expected success; 4 = SHA pin mismatch):
//   context <shard_dir> <lm|dec> [d_model n_heads n_layers d_ff]
//       Derive the checkpoint context from the REAL pack through production
//       loaders; print vocab/role/num_params/identity pins.
//   verify <shard_dir> <ckpt.bin> <expected_sha256> [arch...]
//       SHA256 the file (production sha256_hex), require the exact pin,
//       then decode under the pack-derived LM context. Prints VERIFY_OK.
//   expect-decode-fail <ckpt.bin> <vocab_size> <num_params> <role_sha> <vocab_sha>
//       Attempt decode under an explicit (wrong) context; exit 0 when it
//       throws (fail-closed negative control), 1 when it decoded.
//   strip <shard_dir> <ckpt.bin> <out.bin> [arch...]
//       Production lm_bridge::strip_checkpoint from the pack-derived LM
//       context to the same-arm decision context; write out.bin mode 0600;
//       prove the output decodes under the decision context, does NOT
//       decode under the LM context (num_params fail-closed), and carries
//       the first base num_params floats VERBATIM from the source.
//
// The arch defaults are the reviewed transfer-manifest pins
// (nl1-transfer-manifest-v2 pattern: D256/H8/L4/F1024); per lead ruling R3
// production strip takes arch from the reviewed manifest — this harness is
// the host-proof caller and the Python driver passes the manifest pins
// explicitly and cross-checks them against the derived layouts.
//
// Build (host compiler, ASan/UBSan recommended):
//   g++ -std=c++17 -O1 -Wall -Wextra -Werror -I <repo>
//       tools/stage2_prep_cpu_test.cpp -o /tmp/stage2_prep_cpu_test

#include "src/lm_bridge.h"
#include "src/lm_data.h"
#include "src/model.h"
#include "src/param_init.h"

#include <cerrno>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace {

constexpr int kDefaultDModel = 256;   // reviewed transfer-manifest pins
constexpr int kDefaultNHeads = 8;
constexpr int kDefaultNLayers = 4;
constexpr int kDefaultDFF = 1024;

struct Arch {
    int d_model = kDefaultDModel;
    int n_heads = kDefaultNHeads;
    int n_layers = kDefaultNLayers;
    int d_ff = kDefaultDFF;
};

int parse_arch(int argc, char** argv, int start, Arch* arch) {
    if (argc - start >= 4) {
        arch->d_model = std::stoi(argv[start]);
        arch->n_heads = std::stoi(argv[start + 1]);
        arch->n_layers = std::stoi(argv[start + 2]);
        arch->d_ff = std::stoi(argv[start + 3]);
        return start + 4;
    }
    return start;
}

// Mirror of run_lm_training's config derivation (src/train.cpp:702-710):
// production LM meta -> model_config_from_lm_meta -> argv arch overrides.
ModelConfig lm_config_for(const lm_data::LmMetaInfo& meta, const Arch& arch) {
    ModelConfig cfg = lm_data::model_config_from_lm_meta(meta);
    cfg.d_model = arch.d_model;
    cfg.n_heads = arch.n_heads;
    cfg.n_layers = arch.n_layers;
    cfg.d_ff = arch.d_ff;
    return cfg;
}

struct DerivedContexts {
    lm_data::LmMetaInfo meta;
    ModelConfig lm_cfg;
    ModelConfig dec_cfg;
    param_init::Layout lm_layout;
    param_init::Layout dec_layout;
    option_roles_detail::CheckpointContext lm_ctx;
    option_roles_detail::CheckpointContext dec_ctx;
};

DerivedContexts derive(const std::string& shard_dir, const Arch& arch) {
    DerivedContexts out;
    out.meta = lm_data::load_lm_meta(shard_dir);
    out.lm_cfg = lm_config_for(out.meta, arch);
    out.dec_cfg = out.lm_cfg;
    out.dec_cfg.lm_mode = 0;  // same-arm decision context (identity unchanged)
    out.lm_layout = param_init::compute_layout(out.lm_cfg);
    out.dec_layout = param_init::compute_layout(out.dec_cfg);
    // Exact CudaModel::load context call (src/model.cu:3576-3577).
    out.lm_ctx = checkpoint_context_from_config(
        out.lm_cfg, (uint64_t)out.lm_layout.num_params,
        out.lm_cfg.vocab_size == 162);
    out.dec_ctx = checkpoint_context_from_config(
        out.dec_cfg, (uint64_t)out.dec_layout.num_params,
        out.dec_cfg.vocab_size == 162);
    return out;
}

void print_context(const char* tag,
                   const option_roles_detail::CheckpointContext& ctx,
                   const param_init::Layout& lay) {
    std::printf("%s vocab_size=%d num_params=%llu off_lm_head=%d "
                "role_image_sha256=%s vocab_sha256=%s identity_sha256=%s\n",
                tag, ctx.vocab_size, (unsigned long long)ctx.num_params,
                lay.off_lm_head, ctx.role_image_sha256.c_str(),
                ctx.vocab_sha256.c_str(),
                option_roles_detail::checkpoint_identity_sha256(ctx).c_str());
}

int mode_context(int argc, char** argv) {
    // context <shard_dir> <lm|dec> [arch...]
    if (argc < 4) return 2;
    const std::string shard_dir = argv[2];
    const std::string which = argv[3];
    Arch arch;
    parse_arch(argc, argv, 4, &arch);
    const DerivedContexts d = derive(shard_dir, arch);
    std::printf("META vocab_size=%d k_max=%d max_seq_len=%d pad_id=%d "
                "unk_id=%d lm_mode_required=%d\n",
                d.meta.vocab_size, d.meta.k_max, d.meta.max_seq_len,
                d.meta.pad_id, d.meta.unk_id, d.meta.lm_mode_required);
    if (which == "lm") print_context("CONTEXT_LM", d.lm_ctx, d.lm_layout);
    else if (which == "dec") print_context("CONTEXT_DEC", d.dec_ctx, d.dec_layout);
    else return 2;
    return 0;
}

int mode_verify(int argc, char** argv) {
    // verify <shard_dir> <ckpt.bin> <expected_sha256> [arch...]
    if (argc < 5) return 2;
    const std::string shard_dir = argv[2];
    const std::string ckpt = argv[3];
    const std::string expected_sha = argv[4];
    Arch arch;
    parse_arch(argc, argv, 5, &arch);
    const DerivedContexts d = derive(shard_dir, arch);
    const std::vector<uint8_t> bytes = read_bytes(ckpt);
    const std::string digest = option_roles_detail::sha256_hex(bytes);
    if (digest != expected_sha) {
        std::printf("SHA_MISMATCH file=%s actual=%s expected=%s\n",
                    ckpt.c_str(), digest.c_str(), expected_sha.c_str());
        return 4;
    }
    try {
        const auto payload = option_roles_detail::decode_checkpoint(bytes, d.lm_ctx);
        if (payload.legacy_raw || payload.legacy_role_only) {
            std::printf("VERIFY_FAIL legacy payload\n");
            return 1;
        }
        std::printf("VERIFY_OK file=%s sha256=%s identity_sha256=%s "
                    "num_params=%llu payload_bytes=%zu\n",
                    ckpt.c_str(), digest.c_str(),
                    option_roles_detail::checkpoint_identity_sha256(d.lm_ctx).c_str(),
                    (unsigned long long)d.lm_ctx.num_params, payload.size);
        return 0;
    } catch (const std::exception& e) {
        std::printf("VERIFY_DECODE_THROW %s\n", e.what());
        return 3;
    }
}

int mode_expect_decode_fail(int argc, char** argv) {
    // expect-decode-fail <ckpt.bin> <vocab_size> <num_params> <role_sha> <vocab_sha>
    if (argc != 7) return 2;
    option_roles_detail::CheckpointContext ctx;
    ctx.vocab_size = std::stoi(argv[3]);
    ctx.num_params = std::stoull(argv[4]);
    ctx.role_image_sha256 = argv[5];
    ctx.vocab_sha256 = argv[6];
    const std::vector<uint8_t> bytes = read_bytes(argv[2]);
    try {
        const auto payload = option_roles_detail::decode_checkpoint(bytes, ctx);
        std::printf("DECODE_UNEXPECTED_OK payload_bytes=%zu\n", payload.size);
        return 1;  // fail-closed control did NOT fail closed
    } catch (const std::exception& e) {
        std::printf("DECODE_REJECTED reason=%s\n", e.what());
        return 0;
    }
}

int write_mode_0600(const std::string& path, const std::vector<uint8_t>& bytes) {
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
    if (fd < 0) return -1;
    size_t off = 0;
    while (off < bytes.size()) {
        const ssize_t n = ::write(fd, bytes.data() + off, bytes.size() - off);
        if (n <= 0) { ::close(fd); return -1; }
        off += (size_t)n;
    }
    if (::close(fd) != 0) return -1;
    return 0;
}

int mode_strip(int argc, char** argv) {
    // strip <shard_dir> <ckpt.bin> <out.bin> [arch...]
    if (argc < 5) return 2;
    const std::string shard_dir = argv[2];
    const std::string ckpt = argv[3];
    const std::string out_path = argv[4];
    Arch arch;
    parse_arch(argc, argv, 5, &arch);
    const DerivedContexts d = derive(shard_dir, arch);
    const std::vector<uint8_t> source = read_bytes(ckpt);

    lm_bridge::Arch bridge_arch;
    bridge_arch.d_model = arch.d_model;
    bridge_arch.n_heads = arch.n_heads;
    bridge_arch.n_layers = arch.n_layers;
    bridge_arch.d_ff = arch.d_ff;
    bridge_arch.k_max = d.meta.k_max;
    bridge_arch.max_seq_len = d.meta.max_seq_len;

    lm_bridge::BridgeResult result;
    try {
        result = lm_bridge::strip_checkpoint(source, d.lm_ctx, d.dec_ctx,
                                             bridge_arch);
    } catch (const std::exception& e) {
        std::printf("STRIP_THROW %s\n", e.what());
        return 3;
    }
    if (write_mode_0600(out_path, result.bytes) != 0) {
        std::printf("STRIP_WRITE_FAIL %s errno=%d\n", out_path.c_str(), errno);
        return 1;
    }

    // Proof 1: the written output decodes under the decision context.
    const std::vector<uint8_t> written = read_bytes(out_path);
    option_roles_detail::CheckpointPayload dec_payload;
    try {
        dec_payload = option_roles_detail::decode_checkpoint(written, d.dec_ctx);
    } catch (const std::exception& e) {
        std::printf("STRIP_OUTPUT_DECODE_THROW %s\n", e.what());
        return 1;
    }
    if (dec_payload.legacy_raw || dec_payload.legacy_role_only ||
        dec_payload.size != (size_t)d.dec_ctx.num_params * sizeof(float)) {
        std::printf("STRIP_OUTPUT_BAD_PAYLOAD\n");
        return 1;
    }

    // Proof 2: the output does NOT decode under the LM context (num_params
    // fail-closed; cross-mode loads rejected exactly like CudaModel::load).
    try {
        option_roles_detail::decode_checkpoint(written, d.lm_ctx);
        std::printf("STRIP_OUTPUT_CROSSMODE_DECODED (must not happen)\n");
        return 1;
    } catch (const std::exception&) {
        std::printf("STRIP_OUTPUT_CROSSMODE_REJECTED_OK\n");
    }

    // Proof 3: the first base num_params floats are VERBATIM from the source.
    const auto src_payload = option_roles_detail::decode_checkpoint(source, d.lm_ctx);
    const size_t base_bytes = (size_t)d.dec_ctx.num_params * sizeof(float);
    if (src_payload.size < base_bytes ||
        std::memcmp(src_payload.data, dec_payload.data, base_bytes) != 0) {
        std::printf("STRIP_PREFIX_NOT_VERBATIM\n");
        return 1;
    }
    std::printf("STRIP_PREFIX_VERBATIM_OK base_floats=%llu\n",
                (unsigned long long)d.dec_ctx.num_params);

    const std::string out_sha = option_roles_detail::sha256_hex(written);
    std::printf("STRIP_OK out=%s out_sha256=%s out_bytes=%zu "
                "src_num_params=%llu dst_num_params=%llu "
                "src_identity=%s dst_identity=%s\n",
                out_path.c_str(), out_sha.c_str(), written.size(),
                (unsigned long long)result.num_params_src,
                (unsigned long long)result.num_params_dst,
                result.source_identity.c_str(),
                result.target_identity.c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    const std::string mode = argv[1];
    try {
        if (mode == "context") return mode_context(argc, argv);
        if (mode == "verify") return mode_verify(argc, argv);
        if (mode == "expect-decode-fail") return mode_expect_decode_fail(argc, argv);
        if (mode == "strip") return mode_strip(argc, argv);
    } catch (const std::exception& e) {
        std::printf("HARNESS_THROW mode=%s %s\n", mode.c_str(), e.what());
        return 1;
    }
    std::printf("unknown mode: %s\n", mode.c_str());
    return 2;
}
