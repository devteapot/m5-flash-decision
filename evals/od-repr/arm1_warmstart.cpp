// arm1_warmstart.cpp — host-only CLI for the pod-oov arm-1 warm-start
// expansion (no CUDA, no GPU). Built and driven by
// evals/od-repr/test_arm1_warmstart.py under ASan/UBSan with synthetic V2
// fixtures. The historical pinned V1 source remains rejected pending a
// separately reviewed migration.
//
// Every input is SHA-pinned and verified fail-closed before use:
//   --expect-source-checkpoint-sha256  pinned source checkpoint bytes
//   --expect-source-vocab-sha256       pinned base vocab.json bytes
//   --expect-source-role-image-sha256  pinned base role image (derived)
//   --expect-target-vocab-sha256       pinned arm-1 vocab.json bytes
//   --expect-target-role-image-sha256  pinned arm-1 role image (derived)
//   --expect-out-sha256                optional pin on the expansion output
//
// The expansion itself lives in src/warm_start.h (production code path):
// source decodes under the pinned V2 base context, append-only prefix identity
// is verified on the actual token maps, the layout shift is verified block by
// block, embedding prefix + all non-embedding parameters are copied verbatim,
// appended rows come from the dedicated deterministic stream, and the result
// is re-encoded under the V2 arm-1 role+vocab+layout identity. Self-check: the
// output must decode under the target context and MUST NOT decode under the
// source context.
//
// Usage:
//   arm1_warmstart --source-checkpoint checkpoints/bfd3fc6a.bin
//       --source-vocab data_base/vocab.json --target-vocab data/vocab.json
//       --out data/init_checkpoint.bin --append-seed 42
//       --k-max 8 --d-model 128 --n-heads 4 --n-layers 4 --d-ff 512
//       --expect-source-checkpoint-sha256 <hex> ... (all pins required)
//
// Exit 0 on success; 1 on any verification failure; 2 on usage errors.
// Output lines are aggregate-only (hex SHAs, counts, sizes) — no token
// strings, rows, or parameter values are printed.

#include "src/common.h"
#include "src/warm_start.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using option_roles_detail::CheckpointContext;

struct Args {
    std::string source_checkpoint;
    std::string source_vocab;
    std::string target_vocab;
    std::string out;
    uint64_t append_seed = 0;
    bool append_seed_set = false;
    warm_start::Arch arch;
    std::string expect_source_checkpoint_sha256;
    std::string expect_source_vocab_sha256;
    std::string expect_source_role_image_sha256;
    std::string expect_target_vocab_sha256;
    std::string expect_target_role_image_sha256;
    std::string expect_out_sha256;
};

void parse_args(int argc, char** argv, Args& args) {
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--source-checkpoint") args.source_checkpoint = next();
        else if (a == "--source-vocab") args.source_vocab = next();
        else if (a == "--target-vocab") args.target_vocab = next();
        else if (a == "--out") args.out = next();
        else if (a == "--append-seed") {
            args.append_seed = std::stoull(next());
            args.append_seed_set = true;
        } else if (a == "--k-max") args.arch.k_max = std::stoi(next());
        else if (a == "--d-model") args.arch.d_model = std::stoi(next());
        else if (a == "--n-heads") args.arch.n_heads = std::stoi(next());
        else if (a == "--n-layers") args.arch.n_layers = std::stoi(next());
        else if (a == "--d-ff") args.arch.d_ff = std::stoi(next());
        else if (a == "--max-seq-len") args.arch.max_seq_len = std::stoi(next());
        else if (a == "--expect-source-checkpoint-sha256")
            args.expect_source_checkpoint_sha256 = next();
        else if (a == "--expect-source-vocab-sha256")
            args.expect_source_vocab_sha256 = next();
        else if (a == "--expect-source-role-image-sha256")
            args.expect_source_role_image_sha256 = next();
        else if (a == "--expect-target-vocab-sha256")
            args.expect_target_vocab_sha256 = next();
        else if (a == "--expect-target-role-image-sha256")
            args.expect_target_role_image_sha256 = next();
        else if (a == "--expect-out-sha256") args.expect_out_sha256 = next();
        else throw std::runtime_error("unknown arg: " + a);
    }
    if (args.source_checkpoint.empty() || args.source_vocab.empty() ||
        args.target_vocab.empty() || args.out.empty())
        throw std::runtime_error(
            "--source-checkpoint/--source-vocab/--target-vocab/--out are required");
    if (!args.append_seed_set)
        throw std::runtime_error("--append-seed is required (no silent default)");
    if (args.expect_source_checkpoint_sha256.empty() ||
        args.expect_source_vocab_sha256.empty() ||
        args.expect_source_role_image_sha256.empty() ||
        args.expect_target_vocab_sha256.empty() ||
        args.expect_target_role_image_sha256.empty())
        throw std::runtime_error("all five --expect-* identity pins are required");
}

struct VocabFile {
    std::vector<uint8_t> bytes;
    std::string sha256;
    std::map<std::string, int> vocab;
    OptionRoles roles;  // global-namespace contract struct (src/option_roles.h)
};

VocabFile load_vocab_file(const std::string& path, const std::string& expect_sha,
                          const std::string& expect_role_sha, int k_max,
                          const char* what) {
    VocabFile vf;
    vf.bytes = read_bytes(path);
    vf.sha256 = option_roles_detail::sha256_hex(vf.bytes);
    if (vf.sha256 != expect_sha)
        throw std::runtime_error(std::string(what) + " vocab sha256 mismatch: got " +
                                 vf.sha256 + " pinned " + expect_sha);
    const std::string text(vf.bytes.begin(), vf.bytes.end());
    const JsonValue root = parse_json(text);
    option_roles_detail::validate_unique_keys(root);
    vf.vocab = option_roles_detail::parse_vocab(root);
    vf.roles = option_roles_detail::derive_roles(vf.vocab, k_max);
    if (vf.roles.role_image_sha256 != expect_role_sha)
        throw std::runtime_error(std::string(what) +
                                 " role image mismatch: got " +
                                 vf.roles.role_image_sha256 + " pinned " +
                                 expect_role_sha);
    return vf;
}

CheckpointContext make_ctx(const VocabFile& vf, const warm_start::Arch& arch,
                           const param_init::Layout& layout) {
    ModelConfig cfg = warm_start::config_for(arch, (int)vf.vocab.size());
    cfg.option_roles.role_image_sha256 = vf.roles.role_image_sha256;
    cfg.vocab_sha256 = vf.sha256;
    return param_init::checkpoint_context_from_layout(cfg, layout);
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    try {
        parse_args(argc, argv, args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "arg error: %s\n", e.what());
        return 2;
    }

    try {
        const VocabFile src = load_vocab_file(
            args.source_vocab, args.expect_source_vocab_sha256,
            args.expect_source_role_image_sha256, args.arch.k_max, "source");
        const VocabFile tgt = load_vocab_file(
            args.target_vocab, args.expect_target_vocab_sha256,
            args.expect_target_role_image_sha256, args.arch.k_max, "target");

        const param_init::Layout lay_src = param_init::compute_layout(
            warm_start::config_for(args.arch, (int)src.vocab.size()));
        const param_init::Layout lay_tgt = param_init::compute_layout(
            warm_start::config_for(args.arch, (int)tgt.vocab.size()));
        const CheckpointContext src_ctx = make_ctx(src, args.arch, lay_src);
        const CheckpointContext tgt_ctx = make_ctx(tgt, args.arch, lay_tgt);

        const std::vector<uint8_t> source_bytes = read_bytes(args.source_checkpoint);
        const std::string source_sha =
            option_roles_detail::sha256_hex(source_bytes);
        if (source_sha != args.expect_source_checkpoint_sha256)
            throw std::runtime_error(
                "source checkpoint sha256 mismatch: got " + source_sha +
                " pinned " + args.expect_source_checkpoint_sha256);

        const warm_start::ExpansionResult result =
            warm_start::expand_checkpoint_append_only(
                source_bytes, src_ctx, tgt_ctx, src.vocab, tgt.vocab,
                args.arch, args.append_seed);

        // Self-check: decodes under the target identity, fails closed under
        // the source identity.
        if (!warm_start::expanded_decode_status(result.bytes, tgt_ctx))
            throw std::runtime_error("expansion self-check: output does not decode "
                                     "under the target context");
        if (warm_start::expanded_decode_status(result.bytes, src_ctx))
            throw std::runtime_error("expansion self-check: output decodes under "
                                     "the SOURCE context (fail-open)");

        const std::string out_sha =
            option_roles_detail::sha256_hex(result.bytes);
        if (!args.expect_out_sha256.empty() && out_sha != args.expect_out_sha256)
            throw std::runtime_error("output sha256 mismatch: got " + out_sha +
                                     " pinned " + args.expect_out_sha256);

        write_bytes(args.out, result.bytes.data(), result.bytes.size());

        std::printf("WARMSTART_SOURCE_IDENTITY=%s\n",
                    result.source_identity.c_str());
        std::printf("WARMSTART_TARGET_IDENTITY=%s\n",
                    result.target_identity.c_str());
        std::printf("WARMSTART_SOURCE_LAYOUT_SHA256=%s\n",
                    src_ctx.layout_sha256.c_str());
        std::printf("WARMSTART_TARGET_LAYOUT_SHA256=%s\n",
                    tgt_ctx.layout_sha256.c_str());
        std::printf("WARMSTART_NUM_PARAMS_SRC=%llu\n",
                    (unsigned long long)result.num_params_src);
        std::printf("WARMSTART_NUM_PARAMS_TGT=%llu\n",
                    (unsigned long long)result.num_params_tgt);
        std::printf("WARMSTART_APPENDED_TOKENS=%d\n", result.appended_tokens);
        std::printf("WARMSTART_APPEND_SEED=%llu\n",
                    (unsigned long long)args.append_seed);
        std::printf("WARMSTART_OUT_SHA256=%s\n", out_sha.c_str());
        std::printf("WARMSTART_OUT_BYTES=%zu\n", result.bytes.size());
        std::printf("WARMSTART_SELF_CHECK=PASS\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "warmstart error: %s\n", e.what());
        return 1;
    }
}
