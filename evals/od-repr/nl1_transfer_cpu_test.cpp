// nl1_transfer_cpu_test.cpp — host-only rawLM→decision transfer interface
// proof harness for Stage-0 package D (seat pod-nl-native, NL1 plan).
//
// Exercises the EXACT production code paths (no re-implementation):
//   src/common.h       load_meta, Dataset::load, strict seq-len pre-flight
//   src/option_roles.h parse_vocab, derive_roles, validate_roles,
//                      encode_checkpoint / decode_checkpoint,
//                      span_guard_row_allowed (production span guard)
//   src/param_init.h   compute_layout, fill_host_params (deterministic init)
//
// No CUDA device needed; built with host g++ (C++17), run under ASan/UBSan by
// evals/od-repr/nl1_transfer_proof.py. All checkpoints generated here are NEW
// synthetic fixtures from fill_host_params; no old checkpoint is read.
//
// Arch defaults follow PLAN.md §2 (D256/H8/L4/F1024 Gem4-hybrid, k_max=8);
// max_seq_len is runtime-only and absent from the parameter layout.
//
// Modes (exit 0 = mode goal met; 1 = verification failure; 2 = usage;
// decode-ctx exits 3 when the decode throws, which is the expected
// fail-closed outcome for negative controls):
//   roles <vocab.json> <k_max>
//       Derive roles from vocab.json via production derive_roles; print
//       role_image_sha256 / vocab_sha256 / role tables for Python cross-check.
//   layout <vocab.json> <k_max> [d_model n_heads n_layers d_ff]
//       Print production compute_layout block offsets + num_params.
//   gen <vocab.json> <k_max> <seed> <out.bin> [d_model n_heads n_layers d_ff]
//       Generate a NEW synthetic checkpoint: fill_host_params(seed) encoded
//       under the vocab-derived identity. Prints identity + SHAs.
//   verify <vocab.json> <k_max> <ckpt.bin> [d_model n_heads n_layers d_ff]
//       Decode under the derived context, re-encode, require byte-identity
//       with the file; assert payload size == num_params*4 exactly (the
//       format carries no optimizer state and no step field).
//   decode-ctx <vocab.json> <k_max> <ckpt.bin> [--role-sha H] [--vocab-sha H]
//              [--num-params N] [d_model n_heads n_layers d_ff]
//       Attempt decode under a (possibly overridden) context. Exit 0 if it
//       decoded, 3 if it threw (fail-closed negative control).
//   span-guard <data_dir> <split>
//       load_meta + Dataset::load, then run the production
//       span_guard_row_allowed over every row; exit 1 if any row is rejected.
//   strict-seq <data_dir> <split> <T>
//       Production strict seq-len pre-flight (validate_dataset_meta_seq_len,
//       count_overlong_examples, count_missing_decide); exit 1 on any
//       overlong row, missing [DECIDE], or dataset/meta T mismatch.
//   a1-pool-preflight <data_dir> <a1_pool_flag>
//       Lead ruling 2026-12-27 mandatory --a1-pool preflight: reads
//       meta.a1_pool_required via production load_meta and rejects (exit 1)
//       when the data declares the A1 readout mandatory but the runtime flag
//       is not set. Absent/0 field = legacy (exit 0). This mirrors the
//       meta-gated check added to src/train.cpp and src/infer.cpp.
//   vocab-echo <vocab_path> <k_max>
//       Parse-fidelity oracle (Addendum C pin): echoes VOCAB_SIZE,
//       VOCAB_SHA256 and per-ID parsed-spelling content SHAs
//       (VOCAB_ENTRY <id> <sha256>) through the production parse path, so
//       tests can prove raw-UTF-8 round-trip and characterize \u-escape
//       corruption (cp>=0x80 decodes to '?' in src/common.h Parser::string).

#include "src/param_init.h"

#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr int kDefaultDModel = 256;
constexpr int kDefaultNHeads = 8;
constexpr int kDefaultNLayers = 4;
constexpr int kDefaultDFF = 1024;
constexpr int kDefaultMaxSeqLen = 1024;  // runtime-only; not in the layout

struct Arch {
    int d_model = kDefaultDModel;
    int n_heads = kDefaultNHeads;
    int n_layers = kDefaultNLayers;
    int d_ff = kDefaultDFF;
};

// Parse optional trailing arch override: [d_model n_heads n_layers d_ff].
// Returns the index of the first non-arch argument.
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

ModelConfig config_for(const Arch& arch, int vocab_size, int k_max) {
    ModelConfig cfg;
    cfg.vocab_size = vocab_size;
    cfg.d_model = arch.d_model;
    cfg.n_heads = arch.n_heads;
    cfg.n_layers = arch.n_layers;
    cfg.d_ff = arch.d_ff;
    cfg.k_max = k_max;
    cfg.max_seq_len = kDefaultMaxSeqLen;
    return cfg;
}

struct VocabInfo {
    std::map<std::string, int> vocab;
    std::string vocab_sha256;   // sha256 of the exact vocab.json bytes
    OptionRoles roles;          // global-namespace host contract (option_roles.h)
};

VocabInfo load_vocab_info(const std::string& path, int k_max) {
    const auto bytes = read_bytes(path);
    const std::string text(bytes.begin(), bytes.end());
    const JsonValue root = parse_json(text);
    option_roles_detail::validate_unique_keys(root);
    VocabInfo info;
    info.vocab = option_roles_detail::parse_vocab(root);
    info.vocab_sha256 = option_roles_detail::sha256_hex(bytes);
    info.roles = option_roles_detail::derive_roles(info.vocab, k_max);
    option_roles_detail::validate_roles(info.roles, (int)info.vocab.size(), k_max);
    return info;
}

option_roles_detail::CheckpointContext make_ctx(const VocabInfo& info,
                                                uint64_t num_params) {
    option_roles_detail::CheckpointContext ctx;
    ctx.vocab_size = (int)info.vocab.size();
    ctx.num_params = num_params;
    ctx.role_image_sha256 = info.roles.role_image_sha256;
    ctx.vocab_sha256 = info.vocab_sha256;
    ctx.allow_pinned_v162_raw = false;
    return ctx;
}

int cmd_roles(const std::string& vocab_path, int k_max) {
    const VocabInfo info = load_vocab_info(vocab_path, k_max);
    std::cout << "VOCAB_SIZE " << info.vocab.size() << "\n";
    std::cout << "VOCAB_SHA256 " << info.vocab_sha256 << "\n";
    std::cout << "ROLE_IMAGE_SHA256 " << info.roles.role_image_sha256 << "\n";
    std::cout << "SEP_ID " << info.roles.sep_id << "\n";
    std::cout << "DECIDE_ID " << info.roles.decide_id << "\n";
    std::cout << "OPTION_KEYWORD_ID " << info.roles.option_keyword_ids[0] << "\n";
    std::cout << "COLON_ID " << info.roles.colon_ids[0] << "\n";
    for (const auto& kv : info.roles.option_number_ids)
        std::cout << "OPTION_NUMBER " << kv.first << " " << kv.second << "\n";
    std::cout << "NUMERIC_VALUE_COUNT " << info.roles.numeric_value_ids.size() << "\n";
    const std::string identity = option_roles_detail::checkpoint_identity_sha256(
        info.roles.role_image_sha256, info.vocab_sha256);
    std::cout << "CHECKPOINT_IDENTITY " << identity << "\n";
    return 0;
}

int cmd_vocab_echo(const std::string& vocab_path, int k_max) {
    // Parse-fidelity oracle (pod-nl-tokenizer Addendum C pin): echo every
    // PARSED spelling's content SHA per token ID, so tests can compare the
    // C++-parsed spelling bytes against Python's vocab byte-exactly
    // (raw UTF-8 round-trip) and characterize \u-escape corruption.
    const VocabInfo info = load_vocab_info(vocab_path, k_max);
    std::cout << "VOCAB_SIZE " << info.vocab.size() << "\n";
    std::cout << "VOCAB_SHA256 " << info.vocab_sha256 << "\n";
    std::map<int, std::string> by_id;
    for (const auto& kv : info.vocab) by_id[kv.second] = kv.first;
    for (const auto& kv : by_id)
        std::cout << "VOCAB_ENTRY " << kv.first << " "
                  << option_roles_detail::sha256_hex(kv.second) << "\n";
    return 0;
}

int cmd_layout(const std::string& vocab_path, int k_max, const Arch& arch) {
    const VocabInfo info = load_vocab_info(vocab_path, k_max);
    const ModelConfig cfg = config_for(arch, (int)info.vocab.size(), k_max);
    const param_init::Layout lay = param_init::compute_layout(cfg);
    std::cout << "NUM_PARAMS " << lay.num_params << "\n";
    std::cout << "OFF_TOK_EMB " << lay.off_tok_emb << "\n";
    std::cout << "OFF_LN_FINAL " << lay.off_ln_final << "\n";
    std::cout << "OFF_HEAD " << lay.off_head << "\n";
    std::cout << "OFF_MU " << lay.off_mu << "\n";
    std::cout << "OFF_TAU " << lay.off_tau << "\n";
    std::cout << "OFF_SSM_WDOWN " << lay.off_ssm_wdown << "\n";
    std::cout << "LAYERS " << lay.off_ln1.size() << "\n";
    for (size_t l = 0; l < lay.off_ln1.size(); l++) {
        std::cout << "LAYER " << l << " ln1 " << lay.off_ln1[l]
                  << " q " << lay.off_q[l] << " out " << lay.off_out[l]
                  << " gate " << lay.off_gate[l] << " down " << lay.off_down[l]
                  << " ssm_A " << lay.off_ssm_A[l] << " ssm_D " << lay.off_ssm_D[l]
                  << "\n";
    }
    return 0;
}

int cmd_gen(const std::string& vocab_path, int k_max, uint64_t seed,
            const std::string& out_path, const Arch& arch) {
    const VocabInfo info = load_vocab_info(vocab_path, k_max);
    const ModelConfig cfg = config_for(arch, (int)info.vocab.size(), k_max);
    const param_init::Layout lay = param_init::compute_layout(cfg);
    std::vector<float> params;
    param_init::fill_host_params(cfg, lay, seed, params);
    if ((int)params.size() != lay.num_params) {
        std::cerr << "FAIL fill_host_params size mismatch\n";
        return 1;
    }
    const auto ctx = make_ctx(info, (uint64_t)lay.num_params);
    const auto bytes = option_roles_detail::encode_checkpoint(
        ctx, params.data(), params.size() * sizeof(float));
    write_bytes(out_path, bytes.data(), bytes.size());
    std::cout << "IDENTITY "
              << option_roles_detail::checkpoint_identity_sha256(ctx) << "\n";
    std::cout << "NUM_PARAMS " << lay.num_params << "\n";
    std::cout << "ROLE_IMAGE_SHA256 " << info.roles.role_image_sha256 << "\n";
    std::cout << "VOCAB_SHA256 " << info.vocab_sha256 << "\n";
    std::cout << "OUT_SHA256 " << option_roles_detail::sha256_hex(bytes) << "\n";
    std::cout << "OUT_BYTES " << bytes.size() << "\n";
    return 0;
}

int cmd_verify(const std::string& vocab_path, int k_max,
               const std::string& ckpt_path, const Arch& arch) {
    const VocabInfo info = load_vocab_info(vocab_path, k_max);
    const ModelConfig cfg = config_for(arch, (int)info.vocab.size(), k_max);
    const param_init::Layout lay = param_init::compute_layout(cfg);
    const auto ctx = make_ctx(info, (uint64_t)lay.num_params);
    const auto bytes = read_bytes(ckpt_path);
    const auto payload = option_roles_detail::decode_checkpoint(bytes, ctx);
    if (payload.legacy_raw || payload.legacy_role_only) {
        std::cerr << "FAIL legacy checkpoint accepted\n";
        return 1;
    }
    // Optimizer-state reset semantics, format level: the payload is EXACTLY
    // num_params float32 and nothing else (decode enforces payload_size ==
    // num_params*4 and rejects trailing bytes), so no optimizer m/v and no
    // step count can ride along in the file.
    if (payload.size != (size_t)lay.num_params * sizeof(float)) {
        std::cerr << "FAIL payload size != num_params*4\n";
        return 1;
    }
    // Round-trip: re-encode the decoded payload under the same context and
    // require byte-identity with the source file (transfer is a pure
    // verified copy for identical Stage-1/Stage-2 vocab within an arm).
    const auto reencoded = option_roles_detail::encode_checkpoint(
        ctx, payload.data, payload.size);
    if (reencoded != bytes) {
        std::cerr << "FAIL round-trip re-encode is not byte-identical\n";
        return 1;
    }
    std::cout << "VERIFY_OK\n";
    std::cout << "IDENTITY "
              << option_roles_detail::checkpoint_identity_sha256(ctx) << "\n";
    std::cout << "NUM_PARAMS " << lay.num_params << "\n";
    std::cout << "PAYLOAD_BYTES " << payload.size << "\n";
    std::cout << "ROUNDTRIP_BYTE_IDENTICAL 1\n";
    std::cout << "CKPT_SHA256 " << option_roles_detail::sha256_hex(bytes) << "\n";
    return 0;
}

int cmd_decode_ctx(const std::string& vocab_path, int k_max,
                   const std::string& ckpt_path, int argc, char** argv,
                   int argi, const Arch& arch) {
    // Optional overrides before the arch tail: --role-sha H --vocab-sha H
    // --num-params N
    std::string role_sha_override, vocab_sha_override;
    long long num_params_override = -1;
    int i = argi;
    while (i < argc && std::strncmp(argv[i], "--", 2) == 0) {
        const std::string flag = argv[i];
        if (i + 1 >= argc) {
            std::cerr << "usage: missing value for " << flag << "\n";
            return 2;
        }
        if (flag == "--role-sha") role_sha_override = argv[i + 1];
        else if (flag == "--vocab-sha") vocab_sha_override = argv[i + 1];
        else if (flag == "--num-params") num_params_override = std::stoll(argv[i + 1]);
        else {
            std::cerr << "usage: unknown flag " << flag << "\n";
            return 2;
        }
        i += 2;
    }
    Arch arch2 = arch;
    parse_arch(argc, argv, i, &arch2);

    const VocabInfo info = load_vocab_info(vocab_path, k_max);
    const ModelConfig cfg = config_for(arch2, (int)info.vocab.size(), k_max);
    const param_init::Layout lay = param_init::compute_layout(cfg);
    auto ctx = make_ctx(info, (uint64_t)lay.num_params);
    if (!role_sha_override.empty()) ctx.role_image_sha256 = role_sha_override;
    if (!vocab_sha_override.empty()) ctx.vocab_sha256 = vocab_sha_override;
    if (num_params_override >= 0) ctx.num_params = (uint64_t)num_params_override;

    const auto bytes = read_bytes(ckpt_path);
    try {
        const auto payload = option_roles_detail::decode_checkpoint(bytes, ctx);
        std::cout << "DECODED payload_bytes " << payload.size
                  << " legacy_raw " << payload.legacy_raw
                  << " legacy_role_only " << payload.legacy_role_only << "\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "DECODE_REJECTED " << e.what() << "\n";
        return 3;
    }
}

// Shared loader for data-dir modes: standard load when target/outcome files
// exist, eval-only load otherwise.
void load_dataset_any(const std::string& dir, const std::string& split,
                      const MetaInfo& meta, Dataset* data) {
    const bool has_target = file_exists(dir + "/" + split + "_target.bin");
    data->load(dir, split, meta.k_max, /*eval_only_mode=*/!has_target);
}

int cmd_span_guard(const std::string& dir, const std::string& split) {
    const MetaInfo meta = load_meta(dir);
    Dataset data;
    load_dataset_any(dir, split, meta, &data);
    validate_dataset_meta_seq_len(data, meta);
    option_roles_detail::OptionRoleImage image(
        meta.option_roles, meta.vocab_size, meta.k_max, meta.sep_id, meta.decide_id);
    int rejected = 0;
    for (int i = 0; i < data.num_examples; i++) {
        std::string error;
        bool bypassed = false;
        if (!option_roles_detail::span_guard_row_allowed(
                image.view, data.seq_tokens(i), data.seq_len(i), data.seq_k(i),
                /*role_row_opt_in=*/false, &error, &bypassed)) {
            std::cerr << "SPAN_GUARD_REJECT row " << i << ": " << error << "\n";
            rejected++;
        }
    }
    std::cout << "SPAN_GUARD rows " << data.num_examples
              << " rejected " << rejected << "\n";
    if (rejected > 0) return 1;
    std::cout << "SPAN_GUARD_OK\n";
    return 0;
}

int cmd_strict_seq(const std::string& dir, const std::string& split, int T) {
    const MetaInfo meta = load_meta(dir);
    Dataset data;
    load_dataset_any(dir, split, meta, &data);
    validate_dataset_meta_seq_len(data, meta);  // throws on dataset/meta mismatch
    const int overlong = count_overlong_examples(data, T);
    const int missing_decide = count_missing_decide(data, meta.decide_id);
    std::cout << "STRICT_SEQ T " << T << " rows " << data.num_examples
              << " overlong " << overlong << " missing_decide " << missing_decide
              << "\n";
    if (overlong > 0 || missing_decide > 0) {
        std::cerr << "STRICT_SEQ_FAIL\n";
        return 1;
    }
    std::cout << "STRICT_SEQ_OK\n";
    return 0;
}

int cmd_a1_pool_preflight(const std::string& dir, int a1_pool_flag) {
    const MetaInfo meta = load_meta(dir);
    std::cout << "A1_POOL_PREFLIGHT declared=" << meta.a1_pool_required
              << " flag=" << a1_pool_flag << "\n";
    if (meta.a1_pool_required == 1 && a1_pool_flag != 1) {
        std::cerr << "A1_POOL_PREFLIGHT_REJECT: meta.json declares "
                     "a1_pool_required=1 but --a1-pool was not passed\n";
        return 1;
    }
    std::cout << "A1_POOL_PREFLIGHT_OK\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: nl1_transfer_cpu_test <mode> ...\n";
        return 2;
    }
    const std::string mode = argv[1];
    try {
        if (mode == "roles" && argc == 4)
            return cmd_roles(argv[2], std::stoi(argv[3]));
        if (mode == "vocab-echo" && argc == 4)
            return cmd_vocab_echo(argv[2], std::stoi(argv[3]));
        if (mode == "layout" && argc >= 4) {
            Arch arch;
            parse_arch(argc, argv, 4, &arch);
            return cmd_layout(argv[2], std::stoi(argv[3]), arch);
        }
        if (mode == "gen" && argc >= 6) {
            Arch arch;
            parse_arch(argc, argv, 6, &arch);
            return cmd_gen(argv[2], std::stoi(argv[3]),
                           std::stoull(argv[4]), argv[5], arch);
        }
        if (mode == "verify" && argc >= 5) {
            Arch arch;
            parse_arch(argc, argv, 5, &arch);
            return cmd_verify(argv[2], std::stoi(argv[3]), argv[4], arch);
        }
        if (mode == "decode-ctx" && argc >= 5) {
            Arch arch;
            return cmd_decode_ctx(argv[2], std::stoi(argv[3]), argv[4],
                                  argc, argv, 5, arch);
        }
        if (mode == "span-guard" && argc == 4)
            return cmd_span_guard(argv[2], argv[3]);
        if (mode == "strict-seq" && argc == 5)
            return cmd_strict_seq(argv[2], argv[3], std::stoi(argv[4]));
        if (mode == "a1-pool-preflight" && argc == 4)
            return cmd_a1_pool_preflight(argv[2], std::stoi(argv[3]));
        std::cerr << "usage: unknown mode/args: " << mode << "\n";
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "ERROR " << e.what() << "\n";
        return 1;
    }
}
