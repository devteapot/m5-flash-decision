// Host-only checkpoint v2 layout-identity and legacy regression tests.
// No CUDA compiler, device, training, network, or OD data is used.
#include "src/model.h"
#include "src/param_init.h"
#include "src/warm_start.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using option_roles_detail::kCheckpointMagic;
using option_roles_detail::kCheckpointMagicV2;

static int checks = 0;
static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", message.c_str());
        std::exit(1);
    }
}

template <typename F>
static void expect_throw(F&& fn, const std::string& message) {
    checks++;
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::fprintf(stderr, "CHECK FAILED (accepted): %s\n", message.c_str());
    std::exit(1);
}

static ModelConfig make_config(int d, int heads, int layers, int ff) {
    ModelConfig cfg;
    cfg.vocab_size = 16384;
    cfg.d_model = d;
    cfg.n_heads = heads;
    cfg.n_kv_heads = heads;  // MHA required for these non-pinned shapes.
    cfg.native_tc_attn = 0;
    cfg.native_bwd_splitk = 0;
    cfg.n_layers = layers;
    cfg.d_ff = ff;
    cfg.max_seq_len = 1024;
    cfg.k_max = 8;
    cfg.pad_id = 0;
    cfg.sep_id = 1;
    cfg.decide_id = 2;
    cfg.compute_dtype = ComputeDtype::BF16;
    cfg.option_roles.role_image_sha256 =
        "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a";
    cfg.vocab_sha256 =
        "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac";
    return cfg;
}

static std::string header_sha(const std::vector<uint8_t>& bytes) {
    check(bytes.size() >= 92, "header hash input has 92 bytes");
    return option_roles_detail::sha256_hex(
        std::vector<uint8_t>(bytes.begin(), bytes.begin() + 92));
}

static void test_deep_wide_v2() {
    const ModelConfig deep_cfg = make_config(160, 5, 7, 576);
    const ModelConfig wide_cfg = make_config(224, 7, 4, 320);
    const auto deep_layout = param_init::compute_layout(deep_cfg);
    const auto wide_layout = param_init::compute_layout(wide_cfg);
    check(deep_layout.num_params == 4915680 && wide_layout.num_params == 4915680,
          "deep/wide exact parameter match");
    const std::string deep_layout_sha = param_init::layout_sha256(deep_layout);
    const std::string wide_layout_sha = param_init::layout_sha256(wide_layout);
    check(deep_layout_sha ==
              "4aa14dc06cf7edc04e80c94248cfa4b693d5718cf4c36bdc86e40ae6f03d6daa",
          "deep canonical offset SHA regression");
    check(wide_layout_sha ==
              "aba708e545d8a3f529a1ab18696c52b94cfbf5f3dd6bd429527c82754f285baf",
          "wide canonical offset SHA regression");
    check(deep_layout_sha != wide_layout_sha, "deep/wide layout SHA differs");

    const auto deep_ctx = param_init::checkpoint_context_from_layout(deep_cfg, deep_layout);
    const auto wide_ctx = param_init::checkpoint_context_from_layout(wide_cfg, wide_layout);
    check(deep_ctx.identity_version == 2 && wide_ctx.identity_version == 2,
          "v2 context version");
    const std::string deep_identity = option_roles_detail::checkpoint_identity_sha256(deep_ctx);
    const std::string wide_identity = option_roles_detail::checkpoint_identity_sha256(wide_ctx);
    check(deep_identity != wide_identity, "deep/wide v2 identity differs");
    check(deep_identity ==
              "709d7eaf39da93b69ce310681b591462e51818da73c1ee14cfc1ee0de3e17198",
          "deep v2 identity known answer");
    check(wide_identity ==
              "d05d8b719b042c0b4d06870a1ace271c408c3d9c3b3a9f21e25b4c8c2d3834b6",
          "wide v2 identity known answer");

    std::vector<float> deep_payload(deep_layout.num_params, 0.0f);
    std::vector<float> wide_payload(wide_layout.num_params, 0.0f);
    const auto deep_bytes = option_roles_detail::encode_checkpoint(
        deep_ctx, deep_payload.data(), deep_payload.size() * sizeof(float));
    const auto wide_bytes = option_roles_detail::encode_checkpoint(
        wide_ctx, wide_payload.data(), wide_payload.size() * sizeof(float));
    check(deep_bytes.size() == 19662812 && wide_bytes.size() == 19662812,
          "v2 preserves checkpoint total byte count");
    check(std::equal(kCheckpointMagicV2.begin(), kCheckpointMagicV2.end(),
                     deep_bytes.begin()) &&
              std::equal(kCheckpointMagicV2.begin(), kCheckpointMagicV2.end(),
                         wide_bytes.begin()),
          "v2 magic on both arms");
    check(header_sha(deep_bytes) != header_sha(wide_bytes),
          "deep/wide v2 headers differ");
    check(header_sha(deep_bytes) ==
              "c2094d6c67294e97793dce1ab71ebf40a0e0d66789f44966cc9aa6c4e034959e",
          "deep v2 header known answer");
    check(header_sha(wide_bytes) ==
              "974a86783be9d7d08ede75bec5896a94efb3422166d733ea8b99052473139039",
          "wide v2 header known answer");
    check(option_roles_detail::sha256_hex(deep_bytes) ==
              "6bd1740169e017d23259594bfb32667a78520145bfddc1c11cbdbc3d13ed3e26",
          "deep v2 zero-payload checkpoint known answer");
    check(option_roles_detail::sha256_hex(wide_bytes) ==
              "f7c3fa9fb580cae99b01bfb807bdcf8716f239f26d3302df400dffc190ee6930",
          "wide v2 zero-payload checkpoint known answer");
    check(deep_bytes != wide_bytes, "deep/wide v2 checkpoints differ");

    const auto deep_decoded = option_roles_detail::decode_checkpoint(deep_bytes, deep_ctx);
    const auto wide_decoded = option_roles_detail::decode_checkpoint(wide_bytes, wide_ctx);
    check(deep_decoded.size == deep_payload.size() * sizeof(float) &&
              wide_decoded.size == wide_payload.size() * sizeof(float),
          "same-layout v2 roundtrips");
    expect_throw([&] { option_roles_detail::decode_checkpoint(deep_bytes, wide_ctx); },
                 "deep-to-wide cross-load rejected");
    expect_throw([&] { option_roles_detail::decode_checkpoint(wide_bytes, deep_ctx); },
                 "wide-to-deep cross-load rejected");

    auto mutated_layout = deep_layout;
    mutated_layout.off_head++;
    check(param_init::layout_sha256(mutated_layout) != deep_layout_sha,
          "single-offset mutation changes layout SHA");
    const auto mutated_ctx = param_init::checkpoint_context_from_layout(deep_cfg, mutated_layout);
    expect_throw([&] { option_roles_detail::decode_checkpoint(deep_bytes, mutated_ctx); },
                 "offset-mutated context rejected");
    auto tampered = deep_bytes;
    tampered[12] ^= 1;
    expect_throw([&] { option_roles_detail::decode_checkpoint(tampered, deep_ctx); },
                 "tampered v2 fingerprint rejected");

    // Legacy v1 remains available only in an explicit v1 context. Its former
    // deep/wide ambiguity is rejected by every v2 production context.
    const auto deep_v1 = checkpoint_context_from_config(deep_cfg, deep_layout.num_params);
    const auto wide_v1 = checkpoint_context_from_config(wide_cfg, wide_layout.num_params);
    const auto deep_v1_bytes = option_roles_detail::encode_checkpoint(
        deep_v1, deep_payload.data(), deep_payload.size() * sizeof(float));
    const auto wide_v1_bytes = option_roles_detail::encode_checkpoint(
        wide_v1, wide_payload.data(), wide_payload.size() * sizeof(float));
    check(header_sha(deep_v1_bytes) == header_sha(wide_v1_bytes),
          "legacy collision fixture remains byte-identical");
    expect_throw([&] { option_roles_detail::decode_checkpoint(deep_v1_bytes, deep_ctx); },
                 "v2 context rejects legacy v1 checkpoint");
    expect_throw([&] { option_roles_detail::decode_checkpoint(deep_bytes, deep_v1); },
                 "v1 context rejects v2 checkpoint");
    expect_throw([&] { option_roles_detail::decode_checkpoint(deep_v1_bytes, wide_ctx); },
                 "v2 wide context rejects legacy deep checkpoint");

    std::printf("V2_DEEP layout_sha256=%s identity=%s header_sha256=%s checkpoint_sha256=%s\n",
                deep_layout_sha.c_str(), deep_identity.c_str(),
                header_sha(deep_bytes).c_str(),
                option_roles_detail::sha256_hex(deep_bytes).c_str());
    std::printf("V2_WIDE layout_sha256=%s identity=%s header_sha256=%s checkpoint_sha256=%s\n",
                wide_layout_sha.c_str(), wide_identity.c_str(),
                header_sha(wide_bytes).c_str(),
                option_roles_detail::sha256_hex(wide_bytes).c_str());
    std::printf("V2_CROSS_LOAD_NEGATIVES_OK deep_to_wide=reject wide_to_deep=reject "
                "legacy_to_v2=reject v2_to_legacy=reject\n");
}

static void test_runtime_invariance() {
    ModelConfig base = make_config(64, 2, 3, 128);
    const auto base_layout = param_init::compute_layout(base);
    const auto base_ctx = param_init::checkpoint_context_from_layout(base, base_layout);
    const std::string payload_text = param_init::layout_identity_payload(base_layout);
    const std::string identity = option_roles_detail::checkpoint_identity_sha256(base_ctx);
    std::vector<float> payload(base_layout.num_params, 1.25f);
    const auto base_bytes = option_roles_detail::encode_checkpoint(
        base_ctx, payload.data(), payload.size() * sizeof(float));

    std::vector<ModelConfig> variants;
    ModelConfig fp32 = base;
    fp32.compute_dtype = ComputeDtype::FP32;
    variants.push_back(fp32);
    ModelConfig infer = base;
    infer.init_batch = 1;
    infer.max_seq_len = 512;
    infer.a1_pool = 1;
    variants.push_back(infer);
    ModelConfig splitk = base;
    splitk.native_bwd_splitk = 4;
    variants.push_back(splitk);
    for (const auto& cfg : variants) {
        const auto layout = param_init::compute_layout(cfg);
        check(param_init::layout_identity_payload(layout) == payload_text,
              "runtime flag leaves canonical offsets unchanged");
        const auto ctx = param_init::checkpoint_context_from_layout(cfg, layout);
        check(option_roles_detail::checkpoint_identity_sha256(ctx) == identity,
              "runtime flag leaves v2 identity unchanged");
        const auto bytes = option_roles_detail::encode_checkpoint(
            ctx, payload.data(), payload.size() * sizeof(float));
        check(bytes == base_bytes, "runtime flag leaves v2 bytes unchanged");
    }
    std::printf("V2_RUNTIME_INVARIANCE_OK fp32=identical init_batch=identical "
                "max_seq_len=identical a1_pool=identical splitk=identical\n");
}

static void test_legacy_known_answer_and_versions() {
    option_roles_detail::CheckpointContext legacy;
    legacy.vocab_size = 16384;
    legacy.num_params = 4;
    legacy.role_image_sha256 = std::string(64, 'a');
    legacy.vocab_sha256 = std::string(64, 'b');
    const std::vector<float> payload = {1.0f, -2.5f, 3.25f, 8.0f};
    const auto bytes = option_roles_detail::encode_checkpoint(
        legacy, payload.data(), payload.size() * sizeof(float));
    check(bytes.size() == 108, "legacy known-answer byte count");
    check(option_roles_detail::checkpoint_identity_sha256(legacy) ==
              "fe2e4b43e119aefe9bf47a4b503970b72b1fef14c59e075c89f11f900c7c36c9",
          "legacy known-answer identity");
    check(header_sha(bytes) ==
              "65b2df6daa4059789637b73fbe7bcbc2b2671d688af09644d2a571b665cbbc57",
          "legacy known-answer header SHA");
    check(option_roles_detail::sha256_hex(bytes) ==
              "7f14f080791470155bd54232c5575ff799d9116da921f13ece39422d2cb9d748",
          "legacy known-answer checkpoint SHA");
    check(std::equal(kCheckpointMagic.begin(), kCheckpointMagic.end(), bytes.begin()),
          "legacy known-answer magic");
    check(option_roles_detail::decode_checkpoint(bytes, legacy).size ==
              payload.size() * sizeof(float),
          "legacy known-answer roundtrip");

    auto v2 = legacy;
    v2.identity_version = 2;
    v2.layout_sha256 = std::string(64, 'c');
    expect_throw([&] { option_roles_detail::decode_checkpoint(bytes, v2); },
                 "known legacy bytes rejected by v2");
    const auto v2_bytes = option_roles_detail::encode_checkpoint(
        v2, payload.data(), payload.size() * sizeof(float));
    check(v2_bytes.size() == bytes.size() &&
              std::equal(kCheckpointMagicV2.begin(), kCheckpointMagicV2.end(),
                         v2_bytes.begin()),
          "small v2 versioned encoding");
    expect_throw([&] { option_roles_detail::decode_checkpoint(v2_bytes, legacy); },
                 "small v2 bytes rejected by v1");

    auto invalid = legacy;
    invalid.identity_version = 3;
    expect_throw([&] {
        option_roles_detail::encode_checkpoint(
            invalid, payload.data(), payload.size() * sizeof(float));
    }, "unknown context version rejected");
    auto invalid_v1 = legacy;
    invalid_v1.layout_sha256 = std::string(64, 'd');
    expect_throw([&] { option_roles_detail::checkpoint_identity_sha256(invalid_v1); },
                 "v1 context cannot carry layout identity");
    std::printf("LEGACY_KNOWN_ANSWER_OK identity=v1 checkpoint_sha256=%s "
                "version_negatives=reject\n",
                option_roles_detail::sha256_hex(bytes).c_str());
}

static void test_v162_legacy_gates() {
    option_roles_detail::CheckpointContext ctx;
    ctx.vocab_size = 162;
    ctx.num_params = 4;
    ctx.role_image_sha256 = option_roles_detail::kLegacyV162RoleImageSha256;
    ctx.vocab_sha256 = option_roles_detail::kLegacyV162VocabSha256;
    ctx.allow_pinned_v162_raw = true;
    std::vector<uint8_t> raw(16, 0x5a);
    const auto decoded = option_roles_detail::decode_checkpoint(raw, ctx);
    check(decoded.legacy_raw && decoded.size == raw.size(),
          "pinned V162 raw legacy gate preserved");
    auto no_raw = ctx;
    no_raw.allow_pinned_v162_raw = false;
    expect_throw([&] { option_roles_detail::decode_checkpoint(raw, no_raw); },
                 "V162 raw gate requires explicit allowance");
    auto v2 = ctx;
    v2.identity_version = 2;
    v2.layout_sha256 = std::string(64, 'e');
    expect_throw([&] { option_roles_detail::decode_checkpoint(raw, v2); },
                 "v2 cannot use raw legacy gate");

    std::vector<uint8_t> role_only;
    role_only.insert(role_only.end(), kCheckpointMagic.begin(), kCheckpointMagic.end());
    option_roles_detail::append_u32(role_only, 64);
    role_only.insert(role_only.end(), ctx.role_image_sha256.begin(),
                     ctx.role_image_sha256.end());
    option_roles_detail::append_u64(role_only, ctx.num_params);
    option_roles_detail::append_u64(role_only, raw.size());
    role_only.insert(role_only.end(), raw.begin(), raw.end());
    const auto role_decoded = option_roles_detail::decode_checkpoint(role_only, ctx);
    check(role_decoded.legacy_role_only && role_decoded.size == raw.size(),
          "pinned V162 role-only legacy gate preserved");
    expect_throw([&] { option_roles_detail::decode_checkpoint(role_only, v2); },
                 "v2 cannot use role-only legacy gate");
    std::printf("V162_LEGACY_GATES_OK raw=version1_only role_only=version1_only "
                "v2=reject\n");
}

static void test_warm_start_v2_guards() {
    warm_start::Arch arch;
    arch.d_model = 64;
    arch.n_heads = 2;
    arch.n_layers = 3;
    arch.d_ff = 128;
    arch.k_max = 8;
    arch.max_seq_len = 1024;
    const int v_src = 32;
    const int v_tgt = 35;
    ModelConfig src_cfg = warm_start::config_for(arch, v_src);
    ModelConfig tgt_cfg = warm_start::config_for(arch, v_tgt);
    src_cfg.option_roles.role_image_sha256 = std::string(64, 'a');
    src_cfg.vocab_sha256 = std::string(64, 'b');
    tgt_cfg.option_roles.role_image_sha256 = std::string(64, 'c');
    tgt_cfg.vocab_sha256 = std::string(64, 'd');
    const auto src_layout = param_init::compute_layout(src_cfg);
    const auto tgt_layout = param_init::compute_layout(tgt_cfg);
    const auto src_ctx = param_init::checkpoint_context_from_layout(src_cfg, src_layout);
    const auto tgt_ctx = param_init::checkpoint_context_from_layout(tgt_cfg, tgt_layout);
    std::map<std::string, int> src_vocab;
    std::map<std::string, int> tgt_vocab;
    for (int i = 0; i < v_tgt; i++) {
        const std::string token = "token" + std::to_string(i);
        tgt_vocab[token] = i;
        if (i < v_src) src_vocab[token] = i;
    }
    std::vector<float> payload(src_layout.num_params, 0.25f);
    const auto src_bytes = option_roles_detail::encode_checkpoint(
        src_ctx, payload.data(), payload.size() * sizeof(float));
    const auto result = warm_start::expand_checkpoint_append_only(
        src_bytes, src_ctx, tgt_ctx, src_vocab, tgt_vocab, arch, 7);
    check(result.appended_tokens == v_tgt - v_src,
          "warm-start v2 append count");
    check(result.num_params_src == (uint64_t)src_layout.num_params &&
              result.num_params_tgt == (uint64_t)tgt_layout.num_params,
          "warm-start v2 parameter counts");
    check(warm_start::expanded_decode_status(result.bytes, tgt_ctx),
          "warm-start v2 output decodes under target");
    check(!warm_start::expanded_decode_status(result.bytes, src_ctx),
          "warm-start v2 output rejects source identity");
    check(std::equal(kCheckpointMagicV2.begin(), kCheckpointMagicV2.end(),
                     result.bytes.begin()),
          "warm-start v2 output magic");

    const auto legacy_ctx = checkpoint_context_from_config(src_cfg, src_layout.num_params);
    expect_throw([&] {
        (void)warm_start::expand_checkpoint_append_only(
            src_bytes, legacy_ctx, tgt_ctx, src_vocab, tgt_vocab, arch, 7);
    }, "warm-start rejects v1 source context");
    auto wrong_src_layout = src_ctx;
    wrong_src_layout.layout_sha256 = std::string(64, 'e');
    expect_throw([&] {
        (void)warm_start::expand_checkpoint_append_only(
            src_bytes, wrong_src_layout, tgt_ctx, src_vocab, tgt_vocab, arch, 7);
    }, "warm-start rejects source context layout mismatch");
    auto wrong_tgt_layout = tgt_ctx;
    wrong_tgt_layout.layout_sha256 = std::string(64, 'f');
    expect_throw([&] {
        (void)warm_start::expand_checkpoint_append_only(
            src_bytes, src_ctx, wrong_tgt_layout, src_vocab, tgt_vocab, arch, 7);
    }, "warm-start rejects target context layout mismatch");
    std::printf("V2_WARM_START_GUARDS_OK roundtrip=PASS v1=reject "
                "source_layout_mismatch=reject target_layout_mismatch=reject\n");
}

int main() {
    test_deep_wide_v2();
    test_runtime_invariance();
    test_legacy_known_answer_and_versions();
    test_v162_legacy_gates();
    test_warm_start_v2_guards();
    std::printf("CHECKPOINT_LAYOUT_IDENTITY_CPU_OK checks=%d "
                "deep_wide_cross_loads=2 legacy_regressions=PASS "
                "warm_start_v2_guards=PASS\n", checks);
    return 0;
}
