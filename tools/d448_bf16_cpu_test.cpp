// tools/d448_bf16_cpu_test.cpp — host-only BF16 compute-path proof for the
// same-geometry D448 Stage-2 init track (lead assignment
// private/lead-d448-bf16-go-v1/ASSIGNMENT.md SHA-256 eee8cb5c..., 2026-12-26).
//
// Proves on CPU, at the reviewed HEAD 17ac392, that the EXISTING
// --compute-dtype bf16 runtime path supports the D448/H14/L10/F1792 geometry
// and the preserved Stage-2 init (SHA 641e737a..., V2 identity 0beebd69...):
//   A. geometry support: layout/num_params/layout-SHA/V2+V1 identity/
//      checkpoint bytes/host guards identical under FP32 and BF16 configs;
//   B. checkpoint identity semantics: the pinned init decodes under the D448
//      V2 context built from EITHER dtype config with byte-identical payload,
//      re-encodes byte-identically, and every wrong-context rejection
//      (4 legacy V2, V1, wrong-geometry, truncated, trailing) stays
//      fail-closed when BF16 is selected;
//   C. finite-value checks: all 35,315,392 init floats finite; BF16 RNE of
//      every init float stays finite (no Inf/NaN); NaN/Inf handling
//      boundaries; host BF16 GEMM loads (the same bf16_gemm_load_bits the
//      WMMA kernels call) at real D448 shapes over real init slices produce
//      finite outputs matching a direct reference;
//   D. determinism: seed-42 host fills, decodes, and GEMM references are
//      bit-identical across repeated runs and across dtype configs;
//   E. default-FP32 preservation: ModelConfig default and parse("fp32") are
//      FP32, invalid values fail closed, native-attention/split-K guards still
//      require BF16, and every FP32 layout/init/identity/encoding value is
//      bit-identical with the BF16 path present but not selected.
//
// No CUDA compiler, device, training process, or job is used. The meta/vocab
// pack files and the init checkpoint are read-only inputs; output is
// aggregate hashes/counts only. No model-math change is made or needed.
//
// Usage: d448_bf16_cpu_test <target_data_dir> <init_checkpoint>
// Build: g++ -std=c++17 -O2 -Wall -Wextra -Werror -I <wt> THIS.cpp -o BIN

#include "src/model.h"
#include "src/param_init.h"
#include "src/common.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int checks = 0;

void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::fprintf(stderr, "CHECK FAILED: %s\n", message.c_str());
        std::exit(1);
    }
}

template <typename F>
void expect_throw(F&& fn, const std::string& message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, message);
}

// ---------------------------------------------------------------------------
// Pins (all independently recomputed in-process below; never trusted).
// ---------------------------------------------------------------------------
const char kMetaSha[] = "1398c8c115c970778c89e90c5dbc81f9a5dd9b5155cd33c4f30690598a58a076";
const char kVocabSha[] = "7622e1e37e30d1866d3b4536a9e6c6d796791856522789dac5a9407e5799bdac";
const char kRoleImageSha[] = "05480afe1612f4204386d5dae0e01135c4e5668c51a2c078413bc782725ec10a";
const char kD448LayoutSha[] = "8fee689a18b0651e8a3785ec817e98c7faf8dc9127da75ee9c3c16959ab3aa23";
const char kD448IdentitySha[] = "0beebd692f6431b439db72c86564a27d8688ed541b475702362eaeee2af2d036";
const char kV1IdentitySha[] = "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874";
const char kInitSha[] = "641e737a77158fc97e77bb5e0d4c48ea37941a6b07e657217eedb112ac016cf5";
constexpr uint64_t kD448Params = 35315392;
constexpr size_t kInitBytes = 92 + (size_t)kD448Params * sizeof(float);  // 141261660

struct LegacyPin {
    const char* name;
    int d_model, n_heads, n_layers, d_ff;
    const char* layout_sha;
    const char* identity_sha;
    uint64_t num_params;
};

// Legacy V2 contexts, production-recomputed under the SAME ORDER_R1 meta and
// pinned (mirrors the reviewed Stage-2 decode proof construction exactly).
const LegacyPin kLegacyPins[] = {
    {"d128", 128, 4, 4, 512,
     "d1a7250e4fcae2913c24a2fd2e600509eaf882c80e10edf7f9b2d165ae82f504",
     "559c9c36ca1658a41cf16c27959a00c89f7188769844dbe62cb29ebf83d6c1d4", 3017856},
    {"d256", 256, 8, 4, 1024,
     "9bb4e46913aff7e09b95a1c8f01bf39765079812405ec0c69135876d251733fa",
     "45219d24ce885299a3b7081e2e441832880925c5b5b93726b3e1ca9105fa6cfa", 7837952},
    {"l8", 256, 8, 8, 341,
     "9d4864bde686bfa73de2233aa6fc70aa95eea2a2937492300bc7f85f3342aa4c",
     "4880e9aa0969c3388cfd53890e21ef3775afb82c9f3f87829e99090a533c2546", 7249664},
    {"d320", 320, 10, 10, 1280,
     "1c4fd456e959caebe34b7152cd554cec0d178692f9a62a81f9effeead711f043",
     "18e48d4949653bebfce6c77cae7d7af219fa4295922231c6bfe3087da4a8fee0", 19531840},
};

// Independent conversion formulation (inspect discarded low 16 bits; increment
// retained high bits only above a tie or at an odd tie) — same reference as
// the reviewed bf16_stage0 CPU test.
uint32_t float_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

float float_from_bits(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

uint16_t reference_bf16_bits(float value) {
    const uint32_t bits = float_bits(value);
    const uint32_t exponent = bits & 0x7f800000U;
    const uint32_t mantissa = bits & 0x007fffffU;
    uint32_t high = bits >> 16;
    if (exponent == 0x7f800000U && mantissa != 0)
        return static_cast<uint16_t>(high | 0x0040U);
    const uint32_t low = bits & 0xffffU;
    if (low > 0x8000U || (low == 0x8000U && (high & 1U))) high++;
    return static_cast<uint16_t>(high);
}

float reference_bf16_float(float value) {
    return float_from_bits(static_cast<uint32_t>(reference_bf16_bits(value)) << 16);
}

bool is_nan_bits(uint32_t bits) {
    return (bits & 0x7f800000U) == 0x7f800000U && (bits & 0x007fffffU) != 0;
}

// BF16 value is finite iff its exponent field is not all ones.
bool bf16_bits_finite(uint16_t bits) {
    return (bits & 0x7f80U) != 0x7f80U;
}

ModelConfig geometry_config(const MetaInfo& meta, int d_model, int n_heads,
                            int n_layers, int d_ff, ComputeDtype dtype,
                            int a1_pool) {
    ModelConfig cfg = model_config_from_meta(meta);
    cfg.d_model = d_model;
    cfg.n_heads = n_heads;
    cfg.n_kv_heads = 0;
    cfg.native_tc_attn = 0;
    cfg.native_bwd_splitk = 0;
    cfg.n_layers = n_layers;
    cfg.d_ff = d_ff;
    cfg.compute_dtype = dtype;
    cfg.a1_pool = a1_pool;
    return cfg;
}

bool layout_equal(const param_init::Layout& a, const param_init::Layout& b) {
    return a.off_tok_emb == b.off_tok_emb &&
           a.off_ln1 == b.off_ln1 && a.off_q == b.off_q &&
           a.off_k == b.off_k && a.off_v == b.off_v &&
           a.off_out == b.off_out && a.off_ln2 == b.off_ln2 &&
           a.off_gate == b.off_gate && a.off_up == b.off_up &&
           a.off_down == b.off_down && a.off_ln_final == b.off_ln_final &&
           a.off_head == b.off_head && a.off_mu == b.off_mu &&
           a.off_tau == b.off_tau && a.off_ssm_wdown == b.off_ssm_wdown &&
           a.off_ssm_Ud == b.off_ssm_Ud && a.off_ssm_Ub == b.off_ssm_Ub &&
           a.off_ssm_Uc == b.off_ssm_Uc && a.off_ssm_A == b.off_ssm_A &&
           a.off_ssm_D == b.off_ssm_D && a.num_params == b.num_params;
}

bool decode_rejected(const std::vector<uint8_t>& data,
                     const option_roles_detail::CheckpointContext& ctx) {
    try {
        (void)option_roles_detail::decode_checkpoint(data, ctx);
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

// ---------------------------------------------------------------------------
// E. Default-FP32 preservation and parser/guard fail-closed behavior.
// ---------------------------------------------------------------------------
void test_dtype_defaults_and_guards() {
    ModelConfig defaults;
    check(defaults.compute_dtype == ComputeDtype::FP32,
          "ModelConfig default must be FP32");
    check(parse_compute_dtype("fp32") == ComputeDtype::FP32 &&
              parse_compute_dtype("fp32") == defaults.compute_dtype,
          "explicit fp32 must equal the omitted-flag default");
    check(parse_compute_dtype("bf16") == ComputeDtype::BF16, "parse bf16");
    check(std::string(compute_dtype_name(ComputeDtype::FP32)) == "fp32", "name fp32");
    check(std::string(compute_dtype_name(ComputeDtype::BF16)) == "bf16", "name bf16");
    for (const std::string bad : {"", "FP32", "BF16", "fp16", "fp8", " bf16", "bf16 "}) {
        expect_throw([&] { (void)parse_compute_dtype(bad); },
                     "invalid compute dtype must fail closed: " + bad);
    }
    expect_throw([] { (void)compute_dtype_name(static_cast<ComputeDtype>(99)); },
                 "invalid ComputeDtype name must fail closed");

    // RNE boundaries (positive/negative, even/odd ties).
    check(bf16_rne_bits(float_from_bits(0x3f808000U)) == 0x3f80U, "even tie down");
    check(bf16_rne_bits(float_from_bits(0x3f818000U)) == 0x3f82U, "odd tie up");
    check(bf16_rne_bits(float_from_bits(0xbf808000U)) == 0xbf80U, "neg even tie");
    check(bf16_rne_bits(float_from_bits(0xbf818000U)) == 0xbf82U, "neg odd tie");
    // Exhaustive high-pattern x boundary-low sweep vs independent reference.
    const uint32_t lows[] = {0x0000U, 0x0001U, 0x3fffU, 0x4000U, 0x4001U,
                             0x7fffU, 0x8000U, 0x8001U, 0xbfffU, 0xc000U,
                             0xc001U, 0xffffU};
    for (uint32_t high = 0; high <= 0xffffU; high++) {
        for (uint32_t low : lows) {
            const uint32_t bits = (high << 16) | low;
            const float value = float_from_bits(bits);
            const uint16_t got = bf16_rne_bits(value);
            if (is_nan_bits(bits)) {
                const uint32_t wide = static_cast<uint32_t>(got) << 16;
                check(is_nan_bits(wide), "NaN must remain NaN");
                check((got & 0x0040U) != 0, "NaN must be quiet");
                check((got & 0x8000U) == (high & 0x8000U), "NaN sign preserved");
            } else {
                check(got == reference_bf16_bits(value),
                      "RNE mismatch at bits=" + std::to_string(bits));
            }
        }
        if (!is_nan_bits(high << 16)) {
            check(bf16_rne_bits(bf16_bits_to_float(static_cast<uint16_t>(high))) == high,
                  "non-NaN BF16 round trip must be exact");
        }
    }
    // NaN/Inf boundaries: NaN never rounds to infinity; Inf stays Inf.
    check(std::isnan(bf16_bits_to_float(bf16_rne_bits(float_from_bits(0x7f800001U)))),
          "signaling NaN must not round to infinity");
    check(bf16_rne_bits(float_from_bits(0x7f800000U)) == 0x7f80U, "+Inf stays +Inf");
    check(bf16_rne_bits(float_from_bits(0xff800000U)) == 0xff80U, "-Inf stays -Inf");
    check(std::isnan(bf16_bits_to_float(
              bf16_gemm_load_bits(static_cast<Bf16GemmKind>(99), nullptr, nullptr,
                                  1, 1, 1, 0, 0, 0, true))),
          "invalid GEMM opcode must poison rather than silently return zero");
}

// ---------------------------------------------------------------------------
// A/B/C/D. Geometry, identity semantics, finiteness, determinism at D448.
// ---------------------------------------------------------------------------
void test_d448_geometry_and_init(const std::string& data_dir,
                                 const std::string& init_path) {
    // Pack file pins (read-only inputs).
    const auto meta_bytes = read_bytes(data_dir + "/meta.json");
    const auto vocab_bytes = read_bytes(data_dir + "/vocab.json");
    check(option_roles_detail::sha256_hex(meta_bytes) == kMetaSha, "meta.json SHA pin");
    check(option_roles_detail::sha256_hex(vocab_bytes) == kVocabSha, "vocab.json SHA pin");
    const MetaInfo meta = load_meta(data_dir);
    check(meta.vocab_size == 16384 && meta.max_seq_len == 1024 && meta.k_max == 8,
          "ORDER_R1 meta V/T/K mismatch");
    check(meta.vocab_sha256 == kVocabSha, "meta vocab_sha256 pin");
    check(meta.option_roles.role_image_sha256 == kRoleImageSha, "role image SHA pin");

    // Init file pin (read-only input).
    const std::vector<uint8_t> init = read_bytes(init_path);
    check(init.size() == kInitBytes, "init byte count pin");
    check(option_roles_detail::sha256_hex(init) == kInitSha, "init SHA-256 pin");

    // A. Geometry under BOTH dtype configs (a1_pool=1 matches the intended
    // probe/train readout mode; a1_pool=0 checked invariant below).
    const ModelConfig fp32_cfg = geometry_config(meta, 448, 14, 10, 1792,
                                                 ComputeDtype::FP32, 1);
    const ModelConfig bf16_cfg = geometry_config(meta, 448, 14, 10, 1792,
                                                 ComputeDtype::BF16, 1);
    const param_init::Layout lay32 = param_init::compute_layout(fp32_cfg);
    const param_init::Layout lay16 = param_init::compute_layout(bf16_cfg);
    for (const auto* lay : {&lay32, &lay16}) {
        check(static_cast<uint64_t>(lay->num_params) == kD448Params,
              "D448 num_params pin");
        check(param_init::layout_sha256(*lay) == kD448LayoutSha, "D448 layout SHA pin");
    }
    check(layout_equal(lay32, lay16), "FP32/BF16 parameter layouts differ");
    check(fp32_cfg.d_model / fp32_cfg.n_heads <= 380, "d/H tile guard");
    {
        const size_t G = 256, d = 448, k_max = 8;
        const size_t fwd = (d + 6 * k_max + k_max * (G + 1)) * sizeof(float);
        const size_t bwd = (6 * k_max + 2 * k_max * (G + 1) + (G + 1)) * sizeof(float);
        check(fwd < 48u * 1024u && bwd < 48u * 1024u, "readout smem guard");
    }
    // a1_pool is runtime-only: layout/identity invariant at this geometry.
    const ModelConfig pool0_cfg = geometry_config(meta, 448, 14, 10, 1792,
                                                  ComputeDtype::BF16, 0);
    const param_init::Layout pool0_lay = param_init::compute_layout(pool0_cfg);
    check(layout_equal(lay16, pool0_lay) &&
              param_init::layout_sha256(pool0_lay) == kD448LayoutSha,
          "a1_pool changed layout at D448");

    // V2/V1 contexts and identities under both dtypes.
    const auto ctx32 = param_init::checkpoint_context_from_layout(fp32_cfg, lay32);
    const auto ctx16 = param_init::checkpoint_context_from_layout(bf16_cfg, lay16);
    const auto v1_ctx32 = checkpoint_context_from_config(fp32_cfg, kD448Params);
    const auto v1_ctx16 = checkpoint_context_from_config(bf16_cfg, kD448Params);
    const std::string id32 = option_roles_detail::checkpoint_identity_sha256(ctx32);
    const std::string id16 = option_roles_detail::checkpoint_identity_sha256(ctx16);
    check(id32 == kD448IdentitySha && id16 == kD448IdentitySha,
          "D448 V2 identity pin under both dtypes");
    check(option_roles_detail::checkpoint_identity_sha256(v1_ctx32) == kV1IdentitySha &&
              option_roles_detail::checkpoint_identity_sha256(v1_ctx16) == kV1IdentitySha,
          "V1 identity pin under both dtypes");
    check(id32 == id16, "compute dtype changed checkpoint identity");

    // D. Deterministic seed-42 host fills, bit-identical across dtypes/runs.
    std::vector<float> fill32a, fill32b, fill16;
    param_init::fill_host_params(fp32_cfg, lay32, 42, fill32a);
    param_init::fill_host_params(fp32_cfg, lay32, 42, fill32b);
    param_init::fill_host_params(bf16_cfg, lay16, 42, fill16);
    check(fill32a.size() == (size_t)kD448Params && fill16.size() == fill32a.size(),
          "host fill size != num_params");
    check(std::memcmp(fill32a.data(), fill32b.data(),
                      fill32a.size() * sizeof(float)) == 0,
          "seed-42 fills not bit-identical across runs");
    check(std::memcmp(fill32a.data(), fill16.data(),
                      fill32a.size() * sizeof(float)) == 0,
          "compute dtype changed master-weight host init");

    // B. Identity semantics: decode under BOTH dtype contexts, byte-identical
    // payload, byte-identical re-encode, deterministic repeated decode.
    const auto payload32 = option_roles_detail::decode_checkpoint(init, ctx32);
    const auto payload16 = option_roles_detail::decode_checkpoint(init, ctx16);
    const auto payload16b = option_roles_detail::decode_checkpoint(init, ctx16);
    for (const auto* p : {&payload32, &payload16, &payload16b}) {
        check(!p->legacy_raw && !p->legacy_role_only, "init decoded with legacy flags");
        check(p->size == (size_t)kD448Params * sizeof(float), "decoded payload size");
        check(std::memcmp(p->data, init.data() + 92, p->size) == 0,
              "decoded payload != init bytes+92");
    }
    check(std::memcmp(payload32.data, payload16.data, payload32.size) == 0 &&
              std::memcmp(payload16.data, payload16b.data, payload16.size) == 0,
          "decodes differ across dtypes or runs");
    const auto enc32 = option_roles_detail::encode_checkpoint(
        ctx32, payload32.data, payload32.size);
    const auto enc16 = option_roles_detail::encode_checkpoint(
        ctx16, payload16.data, payload16.size);
    check(enc32 == init && enc16 == init,
          "re-encode under either dtype must reproduce the exact init bytes");

    // B. Fail-closed rejections with BF16 SELECTED (identity-bound, not blanket).
    size_t legacy_rejections = 0;
    for (const auto& pin : kLegacyPins) {
        const ModelConfig lcfg = geometry_config(meta, pin.d_model, pin.n_heads,
                                                 pin.n_layers, pin.d_ff,
                                                 ComputeDtype::BF16, 1);
        const auto llay = param_init::compute_layout(lcfg);
        check(static_cast<uint64_t>(llay.num_params) == pin.num_params,
              std::string("legacy num_params pin: ") + pin.name);
        check(param_init::layout_sha256(llay) == pin.layout_sha,
              std::string("legacy layout pin: ") + pin.name);
        const auto lctx = param_init::checkpoint_context_from_layout(lcfg, llay);
        check(option_roles_detail::checkpoint_identity_sha256(lctx) == pin.identity_sha,
              std::string("legacy identity pin: ") + pin.name);
        check(decode_rejected(init, lctx),
              std::string("init accepted under legacy context: ") + pin.name);
        legacy_rejections++;
    }
    check(legacy_rejections == 4, "legacy rejection count");
    check(decode_rejected(init, v1_ctx16), "init accepted under V1 context (bf16)");
    // Wrong-geometry context (d_ff 1793): genuinely different layout/identity.
    const ModelConfig wrong_cfg = geometry_config(meta, 448, 14, 10, 1793,
                                                  ComputeDtype::BF16, 1);
    const auto wrong_lay = param_init::compute_layout(wrong_cfg);
    check(param_init::layout_sha256(wrong_lay) != kD448LayoutSha,
          "wrong-geometry layout must differ");
    const auto wrong_ctx = param_init::checkpoint_context_from_layout(wrong_cfg, wrong_lay);
    check(decode_rejected(init, wrong_ctx), "init accepted under wrong-geometry context");
    // Truncated and trailing-byte init rejected under the BF16 context.
    auto truncated = init;
    truncated.pop_back();
    check(decode_rejected(truncated, ctx16), "truncated init accepted");
    auto trailing = init;
    trailing.push_back(0);
    check(decode_rejected(trailing, ctx16), "trailing-byte init accepted");

    // C. Finite-value checks over the full real payload.
    const float* values = reinterpret_cast<const float*>(payload16.data);
    const size_t count = payload16.size / sizeof(float);
    check(count == (size_t)kD448Params, "payload float count");
    size_t nonfinite_fp32 = 0, nonfinite_bf16 = 0, nan_bf16 = 0;
    for (size_t i = 0; i < count; i++) {
        if (!std::isfinite(values[i])) nonfinite_fp32++;
        const uint16_t b = bf16_rne_bits(values[i]);
        if (!bf16_bits_finite(b)) {
          nonfinite_bf16++;
          if ((b & 0x007fU) != 0) nan_bf16++;
        }
        // Determinism of the conversion itself on a deterministic sample.
        if (i % 1000003U == 0)
            check(b == bf16_rne_bits(values[i]), "bf16 conversion not deterministic");
    }
    check(nonfinite_fp32 == 0, "init payload contains nonfinite fp32 values");
    check(nonfinite_bf16 == 0, "BF16 RNE of init payload produced Inf/NaN");
    check(nan_bf16 == 0, "BF16 RNE of finite init values produced NaN");

    std::printf("geometry: params=%llu layout=%s v2_identity=%s v1_identity=%s "
                "bytes=%zu dtype_invariant=true a1_pool_invariant=true\n",
                (unsigned long long)kD448Params, kD448LayoutSha, kD448IdentitySha,
                kV1IdentitySha, kInitBytes);
    std::printf("init: sha256=%s decode_fp32=PASS decode_bf16=PASS "
                "payload_byte_identical=true reencode_byte_identical=true "
                "legacy_v2_rejections=%zu v1_rejected=true wrong_geometry_rejected=true "
                "truncated_rejected=true trailing_rejected=true\n",
                kInitSha, legacy_rejections);
    std::printf("finite: payload_floats=%zu nonfinite_fp32=%zu nonfinite_bf16=%zu "
                "nan_bf16=%zu\n", count, nonfinite_fp32, nonfinite_bf16, nan_bf16);
}

// ---------------------------------------------------------------------------
// C/D. Host BF16 GEMM loads at real D448 shapes over real init slices.
// ---------------------------------------------------------------------------
struct GemmShape {
    Bf16GemmKind kind;
    int output_rows, output_cols, reduction_count, a_size, b_size;
};

GemmShape shape_for(Bf16GemmKind kind, int m, int k, int n) {
    if (kind == Bf16GemmKind::FORWARD) return {kind, m, n, k, m * k, k * n};
    if (kind == Bf16GemmKind::BACKWARD_A) return {kind, m, k, n, m * n, k * n};
    return {kind, k, n, m, m * k, m * n};
}

std::pair<float, float> direct_inputs(Bf16GemmKind kind,
                                      const std::vector<float>& A,
                                      const std::vector<float>& B,
                                      int k, int n, int row, int col, int red) {
    if (kind == Bf16GemmKind::FORWARD)
        return {A[row * k + red], B[red * n + col]};
    if (kind == Bf16GemmKind::BACKWARD_A)
        return {A[row * n + red], B[col * n + red]};
    return {A[red * k + row], B[red * n + col]};
}

// Runs one sampled GEMM reference twice; proves mapped==direct, finite, and
// bit-identical across runs. A/B are slices of the real init payload.
void run_gemm_sample(Bf16GemmKind kind, int m, int k, int n,
                     const float* a_src, const float* b_src,
                     int sample_rows, int sample_cols, const char* tag) {
    const GemmShape shape = shape_for(kind, m, k, n);
    std::vector<float> A(a_src, a_src + shape.a_size);
    std::vector<float> B(b_src, b_src + shape.b_size);
    check((int)A.size() == shape.a_size && (int)B.size() == shape.b_size,
          std::string(tag) + ": slice size");

    double first_run_hash = 0.0;
    for (int pass = 0; pass < 2; pass++) {
        double run_hash = 0.0;
        for (int row = 0; row < sample_rows; row++) {
            for (int col = 0; col < sample_cols; col++) {
                double expected = 0.0, mapped = 0.0;
                for (int red = 0; red < shape.reduction_count; red++) {
                    const auto direct = direct_inputs(kind, A, B, k, n, row, col, red);
                    expected += static_cast<double>(reference_bf16_float(direct.first)) *
                                static_cast<double>(reference_bf16_float(direct.second));
                    const float a = bf16_bits_to_float(bf16_gemm_load_bits(
                        kind, A.data(), B.data(), m, k, n, row, col, red, true));
                    const float b = bf16_bits_to_float(bf16_gemm_load_bits(
                        kind, A.data(), B.data(), m, k, n, row, col, red, false));
                    check(std::isfinite(a) && std::isfinite(b),
                          std::string(tag) + ": nonfinite GEMM input");
                    mapped += static_cast<double>(a) * static_cast<double>(b);
                }
                check(mapped == expected,
                      std::string(tag) + ": GEMM mapping differs from direct reference");
                check(std::isfinite(mapped),
                      std::string(tag) + ": nonfinite GEMM output");
                run_hash += mapped * (row + 1) * (col + 3);
            }
        }
        // Zero-padding at the reduction boundary must not dereference inputs.
        for (bool load_a : {true, false}) {
            check(bf16_gemm_load_bits(kind, A.data(), B.data(), m, k, n,
                                      0, 0, shape.reduction_count, load_a) == 0,
                  std::string(tag) + ": reduction boundary must be zero padding");
            check(bf16_gemm_load_bits(kind, nullptr, nullptr, m, k, n,
                                      0, 0, shape.reduction_count, load_a) == 0,
                  std::string(tag) + ": padded load must not dereference inputs");
        }
        if (pass == 0) first_run_hash = run_hash;
        else check(run_hash == first_run_hash,
                   std::string(tag) + ": GEMM reference not deterministic across runs");
    }
    std::printf("gemm_%s: m=%d k=%d n=%d sample=%dx%d reduction=%d "
                "mapped_equals_direct=true finite=true deterministic=true\n",
                tag, m, k, n, sample_rows, sample_cols, shape.reduction_count);
}

void test_d448_gemm(const std::string& data_dir, const std::string& init_path) {
    const MetaInfo meta = load_meta(data_dir);
    const ModelConfig bf16_cfg = geometry_config(meta, 448, 14, 10, 1792,
                                                 ComputeDtype::BF16, 1);
    const param_init::Layout lay = param_init::compute_layout(bf16_cfg);
    const auto ctx = param_init::checkpoint_context_from_layout(bf16_cfg, lay);
    const std::vector<uint8_t> init = read_bytes(init_path);
    const auto payload = option_roles_detail::decode_checkpoint(init, ctx);
    const float* p = reinterpret_cast<const float*>(payload.data);

    // Real D448 shapes with real init slices (layer 0 gate/up are [d, ff] =
    // [448, 1792] row-major; tok_emb prefix is [448, 448] row-major).
    const float* tok_emb = p + lay.off_tok_emb;            // V x d, leading dim d
    const float* gate0 = p + lay.off_gate[0];              // d x ff, leading dim ff
    const float* up0 = p + lay.off_up[0];                  // d x ff, leading dim ff
    check(lay.off_gate[0] >= 0 && lay.off_up[0] >= 0, "layer-0 gate/up offsets");

    // FORWARD: C[448,1792] = A[448,448] @ B[448,1792] (reduction k=448).
    run_gemm_sample(Bf16GemmKind::FORWARD, 448, 448, 1792,
                    tok_emb, gate0, 64, 256, "forward");
    // BACKWARD_A: dA[448,448] = dC[448,1792] @ B[448,1792]^T (reduction n=1792).
    run_gemm_sample(Bf16GemmKind::BACKWARD_A, 448, 448, 1792,
                    up0, gate0, 64, 64, "backward_a");
    // BACKWARD_B: dB[448,1792] = A[448,448]^T @ dC[448,1792] (reduction m=448).
    run_gemm_sample(Bf16GemmKind::BACKWARD_B, 448, 448, 1792,
                    tok_emb, up0, 64, 256, "backward_b");
}

// ---------------------------------------------------------------------------
// E. Guard preservation at the D448 geometry under both dtypes.
// ---------------------------------------------------------------------------
void test_d448_guards(const std::string& data_dir) {
    const MetaInfo meta = load_meta(data_dir);
    // native_tc_attn requires BF16 *and* is restricted to D128/Q4/KV2/L4/F512:
    // at D448 it must fail closed under BOTH dtypes (probe argv must not use it).
    for (ComputeDtype dtype : {ComputeDtype::FP32, ComputeDtype::BF16}) {
        ModelConfig cfg = geometry_config(meta, 448, 14, 10, 1792, dtype, 1);
        cfg.native_tc_attn = 1;
        expect_throw([&] { (void)param_init::compute_layout(cfg); },
                     "native_tc_attn at D448 must fail closed");
    }
    // native_bwd_splitk requires BF16; under FP32 it fails closed, under BF16
    // it validates and leaves the parameter layout bit-identical.
    ModelConfig fp32_splitk = geometry_config(meta, 448, 14, 10, 1792,
                                              ComputeDtype::FP32, 1);
    fp32_splitk.native_bwd_splitk = 4;
    expect_throw([&] { (void)param_init::compute_layout(fp32_splitk); },
                 "native_bwd_splitk under FP32 must fail closed");
    ModelConfig bf16_splitk = geometry_config(meta, 448, 14, 10, 1792,
                                              ComputeDtype::BF16, 1);
    bf16_splitk.native_bwd_splitk = 4;
    const auto base_lay = param_init::compute_layout(
        geometry_config(meta, 448, 14, 10, 1792, ComputeDtype::BF16, 1));
    const auto splitk_lay = param_init::compute_layout(bf16_splitk);
    check(layout_equal(base_lay, splitk_lay) &&
              param_init::layout_sha256(splitk_lay) == kD448LayoutSha,
          "native_bwd_splitk changed the D448 parameter layout");
    ModelConfig bad_splitk = geometry_config(meta, 448, 14, 10, 1792,
                                             ComputeDtype::BF16, 1);
    bad_splitk.native_bwd_splitk = 65;
    expect_throw([&] { (void)param_init::compute_layout(bad_splitk); },
                 "native_bwd_splitk outside [0,64] must fail closed");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <target_data_dir> <init_checkpoint>\n", argv[0]);
        return 2;
    }
    test_dtype_defaults_and_guards();
    test_d448_geometry_and_init(argv[1], argv[2]);
    test_d448_gemm(argv[1], argv[2]);
    test_d448_guards(argv[1]);
    std::printf("D448_BF16_CPU_PASS checks=%d aggregate_only=true cuda_executed=false "
                "gpu_submitted=false\n", checks);
    return 0;
}
