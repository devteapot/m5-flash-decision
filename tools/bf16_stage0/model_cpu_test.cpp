// CPU-only Stage 0 evidence for the BF16 model pin. No CUDA compiler, device,
// training process, or job is used. The real pinned metadata and init
// checkpoint are read-only inputs; output is aggregate hashes/counts only.
//
// Usage: model_cpu_test <data_dir> <init_checkpoint>

#include "src/model.h"
#include "src/param_init.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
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

// Independent conversion formulation: inspect the discarded low 16 bits and
// increment the retained high bits only above a tie or at an odd tie.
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

void test_dtype_and_conversion() {
    ModelConfig defaults;
    check(defaults.compute_dtype == ComputeDtype::FP32, "ModelConfig default must be FP32");
    check(parse_compute_dtype("fp32") == ComputeDtype::FP32, "parse fp32");
    check(parse_compute_dtype("bf16") == ComputeDtype::BF16, "parse bf16");
    check(std::string(compute_dtype_name(ComputeDtype::FP32)) == "fp32", "name fp32");
    check(std::string(compute_dtype_name(ComputeDtype::BF16)) == "bf16", "name bf16");
    for (const std::string bad : {"", "FP32", "BF16", "fp16", "fp8", " bf16", "bf16 "}) {
        expect_throw([&] { (void)parse_compute_dtype(bad); },
                     "invalid compute dtype must fail closed: " + bad);
    }
    expect_throw([] { (void)compute_dtype_name(static_cast<ComputeDtype>(99)); },
                 "invalid ComputeDtype name must fail closed");

    // Explicit round-to-nearest-even boundaries.
    check(bf16_rne_bits(float_from_bits(0x3f808000U)) == 0x3f80U,
          "positive even tie rounds down");
    check(bf16_rne_bits(float_from_bits(0x3f818000U)) == 0x3f82U,
          "positive odd tie rounds up");
    check(bf16_rne_bits(float_from_bits(0x3f807fffU)) == 0x3f80U,
          "below tie rounds down");
    check(bf16_rne_bits(float_from_bits(0x3f808001U)) == 0x3f81U,
          "above tie rounds up");
    check(bf16_rne_bits(float_from_bits(0xbf808000U)) == 0xbf80U,
          "negative even tie rounds toward zero");
    check(bf16_rne_bits(float_from_bits(0xbf818000U)) == 0xbf82U,
          "negative odd tie rounds away from zero");

    // Every retained high-bit pattern crossed with boundary low-bit patterns.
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
                check((got & 0x8000U) == (high & 0x8000U), "NaN sign must be preserved");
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
    check(std::isnan(bf16_bits_to_float(bf16_rne_bits(float_from_bits(0x7f800001U)))),
          "signaling NaN must not round to infinity");
    check(std::isnan(bf16_bits_to_float(
              bf16_gemm_load_bits(static_cast<Bf16GemmKind>(99), nullptr, nullptr,
                                  1, 1, 1, 0, 0, 0, true))),
          "invalid GEMM opcode must poison rather than silently return zero");
}

bool same_layout(const param_init::Layout& a, const param_init::Layout& b) {
    return a.off_tok_emb == b.off_tok_emb && a.off_ln1 == b.off_ln1 &&
           a.off_q == b.off_q && a.off_k == b.off_k && a.off_v == b.off_v &&
           a.off_out == b.off_out && a.off_ln2 == b.off_ln2 &&
           a.off_gate == b.off_gate && a.off_up == b.off_up &&
           a.off_down == b.off_down && a.off_ln_final == b.off_ln_final &&
           a.off_head == b.off_head && a.off_mu == b.off_mu &&
           a.off_tau == b.off_tau && a.off_ssm_wdown == b.off_ssm_wdown &&
           a.off_ssm_Ud == b.off_ssm_Ud && a.off_ssm_Ub == b.off_ssm_Ub &&
           a.off_ssm_Uc == b.off_ssm_Uc && a.off_ssm_A == b.off_ssm_A &&
           a.off_ssm_D == b.off_ssm_D && a.num_params == b.num_params;
}

void test_layout_and_checkpoint(const std::string& data_dir,
                                const std::string& init_path) {
    const MetaInfo meta = load_meta(data_dir);
    check(meta.vocab_size == 16384 && meta.max_seq_len == 1024 && meta.k_max == 8,
          "pinned meta V/T/K mismatch");
    ModelConfig fp32 = model_config_from_meta(meta);
    fp32.d_model = 128;
    fp32.n_heads = 4;
    fp32.n_layers = 4;
    fp32.d_ff = 512;
    ModelConfig bf16 = fp32;
    bf16.compute_dtype = ComputeDtype::BF16;

    const param_init::Layout lay32 = param_init::compute_layout(fp32);
    const param_init::Layout lay16 = param_init::compute_layout(bf16);
    check(lay32.num_params == 3017856, "pinned parameter count mismatch");
    check(same_layout(lay32, lay16), "compute dtype changed parameter layout");

    std::vector<float> init32, init16, init32_repeat;
    param_init::fill_host_params(fp32, lay32, 42, init32);
    param_init::fill_host_params(bf16, lay16, 42, init16);
    param_init::fill_host_params(fp32, lay32, 42, init32_repeat);
    check(init32.size() == 3017856 && init16.size() == init32.size(),
          "host init size mismatch");
    check(std::memcmp(init32.data(), init16.data(), init32.size() * sizeof(float)) == 0,
          "compute dtype changed master-weight initialization");
    check(std::memcmp(init32.data(), init32_repeat.data(),
                      init32.size() * sizeof(float)) == 0,
          "host initialization is not deterministic");

    const auto ctx32 = checkpoint_context_from_config(fp32, lay32.num_params);
    const auto ctx16 = checkpoint_context_from_config(bf16, lay16.num_params);
    const std::string identity32 = option_roles_detail::checkpoint_identity_sha256(ctx32);
    const std::string identity16 = option_roles_detail::checkpoint_identity_sha256(ctx16);
    const std::string expected_identity =
        "50008313ed6640bd7ccd3d195cd81014d2a9f38b24856f2071bb16100303f874";
    check(identity32 == expected_identity && identity16 == expected_identity,
          "checkpoint identity changed across compute dtypes");

    const std::vector<uint8_t> bytes = read_bytes(init_path);
    check(bytes.size() == 12071516, "init checkpoint byte count mismatch");
    check(option_roles_detail::sha256_hex(bytes) ==
              "3bcea5cf23a5ebd23ab4d527be64649c39e90a4366aa2f37d6461dff0f36c329",
          "init checkpoint SHA-256 mismatch");
    const auto payload32 = option_roles_detail::decode_checkpoint(bytes, ctx32);
    const auto payload16 = option_roles_detail::decode_checkpoint(bytes, ctx16);
    check(payload32.size == 3017856U * sizeof(float) && payload16.size == payload32.size,
          "decoded init payload size mismatch");
    check(std::memcmp(payload32.data, payload16.data, payload32.size) == 0,
          "precisions decoded different init payloads");
    check(option_roles_detail::sha256_hex(payload32.data, payload32.size) ==
              option_roles_detail::sha256_hex(payload16.data, payload16.size),
          "decoded init payload hashes differ");
    const auto encoded32 = option_roles_detail::encode_checkpoint(
        ctx32, payload32.data, payload32.size);
    const auto encoded16 = option_roles_detail::encode_checkpoint(
        ctx16, payload16.data, payload16.size);
    check(encoded32 == bytes && encoded16 == bytes,
          "checkpoint encoding changed across compute dtypes");

    std::printf("layout: params=%d V=%d T=%d K=%d d=%d H=%d L=%d ff=%d; "
                "FP32/BF16 layout and master init bit-identical\n",
                lay32.num_params, meta.vocab_size, meta.max_seq_len, meta.k_max,
                fp32.d_model, fp32.n_heads, fp32.n_layers, fp32.d_ff);
    std::printf("checkpoint: identity=%s init_sha256=%s payload_sha256=%s "
                "bytes=%zu payload_bytes=%zu; both precisions decode/re-encode identically\n",
                identity32.c_str(), option_roles_detail::sha256_hex(bytes).c_str(),
                option_roles_detail::sha256_hex(payload32.data, payload32.size).c_str(),
                bytes.size(), payload32.size);
}

struct GemmShape {
    Bf16GemmKind kind;
    int output_rows;
    int output_cols;
    int reduction_count;
    int a_size;
    int b_size;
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

void test_gemm_mapping_and_padding() {
    constexpr int m = 19, k = 17, n = 23;  // deliberately not tile multiples
    for (Bf16GemmKind kind : {Bf16GemmKind::FORWARD, Bf16GemmKind::BACKWARD_A,
                              Bf16GemmKind::BACKWARD_B}) {
        const GemmShape shape = shape_for(kind, m, k, n);
        std::vector<float> A(shape.a_size), B(shape.b_size);
        for (size_t i = 0; i < A.size(); i++)
            A[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25f +
                   (i % 3 == 0 ? 0.00390625f : 0.0f);
        for (size_t i = 0; i < B.size(); i++)
            B[i] = static_cast<float>(static_cast<int>(i % 11) - 5) * 0.125f +
                   (i % 4 == 0 ? 0.01171875f : 0.0f);

        for (int row = 0; row < shape.output_rows; row++) {
            for (int col = 0; col < shape.output_cols; col++) {
                double expected = 0.0, mapped = 0.0, padded = 0.0;
                for (int red = 0; red < shape.reduction_count; red++) {
                    const auto direct = direct_inputs(kind, A, B, k, n, row, col, red);
                    expected += static_cast<double>(reference_bf16_float(direct.first)) *
                                static_cast<double>(reference_bf16_float(direct.second));
                    const float a = bf16_bits_to_float(bf16_gemm_load_bits(
                        kind, A.data(), B.data(), m, k, n, row, col, red, true));
                    const float b = bf16_bits_to_float(bf16_gemm_load_bits(
                        kind, A.data(), B.data(), m, k, n, row, col, red, false));
                    mapped += static_cast<double>(a) * static_cast<double>(b);
                }
                const int padded_reduction = (shape.reduction_count + 15) / 16 * 16;
                for (int red = 0; red < padded_reduction; red++) {
                    const float a = bf16_bits_to_float(bf16_gemm_load_bits(
                        kind, A.data(), B.data(), m, k, n, row, col, red, true));
                    const float b = bf16_bits_to_float(bf16_gemm_load_bits(
                        kind, A.data(), B.data(), m, k, n, row, col, red, false));
                    padded += static_cast<double>(a) * static_cast<double>(b);
                }
                check(mapped == expected, "GEMM mapping/conversion differs from direct reference");
                check(padded == expected, "zero-padded reduction changed GEMM result");
            }
        }

        for (bool load_a : {true, false}) {
            check(bf16_gemm_load_bits(kind, A.data(), B.data(), m, k, n,
                                      0, 0, -1, load_a) == 0,
                  "negative reduction must be zero padding");
            check(bf16_gemm_load_bits(kind, A.data(), B.data(), m, k, n,
                                      0, 0, shape.reduction_count, load_a) == 0,
                  "reduction boundary must be zero padding");
            check(bf16_gemm_load_bits(kind, nullptr, nullptr, m, k, n,
                                      0, 0, shape.reduction_count, load_a) == 0,
                  "padded load must not dereference inputs");
            if (load_a) {
                check(bf16_gemm_load_bits(kind, A.data(), B.data(), m, k, n,
                                          -1, 0, 0, true) == 0 &&
                      bf16_gemm_load_bits(kind, A.data(), B.data(), m, k, n,
                                          shape.output_rows, 0, 0, true) == 0,
                      "A output-row bounds must be zero padding");
            } else {
                check(bf16_gemm_load_bits(kind, A.data(), B.data(), m, k, n,
                                          0, -1, 0, false) == 0 &&
                      bf16_gemm_load_bits(kind, A.data(), B.data(), m, k, n,
                                          0, shape.output_cols, 0, false) == 0,
                      "B output-col bounds must be zero padding");
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <data_dir> <init_checkpoint>\n", argv[0]);
        return 2;
    }
    test_dtype_and_conversion();
    test_layout_and_checkpoint(argv[1], argv[2]);
    test_gemm_mapping_and_padding();
    std::printf("BF16_STAGE0_MODEL_CPU_OK checks=%d aggregate_only=true cuda_executed=false\n",
                checks);
    return 0;
}
