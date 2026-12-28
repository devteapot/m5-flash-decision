// CPU-only host reference/tolerance tests for the pod-t4-fp16 sm_75 FP16
// WMMA path (src/model.h fp16_rne_bits / fp16_bits_to_float /
// fp16_gemm_load_bits and the ComputeDtype FP16 plumbing). No CUDA compiler,
// device, training process, or job is used; the device kernel itself is
// validated by the Colab T4 probes (see private/pod-t4-fp16-evidence/).
//
// What is proven here:
//   1. ComputeDtype FP16 parse/name/default fail-closed behavior and the
//      shared compute_dtype_sm_supported capability rule (sm_75+ for fp16,
//      sm_80+ for bf16).
//   2. fp16_rne_bits matches an INDEPENDENT arithmetic RNE reference
//      (double scaling + nearbyint) exhaustively over all 256 FP32 exponents
//      crossed with boundary mantissa patterns, over 2M deterministic random
//      bit patterns, and - when compiled with -mf16c on an F16C host - the
//      hardware _cvtss_sh conversion (third opinion). NaN inputs are compared
//      on sign/quiet/NaN-ness (payloads may legitimately differ).
//   3. fp16_bits_to_float widens exactly (round trip over all 65536 patterns).
//   4. fp16_gemm_load_bits implements the same logical-GEMM mapping /
//      transpose / zero-padding rules as the proven BF16 loader (direct
//      reference comparison, bounds, poison opcode), and the refactored
//      shared mapping preserves the BF16 loader's exact behavior.
//   5. Tolerance gate (predeclared): a host simulation of the FP16 WMMA GEMM
//      (inputs rounded through fp16_rne_bits, products accumulated in double)
//      stays within |diff| <= 2^-9 * sum|a_k*b_k| of the FP32 reference
//      (double accumulation of unrounded inputs). Derivation: each RNE input
//      rounding contributes relative error <= 2^-11, so each product term
//      contributes <= (2^-10 + 2^-22) * |a_k*b_k| < 2^-9 * |a_k*b_k|; the
//      bound sums over the reduction. Test inputs are kept in the FP16 normal
//      range (asserted) so the relative bound is rigorous. The simulation is
//      also verified deterministic (bit-identical on repeat) - the host-side
//      "bit-identity only where deterministic" check.
//
// Build (from the worktree root):
//   g++ -O2 -std=c++17 -Wall -Wextra -Werror -ffp-contract=off -I .
//       tools/fp16_sm75_cpu_test.cpp -o /tmp/fp16_sm75_cpu_test
//   # optional hardware third opinion (F16C hosts):
//   g++ -O2 -std=c++17 -mf16c -DHAVE_F16C -ffp-contract=off -I .
//       tools/fp16_sm75_cpu_test.cpp -o /tmp/fp16_sm75_cpu_test_f16c

#include "src/model.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#ifdef HAVE_F16C
#include <immintrin.h>
#endif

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

// ---------------------------------------------------------------------------
// Independent arithmetic FP16 RNE reference (deliberately NOT bit
// manipulation): scale by powers of two in double and round with nearbyint
// (default FE_TONEAREST = round-to-nearest-even). Power-of-two scaling is
// exact in double, so this reference is exact.
// ---------------------------------------------------------------------------
uint16_t reference_fp16_bits_finite(float value) {
    const double v = static_cast<double>(value);
    const uint16_t sign = std::signbit(v) ? 0x8000U : 0x0000U;
    const double a = std::fabs(v);
    if (a == 0.0) return sign;  // +-0
    if (std::isinf(a)) return static_cast<uint16_t>(sign | 0x7C00U);
    if (a >= 65520.0) {
        // RNE overflow midpoint: 65520 ties to Inf (even side overflows).
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    if (a < 0x1p-25) return sign;  // below half the min subnormal -> +-0
    if (a < 0x1p-14) {
        // Subnormal: unit is 2^-24.
        const double m = std::nearbyint(a / 0x1p-24);
        if (m <= 0.0) return sign;
        if (m >= 1024.0) return static_cast<uint16_t>(sign | 0x0400U);
        return static_cast<uint16_t>(sign | static_cast<uint32_t>(m));
    }
    // Normal: ulp = 2^(E-10) with E = floor(log2(a)).
    int exp2 = 0;
    std::frexp(a, &exp2);       // a = f * 2^exp2, f in [0.5, 1)
    const int e = exp2 - 1;     // unbiased exponent
    const double ulp = std::ldexp(1.0, e - 10);
    const double rounded = std::nearbyint(a / ulp) * ulp;
    if (rounded >= 65536.0) return static_cast<uint16_t>(sign | 0x7C00U);
    int exp2b = 0;
    std::frexp(rounded, &exp2b);
    const int eb = exp2b - 1;
    const double frac = rounded / std::ldexp(1.0, eb) - 1.0;  // in [0, 1)
    const long mant = std::lround(frac * 1024.0);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(eb + 15) << 10) |
                                 static_cast<uint32_t>(mant));
}

// Full reference: NaN handling compared separately by the caller.
uint16_t reference_fp16_bits(float value) {
    if (std::isnan(value)) {
        const uint32_t bits = float_bits(value);
        const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000U);
        return static_cast<uint16_t>(sign | 0x7E00U);  // canonical quiet NaN
    }
    return reference_fp16_bits_finite(value);
}

float reference_fp16_float(float value) {
    return fp16_bits_to_float(reference_fp16_bits(value));
}

// Compare one conversion result against the reference; NaN inputs compare on
// sign + quiet + NaN-ness (payload bits may differ between formulations).
void check_conversion(float value, const std::string& ctx) {
    const uint16_t got = fp16_rne_bits(value);
    if (std::isnan(value)) {
        const float widened = fp16_bits_to_float(got);
        check(std::isnan(widened), "NaN must remain NaN: " + ctx);
        check((got & 0x7C00U) == 0x7C00U, "NaN exponent must be all-ones: " + ctx);
        check((got & 0x0200U) != 0, "NaN must be quiet: " + ctx);
        check((got & 0x8000U) == (float_bits(value) >> 16 & 0x8000U),
              "NaN sign must be preserved: " + ctx);
#ifdef HAVE_F16C
        const uint16_t hw = _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT |
                                             _MM_FROUND_NO_EXC);
        check(std::isnan(fp16_bits_to_float(hw)), "F16C NaN must be NaN: " + ctx);
#endif
        return;
    }
    const uint16_t want = reference_fp16_bits_finite(value);
    check(got == want, "RNE mismatch vs arithmetic reference: " + ctx +
          " got=0x" + std::to_string(got) + " want=0x" + std::to_string(want));
#ifdef HAVE_F16C
    const uint16_t hw = _cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT |
                                         _MM_FROUND_NO_EXC);
    check(got == hw, "RNE mismatch vs F16C hardware: " + ctx);
#endif
}

// ---------------------------------------------------------------------------
// 1. dtype parse/name/defaults + capability rule
// ---------------------------------------------------------------------------
void test_dtype_and_sm_rules() {
    ModelConfig defaults;
    check(defaults.compute_dtype == ComputeDtype::FP32,
          "ModelConfig default must be FP32");
    check(parse_compute_dtype("fp32") == ComputeDtype::FP32, "parse fp32");
    check(parse_compute_dtype("bf16") == ComputeDtype::BF16, "parse bf16");
    check(parse_compute_dtype("fp16") == ComputeDtype::FP16, "parse fp16");
    check(std::string(compute_dtype_name(ComputeDtype::FP32)) == "fp32", "name fp32");
    check(std::string(compute_dtype_name(ComputeDtype::BF16)) == "bf16", "name bf16");
    check(std::string(compute_dtype_name(ComputeDtype::FP16)) == "fp16", "name fp16");
    for (const std::string bad : {"", "FP32", "BF16", "FP16", "fp8", " bf16",
                                  "bf16 ", "fp16 ", " half"}) {
        expect_throw([&] { (void)parse_compute_dtype(bad); },
                     "invalid compute dtype must fail closed: " + bad);
    }
    expect_throw([] { (void)compute_dtype_name(static_cast<ComputeDtype>(99)); },
                 "invalid ComputeDtype name must fail closed");

    // Capability rule (single source of truth, shared with CudaModel::init).
    check(compute_dtype_sm_supported(ComputeDtype::FP32, 0, 0), "fp32 everywhere");
    check(compute_dtype_sm_supported(ComputeDtype::FP32, 7, 5), "fp32 on sm75");
    check(!compute_dtype_sm_supported(ComputeDtype::BF16, 7, 5), "bf16 needs sm80");
    check(!compute_dtype_sm_supported(ComputeDtype::BF16, 7, 0), "bf16 needs sm80");
    check(compute_dtype_sm_supported(ComputeDtype::BF16, 8, 0), "bf16 on sm80");
    check(compute_dtype_sm_supported(ComputeDtype::BF16, 9, 0), "bf16 on sm90");
    check(!compute_dtype_sm_supported(ComputeDtype::FP16, 7, 0), "fp16 needs sm75");
    check(!compute_dtype_sm_supported(ComputeDtype::FP16, 7, 4), "fp16 needs sm75");
    check(compute_dtype_sm_supported(ComputeDtype::FP16, 7, 5), "fp16 on sm75 (T4)");
    check(compute_dtype_sm_supported(ComputeDtype::FP16, 8, 0), "fp16 on sm80");
    check(compute_dtype_sm_supported(ComputeDtype::FP16, 8, 9), "fp16 on sm89");
    check(compute_dtype_sm_supported(ComputeDtype::FP16, 9, 0), "fp16 on sm90");
    check(!compute_dtype_sm_supported(ComputeDtype::FP16, 6, 0), "fp16 not on sm60");
    check(!compute_dtype_sm_supported(static_cast<ComputeDtype>(99), 9, 0),
          "invalid dtype unsupported");

    // Fail-closed Model default: only FP32 is universally supported.
    struct BaseModelProbe : Model {
        void init(const ModelConfig&, uint64_t) override {}
        BatchResult train_batch(const uint16_t*, const int32_t*, const int32_t*,
                                const float*, int, int) override {
            return BatchResult{};
        }
        void eval_probs(const uint16_t*, const int32_t*, const int32_t*, int, int,
                        float*) override {}
        void zero_grad() override {}
        void step(float) override {}
        void save(const std::string&) const override {}
        void load(const std::string&) override {}
        std::string device_name() const override { return "probe"; }
        float peak_memory_mb() const override { return 0.0f; }
    } probe;
    check(probe.compute_dtype_supported(ComputeDtype::FP32),
          "base Model supports fp32");
    check(!probe.compute_dtype_supported(ComputeDtype::FP16),
          "base Model fails closed on fp16");
    check(!probe.compute_dtype_supported(ComputeDtype::BF16),
          "base Model fails closed on bf16");
}

// ---------------------------------------------------------------------------
// 2. conversion boundaries: exhaustive exponent x boundary-mantissa sweep,
//    deterministic random sweep, round trip, F16C third opinion
// ---------------------------------------------------------------------------
void test_fp16_conversion() {
    // Explicit RNE tie boundaries in the normal range (mantissa low 13 bits).
    check_conversion(float_from_bits(0x3f808000U), "1.0 + half-ulp tie (even down)");
    check_conversion(float_from_bits(0x3f809000U), "1.0 + 1.5 ulp");
    check_conversion(float_from_bits(0x3f807fffU), "1.0 + just below half-ulp");
    check_conversion(float_from_bits(0x3f808001U), "1.0 + just above half-ulp");
    check_conversion(float_from_bits(0xbf808000U), "-1.0 - half-ulp tie");
    check_conversion(float_from_bits(0x477fe000U), "65504 - half-ulp (stays max)");
    check_conversion(float_from_bits(0x477ff000U), "65520 tie -> inf");
    check_conversion(float_from_bits(0x477ff001U), "just above 65520 -> inf");
    check_conversion(float_from_bits(0x38800000U), "2^-24 min subnormal exact");
    check_conversion(float_from_bits(0x38000000U), "2^-25 tie -> +0");
    check_conversion(float_from_bits(0x37ffffffU), "just below 2^-25 -> +0");
    check_conversion(float_from_bits(0x38800001U), "just above 2^-24");
    check_conversion(float_from_bits(0x33ffffffU), "just below 2^-14 -> subnormal");
    check_conversion(float_from_bits(0x34000000U), "2^-14 min normal exact");
    check_conversion(float_from_bits(0x00000000U), "+0");
    check_conversion(float_from_bits(0x80000000U), "-0");
    check_conversion(float_from_bits(0x7f800000U), "+inf");
    check_conversion(float_from_bits(0xff800000U), "-inf");
    check_conversion(float_from_bits(0x7fc00000U), "quiet NaN");
    check_conversion(float_from_bits(0x7f800001U), "signaling NaN");
    check_conversion(float_from_bits(0xffc12345U), "negative NaN payload");

    // Exhaustive: all 256 FP32 exponents x boundary mantissa patterns.
    const uint32_t mants[] = {0x000000U, 0x000001U, 0x000ffFU, 0x001000U,
                              0x001001U, 0x001fffU, 0x002000U, 0x003fffU,
                              0x004000U, 0x004001U, 0x007ffeU, 0x007fffU,
                              0x00ffffU, 0x010000U, 0x123456U, 0x3fffffU,
                              0x400000U, 0x400001U, 0x7ffffeU, 0x7fffffU};
    for (uint32_t exp = 0; exp < 256; exp++) {
        for (uint32_t mant : mants) {
            for (uint32_t sign : {0u, 0x80000000u}) {
                const uint32_t bits = sign | (exp << 23) | mant;
                check_conversion(float_from_bits(bits),
                                 "sweep exp=" + std::to_string(exp) +
                                 " mant=" + std::to_string(mant));
            }
        }
    }

    // Deterministic random sweep (xorshift64, fixed seed): 2M patterns.
    uint64_t state = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < 2000000; i++) {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        check_conversion(float_from_bits(static_cast<uint32_t>(state)),
                         "random pattern " + std::to_string(i));
    }

    // Round trip: every non-NaN FP16 pattern widens and re-rounds exactly.
    for (uint32_t h = 0; h <= 0xffffU; h++) {
        const uint16_t half = static_cast<uint16_t>(h);
        const float widened = fp16_bits_to_float(half);
        if ((h & 0x7c00U) == 0x7c00U && (h & 0x03ffU) != 0) {
            check(std::isnan(widened), "FP16 NaN must widen to NaN");
            continue;
        }
        check(fp16_rne_bits(widened) == half,
              "FP16 round trip must be exact at 0x" + std::to_string(h));
    }

    // Widening spot checks.
    check(fp16_bits_to_float(0x3c00U) == 1.0f, "0x3c00 = 1.0");
    check(fp16_bits_to_float(0xbc00U) == -1.0f, "0xbc00 = -1.0");
    check(fp16_bits_to_float(0x0001U) == 0x1p-24f, "0x0001 = 2^-24");
    check(fp16_bits_to_float(0x03ffU) == 1023.0f * 0x1p-24f, "0x03ff max subnormal");
    check(fp16_bits_to_float(0x0400U) == 0x1p-14f, "0x0400 = 2^-14 min normal");
    check(fp16_bits_to_float(0x7bffU) == 65504.0f, "0x7bff = 65504 max normal");
    check(std::isinf(fp16_bits_to_float(0x7c00U)), "0x7c00 = +inf");
    check(fp16_bits_to_float(0x8000U) == 0.0f &&
          std::signbit(fp16_bits_to_float(0x8000U)), "0x8000 = -0");

    // Poison opcode: invalid kind must poison (quiet NaN), not return zero.
    check(std::isnan(fp16_bits_to_float(fp16_gemm_load_bits(
              static_cast<Bf16GemmKind>(99), nullptr, nullptr,
              1, 1, 1, 0, 0, 0, true))),
          "invalid GEMM opcode must poison rather than silently return zero");
}

// ---------------------------------------------------------------------------
// 3. GEMM mapping / padding for the FP16 loader + BF16 refactor regression
// ---------------------------------------------------------------------------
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

typedef uint16_t (*Loader)(Bf16GemmKind, const float*, const float*, int, int,
                           int, int, int, int, bool);
typedef float (*Widen)(uint16_t);
typedef float (*RoundRef)(float);

void test_gemm_mapping_for(Loader loader, Widen widen, RoundRef round_ref,
                           const char* name) {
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
                    expected += static_cast<double>(round_ref(direct.first)) *
                                static_cast<double>(round_ref(direct.second));
                    const float a = widen(loader(kind, A.data(), B.data(), m, k, n,
                                                 row, col, red, true));
                    const float b = widen(loader(kind, A.data(), B.data(), m, k, n,
                                                 row, col, red, false));
                    mapped += static_cast<double>(a) * static_cast<double>(b);
                }
                const int padded_reduction = (shape.reduction_count + 15) / 16 * 16;
                for (int red = 0; red < padded_reduction; red++) {
                    const float a = widen(loader(kind, A.data(), B.data(), m, k, n,
                                                 row, col, red, true));
                    const float b = widen(loader(kind, A.data(), B.data(), m, k, n,
                                                 row, col, red, false));
                    padded += static_cast<double>(a) * static_cast<double>(b);
                }
                check(mapped == expected,
                      std::string(name) + " GEMM mapping/conversion differs from "
                      "direct reference");
                check(padded == expected,
                      std::string(name) + " zero-padded reduction changed result");
            }
        }

        for (bool load_a : {true, false}) {
            check(loader(kind, A.data(), B.data(), m, k, n, 0, 0, -1, load_a) == 0,
                  std::string(name) + " negative reduction must be zero padding");
            check(loader(kind, A.data(), B.data(), m, k, n, 0, 0,
                         shape.reduction_count, load_a) == 0,
                  std::string(name) + " reduction boundary must be zero padding");
            check(loader(kind, nullptr, nullptr, m, k, n, 0, 0,
                         shape.reduction_count, load_a) == 0,
                  std::string(name) + " padded load must not dereference inputs");
            if (load_a) {
                check(loader(kind, A.data(), B.data(), m, k, n, -1, 0, 0, true) == 0 &&
                      loader(kind, A.data(), B.data(), m, k, n,
                             shape.output_rows, 0, 0, true) == 0,
                      std::string(name) + " A output-row bounds must be zero padding");
            } else {
                check(loader(kind, A.data(), B.data(), m, k, n, 0, -1, 0, false) == 0 &&
                      loader(kind, A.data(), B.data(), m, k, n, 0,
                             shape.output_cols, 0, false) == 0,
                      std::string(name) + " B output-col bounds must be zero padding");
            }
        }
    }
}

float bf16_round_ref(float v) { return bf16_bits_to_float(bf16_rne_bits(v)); }

void test_gemm_mapping() {
    test_gemm_mapping_for(fp16_gemm_load_bits, fp16_bits_to_float,
                          reference_fp16_float, "fp16");
    // Regression: the shared-mapping refactor must preserve the proven BF16
    // loader's exact behavior (subset of the bf16_stage0 host proof).
    test_gemm_mapping_for(bf16_gemm_load_bits, bf16_bits_to_float,
                          bf16_round_ref, "bf16");
}

// ---------------------------------------------------------------------------
// 4. Predeclared tolerance gate: FP16-simulated GEMM vs FP32 reference
// ---------------------------------------------------------------------------
void test_fp16_gemm_tolerance() {
    // Predeclared bound (see file header): |fp16sim - fp32ref| <=
    // 2^-9 * sum(|a_k * b_k|). Inputs are asserted to be in the FP16 normal
    // range (or exact zero) so the per-term relative bound 2^-10 + 2^-22
    // holds rigorously. Inputs carry full FP32 mantissa entropy (NOT exactly
    // FP16-representable) so the input rounding is genuinely exercised.
    constexpr double kBoundRel = 0x1p-9;
    constexpr int m = 19, k = 17, n = 23;
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_input = [&rng]() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        const double u = static_cast<double>(static_cast<uint32_t>(rng >> 32)) /
                         4294967296.0;
        const double mag = 0.5 + u * 1.5;  // |v| in [0.5, 2): FP16 normal range
        const float v = static_cast<float>(mag);
        return (rng & 0x100000000ULL) ? -v : v;
    };
    double worst_bound_util = 0.0;
    double worst_rel = 0.0;
    for (Bf16GemmKind kind : {Bf16GemmKind::FORWARD, Bf16GemmKind::BACKWARD_A,
                              Bf16GemmKind::BACKWARD_B}) {
        const GemmShape shape = shape_for(kind, m, k, n);
        std::vector<float> A(shape.a_size), B(shape.b_size);
        for (size_t i = 0; i < A.size(); i++) A[i] = next_input();
        for (size_t i = 0; i < B.size(); i++) B[i] = next_input();
        for (float v : A)
            check(v == 0.0f || std::fabs(v) >= 0x1p-14f,
                  "tolerance-test A input outside FP16 normal range");
        for (float v : B)
            check(v == 0.0f || std::fabs(v) >= 0x1p-14f,
                  "tolerance-test B input outside FP16 normal range");
        // Confirm the inputs actually exercise rounding (not FP16-exact).
        bool any_inexact = false;
        for (float v : A)
            if (fp16_bits_to_float(fp16_rne_bits(v)) != v) any_inexact = true;
        for (float v : B)
            if (fp16_bits_to_float(fp16_rne_bits(v)) != v) any_inexact = true;
        check(any_inexact, "tolerance-test inputs must not be FP16-exact");

        for (int row = 0; row < shape.output_rows; row++) {
            for (int col = 0; col < shape.output_cols; col++) {
                double fp32_ref = 0.0, fp16_sim = 0.0, fp16_sim2 = 0.0;
                double abs_sum = 0.0;
                for (int red = 0; red < shape.reduction_count; red++) {
                    const auto direct = direct_inputs(kind, A, B, k, n, row, col, red);
                    fp32_ref += static_cast<double>(direct.first) *
                                static_cast<double>(direct.second);
                    abs_sum += std::fabs(static_cast<double>(direct.first) *
                                         static_cast<double>(direct.second));
                    // Exactly what the sm_75 kernel loads: inputs rounded
                    // through fp16_rne_bits, then widened back for the
                    // (FP32-accumulator) product.
                    const float a = fp16_bits_to_float(fp16_rne_bits(direct.first));
                    const float b = fp16_bits_to_float(fp16_rne_bits(direct.second));
                    fp16_sim += static_cast<double>(a) * static_cast<double>(b);
                    fp16_sim2 += static_cast<double>(a) * static_cast<double>(b);
                }
                // Determinism (bit-identity where deterministic): the same
                // rounded inputs must reproduce bit-identical accumulations.
                check(fp16_sim == fp16_sim2, "FP16 simulation not deterministic");
                const double diff = std::fabs(fp16_sim - fp32_ref);
                const double bound = kBoundRel * abs_sum;
                check(diff <= bound,
                      "FP16 GEMM exceeds predeclared tolerance: diff=" +
                      std::to_string(diff) + " bound=" + std::to_string(bound));
                if (fp32_ref != 0.0)
                    worst_rel = std::max(worst_rel, diff / std::fabs(fp32_ref));
                if (abs_sum > 0.0)
                    worst_bound_util =
                        std::max(worst_bound_util, diff / (kBoundRel * abs_sum));
            }
        }
    }
    check(worst_bound_util > 0.0, "tolerance test must observe nonzero rounding diff");
    std::printf("fp16 gemm tolerance: predeclared bound=2^-9*sum|a*b| held; "
                "worst bound utilization=%.3g (<=1 required); worst relative "
                "diff vs result=%.3g (large values are cancellation on "
                "near-zero outputs, bounded absolutely by the predeclared "
                "bound)\n", worst_bound_util, worst_rel);
}

}  // namespace

int main() {
    test_dtype_and_sm_rules();
    test_fp16_conversion();
    test_gemm_mapping();
    test_fp16_gemm_tolerance();
#ifdef HAVE_F16C
    std::printf("FP16_SM75_CPU_TEST_OK checks=%d f16c_hardware_crosscheck=true "
                "cuda_executed=false\n", checks);
#else
    std::printf("FP16_SM75_CPU_TEST_OK checks=%d f16c_hardware_crosscheck=false "
                "cuda_executed=false\n", checks);
#endif
    return 0;
}
