// tools/bf16_fp32_accum_tolerance_test.cpp — opt-in mixed-precision
// FP32-accumulate correctness/tolerance test for the BF16 WMMA GEMM path.
//
// CPU-only host simulation. No CUDA compiler, device, training process, or
// job is used. This test simulates the EXACT computation pattern of
// matmul_bf16_kernel (src/model.cu) on the host:
//
//   1. Logical GEMM inputs are rounded to BF16 via the SAME host/device
//      function the kernel uses (bf16_gemm_load_bits -> bf16_rne_bits).
//   2. Accumulation is FP32, tile-by-tile (TILE=16), reduction tiles
//      ascending, within-tile index ascending — mirroring the WMMA
//      mma_sync accumulation order across reduction tiles.
//   3. The reference is the identical tile-order FP32 accumulation with
//      unrounded FP32 inputs (the default compute_dtype=fp32 path).
//
// For each representative model GEMM shape and each Bf16GemmKind
// (FORWARD / BACKWARD_A / BACKWARD_B), the test reports:
//   max_abs_diff, max_rel_diff, mean_abs_diff between BF16-input/FP32-accum
//   and FP32-input/FP32-accum, and PASS/FAIL against configurable tolerances.
//
// Default-off: this test is NOT wired into CMakeLists.txt or any runner.
// It is invoked explicitly by the compute seat for evidence gathering.
//
// Usage:
//   g++ -O2 -std=c++17 -ffp-contract=off -I . -I src
//       tools/bf16_fp32_accum_tolerance_test.cpp -o <scratch>/bf16_tol_test
//   <scratch>/bf16_tol_test [--max-rel-tol 0.02] [--max-abs-tol 0.5]
//
// Exit 0 = all shapes within tolerance. Exit 1 = at least one shape exceeds.

#include "src/model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int TILE = 16;  // must match src/model.cu TILE

int g_checks = 0;
int g_failures = 0;

void check(bool condition, const std::string& message) {
    g_checks++;
    if (!condition) {
        g_failures++;
        std::fprintf(stderr, "CHECK FAILED: %s\n", message.c_str());
    }
}

// ---------------------------------------------------------------------------
// Host simulation of matmul_bf16_kernel accumulation order.
//
// The device kernel iterates reduction tiles red0 = 0, TILE, 2*TILE, ... and
// within each tile the WMMA mma_sync accumulates all TILE products into the
// FP32 accumulator fragment. On host we reproduce this as: for each output
// element, sum over reduction tiles ascending; within a tile, sum products
// in ascending within-tile order, all in float (FP32). This matches the
// per-element accumulation order the WMMA tensor core implements for
// 16x16x16 BF16 tiles with FP32 accumulate.
// ---------------------------------------------------------------------------

// Simulate one output element of the BF16-input / FP32-accumulate path.
float bf16_accum_element(Bf16GemmKind kind, const float* A, const float* B,
                         int m, int k, int n, int out_row, int out_col,
                         int reduction_count) {
    float acc = 0.0f;
    for (int red0 = 0; red0 < reduction_count; red0 += TILE) {
        // Within-tile products in ascending order, FP32 accumulate.
        for (int i = 0; i < TILE; i++) {
            const int red = red0 + i;
            const uint16_t a_bits = bf16_gemm_load_bits(
                kind, A, B, m, k, n, out_row, out_col, red, true);
            const uint16_t b_bits = bf16_gemm_load_bits(
                kind, A, B, m, k, n, out_row, out_col, red, false);
            const float a = bf16_bits_to_float(a_bits);
            const float b = bf16_bits_to_float(b_bits);
            acc += a * b;
        }
    }
    return acc;
}

// Reference: identical tile-order FP32 accumulation with UNROUNDED inputs.
// This is the compute_dtype=fp32 numerical result for the same tile pattern.
float fp32_accum_element(Bf16GemmKind kind, const float* A, const float* B,
                         int m, int k, int n, int out_row, int out_col,
                         int reduction_count) {
    float acc = 0.0f;
    for (int red0 = 0; red0 < reduction_count; red0 += TILE) {
        for (int i = 0; i < TILE; i++) {
            const int red = red0 + i;
            float a = 0.0f, b = 0.0f;
            // Mirror the bounds/transpose logic of bf16_gemm_load_bits but
            // WITHOUT the BF16 rounding: read the raw FP32 source element.
            const float* src_a = A;
            const float* src_b = B;
            int a_row = 0, a_col = 0, a_rows = 0, a_cols = 0, a_ld = 0;
            int b_row = 0, b_col = 0, b_rows = 0, b_cols = 0, b_ld = 0;
            if (kind == Bf16GemmKind::FORWARD) {
                a_row = out_row; a_col = red; a_rows = m; a_cols = k; a_ld = k;
                b_row = red; b_col = out_col; b_rows = k; b_cols = n; b_ld = n;
            } else if (kind == Bf16GemmKind::BACKWARD_A) {
                a_row = out_row; a_col = red; a_rows = m; a_cols = n; a_ld = n;
                b_row = out_col; b_col = red; b_rows = k; b_cols = n; b_ld = n;
            } else {  // BACKWARD_B
                a_row = red; a_col = out_row; a_rows = m; a_cols = k; a_ld = k;
                b_row = red; b_col = out_col; b_rows = m; b_cols = n; b_ld = n;
            }
            if (a_row >= 0 && a_col >= 0 && a_row < a_rows && a_col < a_cols)
                a = src_a[static_cast<int64_t>(a_row) * a_ld + a_col];
            if (b_row >= 0 && b_col >= 0 && b_row < b_rows && b_col < b_cols)
                b = src_b[static_cast<int64_t>(b_row) * b_ld + b_col];
            acc += a * b;
        }
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Representative model GEMM shapes (from src/model.cu forward/backward).
// d_model=128, d_ff=512, vocab=16543 (A/B pack), d_lm=256 (LM head input).
// ---------------------------------------------------------------------------

struct Shape {
    const char* name;
    Bf16GemmKind kind;
    int m, k, n;  // logical GEMM dims (see bf16_gemm_load_bits contract)
};

const Shape kShapes[] = {
    // Q/K/V projection forward: [bt, d] @ [d, d], reduction = d = 128
    {"qkv_fwd_d128", Bf16GemmKind::FORWARD, 256, 128, 128},
    // Attention output projection forward: [bt, d] @ [d, d]
    {"attn_out_fwd_d128", Bf16GemmKind::FORWARD, 256, 128, 128},
    // FFN gate/up forward: [bt, d] @ [d, ff], reduction = d = 128
    {"ffn_gate_fwd_d128_ff512", Bf16GemmKind::FORWARD, 256, 128, 512},
    // FFN down forward: [bt, ff] @ [ff, d], reduction = ff = 512
    {"ffn_down_fwd_ff512_d128", Bf16GemmKind::FORWARD, 256, 512, 128},
    // LM head forward: [bt, d_lm] @ [d_lm, V], reduction = d_lm = 256
    {"lm_head_fwd_d256_v16543", Bf16GemmKind::FORWARD, 64, 256, 16543},
    // Q/K/V projection backward_A: dA[m,k] = dC[m,n] @ B[k,n]^T
    {"qkv_bwd_a_d128", Bf16GemmKind::BACKWARD_A, 256, 128, 128},
    // Q/K/V projection backward_B: dB[k,n] = A[m,k]^T @ dC[m,n]
    {"qkv_bwd_b_d128", Bf16GemmKind::BACKWARD_B, 256, 128, 128},
    // FFN down backward_A: reduction = n = d = 128
    {"ffn_down_bwd_a_ff512_d128", Bf16GemmKind::BACKWARD_A, 256, 512, 128},
    // FFN down backward_B: reduction = m = bt
    {"ffn_down_bwd_b_ff512_d128", Bf16GemmKind::BACKWARD_B, 256, 512, 128},
    // FFN gate backward_B: reduction = m = bt
    {"ffn_gate_bwd_b_d128_ff512", Bf16GemmKind::BACKWARD_B, 256, 128, 512},
    // LM head backward_B: dW[d_lm, V] = h[bt, d_lm]^T @ dC[bt, V]
    {"lm_head_bwd_b_d256_v16543", Bf16GemmKind::BACKWARD_B, 64, 256, 16543},
};

// Output/reduction dims per kind (mirrors the shape_for helper of the
// retired gridworld CPU host test).
void shape_dims(Bf16GemmKind kind, int m, int k, int n,
                int* out_rows, int* out_cols, int* reduction,
                int* a_size, int* b_size) {
    if (kind == Bf16GemmKind::FORWARD) {
        *out_rows = m; *out_cols = n; *reduction = k;
        *a_size = m * k; *b_size = k * n;
    } else if (kind == Bf16GemmKind::BACKWARD_A) {
        *out_rows = m; *out_cols = k; *reduction = n;
        *a_size = m * n; *b_size = k * n;
    } else {
        *out_rows = k; *out_cols = n; *reduction = m;
        *a_size = m * k; *b_size = m * n;
    }
}

void fill_random(std::vector<float>& v, std::mt19937_64& rng, float scale) {
    std::normal_distribution<float> dist(0.0f, scale);
    for (size_t i = 0; i < v.size(); i++) v[i] = dist(rng);
}

struct TolResult {
    double max_abs = 0.0;
    // Combined numpy-style tolerance: abs_diff <= abs_tol + rel_tol*|fp32|.
    // Reports the worst-case ratio abs_diff / (abs_tol + rel_tol*|fp32|);
    // <=1.0 means within tolerance.
    double max_combined_ratio = 0.0;
    // Relative to the RMS magnitude of the FP32 output (scale-aware).
    double max_rel_to_rms = 0.0;
    double mean_abs = 0.0;
    double rms_fp32 = 0.0;
    int64_t count = 0;
};

TolResult run_shape(const Shape& shape, std::mt19937_64& rng,
                    double abs_tol, double rel_tol) {
    int out_rows, out_cols, reduction, a_size, b_size;
    shape_dims(shape.kind, shape.m, shape.k, shape.n,
               &out_rows, &out_cols, &reduction, &a_size, &b_size);

    std::vector<float> A(a_size), B(b_size);
    fill_random(A, rng, 0.5f);
    fill_random(B, rng, 0.5f);

    // First pass: compute FP32 reference RMS for scale-aware relative metric.
    double sum_sq = 0.0;
    int64_t n_ref = 0;
    const int row_stride = std::max(1, out_rows / 32);
    const int col_stride = std::max(1, out_cols / 64);
    for (int r = 0; r < out_rows; r += row_stride) {
        for (int c = 0; c < out_cols; c += col_stride) {
            const float fp32_val = fp32_accum_element(
                shape.kind, A.data(), B.data(), shape.m, shape.k, shape.n,
                r, c, reduction);
            sum_sq += (double)fp32_val * (double)fp32_val;
            n_ref++;
        }
    }
    const double rms = (n_ref > 0) ? std::sqrt(sum_sq / (double)n_ref) : 0.0;

    TolResult result;
    result.rms_fp32 = rms;
    for (int r = 0; r < out_rows; r += row_stride) {
        for (int c = 0; c < out_cols; c += col_stride) {
            const float bf16_val = bf16_accum_element(
                shape.kind, A.data(), B.data(), shape.m, shape.k, shape.n,
                r, c, reduction);
            const float fp32_val = fp32_accum_element(
                shape.kind, A.data(), B.data(), shape.m, shape.k, shape.n,
                r, c, reduction);
            const double abs_diff = std::abs((double)bf16_val - (double)fp32_val);
            const double combined_denom = abs_tol + rel_tol * std::abs((double)fp32_val);
            const double combined_ratio = abs_diff / combined_denom;
            const double rel_to_rms = (rms > 0.0) ? abs_diff / rms : 0.0;
            result.max_abs = std::max(result.max_abs, abs_diff);
            result.max_combined_ratio = std::max(result.max_combined_ratio, combined_ratio);
            result.max_rel_to_rms = std::max(result.max_rel_to_rms, rel_to_rms);
            result.mean_abs += abs_diff;
            result.count++;
        }
    }
    if (result.count > 0) result.mean_abs /= (double)result.count;
    return result;
}

}  // namespace

int main(int argc, char** argv) {
    // Numpy-style combined tolerance: |bf16 - fp32| <= abs_tol + rel_tol*|fp32|.
    // Defaults calibrated for BF16 (eps=2^-8≈0.0039) with reduction depths
    // 128-512 and N(0,0.5) inputs: expected max_abs ~0.05, output RMS ~3-6.
    double abs_tol = 0.10;   // absolute floor for near-zero outputs
    double rel_tol = 0.02;   // 2% relative to |fp32 reference|
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        if (a == "--rel-tol" && i + 1 < argc)
            rel_tol = std::stod(argv[++i]);
        else if (a == "--abs-tol" && i + 1 < argc)
            abs_tol = std::stod(argv[++i]);
        else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    std::printf("BF16_FP32_ACCUM_TOLERANCE_TEST "
                "abs_tol=%.4f rel_tol=%.4f cuda_executed=false\n",
                abs_tol, rel_tol);
    std::printf("%-28s %6s %12s %12s %12s %12s %8s\n",
                "shape", "kind", "max_abs", "max_comb", "rel_to_rms", "rms_fp32", "verdict");

    std::mt19937_64 rng(0xBF16F32ACC0001ULL);
    int shape_failures = 0;

    for (const Shape& shape : kShapes) {
        const TolResult r = run_shape(shape, rng, abs_tol, rel_tol);
        // PASS when every sampled element satisfies the combined tolerance
        // (max_combined_ratio <= 1.0).
        const bool pass = (r.max_combined_ratio <= 1.0);
        if (!pass) shape_failures++;
        const char* kind_name =
            shape.kind == Bf16GemmKind::FORWARD ? "FWD" :
            shape.kind == Bf16GemmKind::BACKWARD_A ? "BWD_A" : "BWD_B";
        std::printf("%-28s %6s %12.6g %12.6g %12.6g %12.6g %8s\n",
                    shape.name, kind_name, r.max_abs, r.max_combined_ratio,
                    r.max_rel_to_rms, r.rms_fp32,
                    pass ? "PASS" : "FAIL");
        check(pass, std::string("shape ") + shape.name + " within tolerance");
    }

    // Sanity: BF16 rounding itself must be exact RNE (spot-check boundaries).
    check(bf16_rne_bits(1.0f) == 0x3f80U, "bf16_rne_bits(1.0f) == 0x3f80");
    check(bf16_rne_bits(0.0f) == 0x0000U, "bf16_rne_bits(0.0f) == 0");
    check(bf16_bits_to_float(0x3f80U) == 1.0f, "bf16 round-trip 1.0f");

    if (shape_failures > 0) {
        std::printf("BF16_FP32_ACCUM_TOLERANCE_TEST FAIL shapes_failed=%d "
                    "checks=%d failures=%d\n",
                    shape_failures, g_checks, g_failures);
        return 1;
    }
    std::printf("BF16_FP32_ACCUM_TOLERANCE_TEST PASS shapes=%zu checks=%d "
                "failures=%d aggregate_only=true cuda_executed=false\n",
                sizeof(kShapes) / sizeof(kShapes[0]), g_checks, g_failures);
    return 0;
}
