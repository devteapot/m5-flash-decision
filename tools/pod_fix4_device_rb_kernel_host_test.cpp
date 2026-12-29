// pod-fix4-device (2026-12-28) — hermetic CPU bit-identity proof for the ACTUAL
// CUDA register-blocked kernels landed in src/model.cu behind --matmul-rb 1
// (design: docs/research/pod-throughput-fix4-regblock-matmul-design-20261228.md
// section 4; review PASS: private/reviewer-throughput-evidence/fix4/
// fix4-review-verdict.md SHA ece9dc775e81e18079a44c982e28ab4318351470dc05bc16f8c58b030c959db2).
//
// Base 4ce4dc4806ee2bb5651fa2957c653c9d2bc6c5d9, branch rig/pod-fix4-device.
// Host-only: no CUDA compiler, GPU, provider, pool, OD data. NO device execution.
// Build: g++ -O2 -std=c++17 tools/pod_fix4_device_rb_kernel_host_test.cpp -o /tmp/rb_test
// Run:   /tmp/rb_test   (exit 0 = PASS, 1 = FAIL)
//
// Method: this test mechanically mirrors the EXACT CUDA kernel code landed in
// src/model.cu (matmul_kernel_rb, matmul_backward_a_kernel_rb,
// matmul_backward_b_accum_kernel_rb, ns_gram_kernel_rb) — same BM=BN=64,
// RM=RN=4, TK=16, 16x16=256 threads, same cooperative stride-256 guarded
// shared loads, same shared layouts, same unbounded full-width inner loop,
// same register accumulation expression shape (acc[r][c] += a[r] * b[c]),
// same guarded stores, bwd_b sum-from-0.0f + guarded += — and compares raw
// float bits against a faithful simulation of the INCUMBENT kernels
// (matmul_kernel, matmul_backward_a_kernel, matmul_backward_b_accum_kernel,
// ns_gram_kernel) on identical inputs.
//
// The incumbent simulations below are verbatim transcriptions of the CUDA
// loop nests (reduction index ascending globally, guarded 0.0f loads,
// UNBOUNDED 16-wide inner tile loop). The rb simulations transcribe the
// landed CUDA kernels function-by-function, including the cooperative
// stride-256 load loops (tid = ty*16+tx; for idx = tid; idx < N; idx += 256).
//
// Predeclared tolerance (same as the reviewed fix4 suite): finite values must
// be BIT-IDENTICAL (0 ulp); NaN inputs must yield NaN on both sides (payload
// may differ); signed-zero bit diffs are counted and reported separately.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int g_failures = 0;
static long long g_checks = 0;
static long long g_nan_both = 0;
static long long g_signed_zero_diffs = 0;

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }

static bool bits_eq(float a, float b, const char* what, long long idx) {
    g_checks++;
    if (fbits(a) == fbits(b)) return true;
    if (std::isnan(a) && std::isnan(b)) { g_nan_both++; return true; }
    if (a == b && a == 0.0f) {
        g_signed_zero_diffs++;
        if (g_signed_zero_diffs <= 5)
            std::printf("  SIGNED-ZERO-DIFF %s[%lld]: %a vs %a\n", what, idx,
                        (double)a, (double)b);
        return false;
    }
    if (g_failures < 20)
        std::printf("  BIT-DIFF %s[%lld]: %a (0x%08x) vs %a (0x%08x)\n", what,
                    idx, (double)a, fbits(a), (double)b, fbits(b));
    g_failures++;
    return false;
}

static void report(const char* name, bool ok) {
    std::printf("CASE %-52s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) g_failures++;
}

// RB constants — must match src/model.cu exactly.
static constexpr int RB_BM = 64, RB_BN = 64, RB_RM = 4, RB_RN = 4, RB_TK = 16;
static constexpr int RB_THREADS_X = RB_BN / RB_RN;  // 16
static constexpr int RB_THREADS_Y = RB_BM / RB_RM;  // 16
static constexpr int TILE = 16;

// ---------------------------------------------------------------------------
// Incumbent simulations (verbatim transcriptions of the incumbent CUDA
// loop nests in src/model.cu @ 4ce4dc4).
// ---------------------------------------------------------------------------

// matmul_kernel: C[row,col] = sum over t (k-tiles asc), i in 0..15 (unbounded)
// of guard(A[row*k + t*16+i]) * guard(B[(t*16+i)*n + col]).
static void inc_fwd(const float* A, const float* B, float* C, int m, int k, int n) {
    for (int row = 0; row < m; row++)
        for (int col = 0; col < n; col++) {
            float sum = 0.0f;
            for (int t = 0; t < (k + TILE - 1) / TILE; t++)
                for (int i = 0; i < TILE; i++) {
                    const int a_col = t * TILE + i, b_row = t * TILE + i;
                    const float a = (row < m && a_col < k) ? A[(size_t)row * k + a_col] : 0.0f;
                    const float b = (b_row < k && col < n) ? B[(size_t)b_row * n + col] : 0.0f;
                    sum += a * b;
                }
            C[(size_t)row * n + col] = sum;
        }
}

// matmul_backward_a_kernel: dA[row,col] = sum over t (n-tiles asc), i in 0..15
// of guard(dC[row*n + t*16+i]) * guard(B[col*n + t*16+i]).
static void inc_bwd_a(const float* dC, const float* B, float* dA, int m, int k, int n) {
    for (int row = 0; row < m; row++)
        for (int col = 0; col < k; col++) {
            float sum = 0.0f;
            for (int t = 0; t < (n + TILE - 1) / TILE; t++)
                for (int i = 0; i < TILE; i++) {
                    const int dc_col = t * TILE + i, b_col = t * TILE + i;
                    const float a = (row < m && dc_col < n) ? dC[(size_t)row * n + dc_col] : 0.0f;
                    const float b = (col < k && b_col < n) ? B[(size_t)col * n + b_col] : 0.0f;
                    sum += a * b;
                }
            dA[(size_t)row * k + col] = sum;
        }
}

// matmul_backward_b_accum_kernel: dB[row,col] += sum (from 0.0f) over t
// (m-tiles asc), i in 0..15 of guard(A[(t*16+i)*k + row]) * guard(dC[(t*16+i)*n + col]).
static void inc_bwd_b(const float* A, const float* dC, float* dB, int m, int k, int n) {
    for (int row = 0; row < k; row++)
        for (int col = 0; col < n; col++) {
            float sum = 0.0f;
            for (int t = 0; t < (m + TILE - 1) / TILE; t++)
                for (int i = 0; i < TILE; i++) {
                    const int a_row = t * TILE + i, dc_row = t * TILE + i;
                    const float a = (a_row < m && row < k) ? A[(size_t)a_row * k + row] : 0.0f;
                    const float b = (dc_row < m && col < n) ? dC[(size_t)dc_row * n + col] : 0.0f;
                    sum += a * b;
                }
            dB[(size_t)row * n + col] += sum;
        }
}

// ns_gram_kernel: A[i,j] = sum over t (c-tiles asc), m in 0..15 of
// guard(W[i*c + t*16+m]) * guard(W[j*c + t*16+m]).
static void inc_gram(const float* W, float* A, int r, int c) {
    for (int i = 0; i < r; i++)
        for (int j = 0; j < r; j++) {
            float sum = 0.0f;
            for (int t = 0; t < (c + TILE - 1) / TILE; t++)
                for (int m2 = 0; m2 < TILE; m2++) {
                    const int kk = t * TILE + m2;
                    const float a = (i < r && kk < c) ? W[(size_t)i * c + kk] : 0.0f;
                    const float b = (j < r && kk < c) ? W[(size_t)j * c + kk] : 0.0f;
                    sum += a * b;
                }
            A[(size_t)i * r + j] = sum;
        }
}

// ---------------------------------------------------------------------------
// RB simulations — mechanical transcriptions of the LANDED CUDA kernels in
// src/model.cu (matmul_kernel_rb, matmul_backward_a_kernel_rb,
// matmul_backward_b_accum_kernel_rb, ns_gram_kernel_rb). Each function
// mirrors the CUDA code statement-by-statement: same block/tile decomposition,
// same cooperative stride-256 guarded shared loads, same shared layouts, same
// unbounded inner loop, same register accumulation, same guarded stores.
// ---------------------------------------------------------------------------

// Mirrors __global__ void matmul_kernel_rb(const float* A, const float* B,
// float* C, int m, int k, int n).
static void rb_fwd(const float* A, const float* B, float* C, int m, int k, int n) {
    std::vector<float> As((size_t)RB_BM * RB_TK), Bs((size_t)RB_TK * RB_BN);
    const int grid_y = (m + RB_BM - 1) / RB_BM;
    const int grid_x = (n + RB_BN - 1) / RB_BN;
    for (int blockIdx_y = 0; blockIdx_y < grid_y; blockIdx_y++)
        for (int blockIdx_x = 0; blockIdx_x < grid_x; blockIdx_x++) {
            const int by = blockIdx_y * RB_BM;
            const int bx = blockIdx_x * RB_BN;
            // per-thread accumulators: acc[ty][tx][r][c]
            std::vector<float> acc((size_t)RB_THREADS_Y * RB_THREADS_X * RB_RM * RB_RN, 0.0f);
            const int num_t = (k + RB_TK - 1) / RB_TK;
            for (int t = 0; t < num_t; t++) {
                // Cooperative guarded load (mirrors the CUDA stride-256 loops).
                for (int ty = 0; ty < RB_THREADS_Y; ty++)
                    for (int tx = 0; tx < RB_THREADS_X; tx++) {
                        const int tid = ty * RB_THREADS_X + tx;
                        for (int idx = tid; idx < RB_BM * RB_TK; idx += 256) {
                            const int r = idx / RB_TK;
                            const int kk = idx % RB_TK;
                            const int grow = by + r;
                            const int gcol = t * RB_TK + kk;
                            As[(size_t)r * RB_TK + kk] =
                                (grow < m && gcol < k) ? A[(size_t)grow * k + gcol] : 0.0f;
                        }
                        for (int idx = tid; idx < RB_TK * RB_BN; idx += 256) {
                            const int kk = idx / RB_BN;
                            const int c = idx % RB_BN;
                            const int grow = t * RB_TK + kk;
                            const int gcol = bx + c;
                            Bs[(size_t)kk * RB_BN + c] =
                                (grow < k && gcol < n) ? B[(size_t)grow * n + gcol] : 0.0f;
                        }
                    }
                // Inner reduction: unbounded full TK width, kk ascending.
                for (int ty = 0; ty < RB_THREADS_Y; ty++)
                    for (int tx = 0; tx < RB_THREADS_X; tx++) {
                        float* acc_th = &acc[(size_t)(ty * RB_THREADS_X + tx) * RB_RM * RB_RN];
                        for (int kk = 0; kk < RB_TK; kk++) {
                            float a[RB_RM], b[RB_RN];
                            for (int r = 0; r < RB_RM; r++)
                                a[r] = As[(size_t)(ty * RB_RM + r) * RB_TK + kk];
                            for (int c = 0; c < RB_RN; c++)
                                b[c] = Bs[(size_t)kk * RB_BN + (tx * RB_RN + c)];
                            for (int r = 0; r < RB_RM; r++)
                                for (int c = 0; c < RB_RN; c++)
                                    acc_th[r * RB_RN + c] += a[r] * b[c];
                        }
                    }
            }
            // Guarded assign store.
            for (int ty = 0; ty < RB_THREADS_Y; ty++)
                for (int tx = 0; tx < RB_THREADS_X; tx++) {
                    const float* acc_th = &acc[(size_t)(ty * RB_THREADS_X + tx) * RB_RM * RB_RN];
                    for (int r = 0; r < RB_RM; r++)
                        for (int c = 0; c < RB_RN; c++) {
                            const int grow = by + ty * RB_RM + r;
                            const int gcol = bx + tx * RB_RN + c;
                            if (grow < m && gcol < n)
                                C[(size_t)grow * n + gcol] = acc_th[r * RB_RN + c];
                        }
                }
        }
}

// Mirrors __global__ void matmul_backward_a_kernel_rb(dC, B, dA, m, k, n).
static void rb_bwd_a(const float* dC, const float* B, float* dA, int m, int k, int n) {
    std::vector<float> dCs((size_t)RB_BM * RB_TK), Bs((size_t)RB_BN * RB_TK);
    const int grid_y = (m + RB_BM - 1) / RB_BM;
    const int grid_x = (k + RB_BN - 1) / RB_BN;
    for (int blockIdx_y = 0; blockIdx_y < grid_y; blockIdx_y++)
        for (int blockIdx_x = 0; blockIdx_x < grid_x; blockIdx_x++) {
            const int by = blockIdx_y * RB_BM;  // over m
            const int bx = blockIdx_x * RB_BN;  // over k
            std::vector<float> acc((size_t)RB_THREADS_Y * RB_THREADS_X * RB_RM * RB_RN, 0.0f);
            const int num_t = (n + RB_TK - 1) / RB_TK;
            for (int t = 0; t < num_t; t++) {
                for (int ty = 0; ty < RB_THREADS_Y; ty++)
                    for (int tx = 0; tx < RB_THREADS_X; tx++) {
                        const int tid = ty * RB_THREADS_X + tx;
                        // dCs[r][kk] = guard(dC[(by+r)*n + t*TK+kk])
                        for (int idx = tid; idx < RB_BM * RB_TK; idx += 256) {
                            const int r = idx / RB_TK;
                            const int kk = idx % RB_TK;
                            const int grow = by + r;
                            const int gcol = t * RB_TK + kk;
                            dCs[(size_t)r * RB_TK + kk] =
                                (grow < m && gcol < n) ? dC[(size_t)grow * n + gcol] : 0.0f;
                        }
                        // Bs[c][kk] = guard(B[(bx+c)*n + t*TK+kk])
                        for (int idx = tid; idx < RB_BN * RB_TK; idx += 256) {
                            const int c = idx / RB_TK;
                            const int kk = idx % RB_TK;
                            const int grow = bx + c;
                            const int gcol = t * RB_TK + kk;
                            Bs[(size_t)c * RB_TK + kk] =
                                (grow < k && gcol < n) ? B[(size_t)grow * n + gcol] : 0.0f;
                        }
                    }
                for (int ty = 0; ty < RB_THREADS_Y; ty++)
                    for (int tx = 0; tx < RB_THREADS_X; tx++) {
                        float* acc_th = &acc[(size_t)(ty * RB_THREADS_X + tx) * RB_RM * RB_RN];
                        for (int kk = 0; kk < RB_TK; kk++) {
                            float a[RB_RM], b[RB_RN];
                            for (int r = 0; r < RB_RM; r++)
                                a[r] = dCs[(size_t)(ty * RB_RM + r) * RB_TK + kk];
                            for (int c = 0; c < RB_RN; c++)
                                b[c] = Bs[(size_t)(tx * RB_RN + c) * RB_TK + kk];
                            for (int r = 0; r < RB_RM; r++)
                                for (int c = 0; c < RB_RN; c++)
                                    acc_th[r * RB_RN + c] += a[r] * b[c];
                        }
                    }
            }
            for (int ty = 0; ty < RB_THREADS_Y; ty++)
                for (int tx = 0; tx < RB_THREADS_X; tx++) {
                    const float* acc_th = &acc[(size_t)(ty * RB_THREADS_X + tx) * RB_RM * RB_RN];
                    for (int r = 0; r < RB_RM; r++)
                        for (int c = 0; c < RB_RN; c++) {
                            const int grow = by + ty * RB_RM + r;
                            const int gcol = bx + tx * RB_RN + c;
                            if (grow < m && gcol < k)
                                dA[(size_t)grow * k + gcol] = acc_th[r * RB_RN + c];
                        }
                }
        }
}

// Mirrors __global__ void matmul_backward_b_accum_kernel_rb(A, dC, dB, m, k, n).
static void rb_bwd_b(const float* A, const float* dC, float* dB, int m, int k, int n) {
    std::vector<float> As((size_t)RB_TK * RB_BM), dCs((size_t)RB_TK * RB_BN);
    const int grid_y = (k + RB_BM - 1) / RB_BM;  // over k
    const int grid_x = (n + RB_BN - 1) / RB_BN;  // over n
    for (int blockIdx_y = 0; blockIdx_y < grid_y; blockIdx_y++)
        for (int blockIdx_x = 0; blockIdx_x < grid_x; blockIdx_x++) {
            const int by = blockIdx_y * RB_BM;  // over k
            const int bx = blockIdx_x * RB_BN;  // over n
            std::vector<float> acc((size_t)RB_THREADS_Y * RB_THREADS_X * RB_RM * RB_RN, 0.0f);
            const int num_t = (m + RB_TK - 1) / RB_TK;
            for (int t = 0; t < num_t; t++) {
                for (int ty = 0; ty < RB_THREADS_Y; ty++)
                    for (int tx = 0; tx < RB_THREADS_X; tx++) {
                        const int tid = ty * RB_THREADS_X + tx;
                        // As[kk][r] = guard(A[(t*TK+kk)*k + by+r])
                        for (int idx = tid; idx < RB_TK * RB_BM; idx += 256) {
                            const int kk = idx / RB_BM;
                            const int r = idx % RB_BM;
                            const int grow = t * RB_TK + kk;
                            const int gcol = by + r;
                            As[(size_t)kk * RB_BM + r] =
                                (grow < m && gcol < k) ? A[(size_t)grow * k + gcol] : 0.0f;
                        }
                        // dCs[kk][c] = guard(dC[(t*TK+kk)*n + bx+c])
                        for (int idx = tid; idx < RB_TK * RB_BN; idx += 256) {
                            const int kk = idx / RB_BN;
                            const int c = idx % RB_BN;
                            const int grow = t * RB_TK + kk;
                            const int gcol = bx + c;
                            dCs[(size_t)kk * RB_BN + c] =
                                (grow < m && gcol < n) ? dC[(size_t)grow * n + gcol] : 0.0f;
                        }
                    }
                for (int ty = 0; ty < RB_THREADS_Y; ty++)
                    for (int tx = 0; tx < RB_THREADS_X; tx++) {
                        float* acc_th = &acc[(size_t)(ty * RB_THREADS_X + tx) * RB_RM * RB_RN];
                        for (int kk = 0; kk < RB_TK; kk++) {
                            float a[RB_RM], b[RB_RN];
                            for (int r = 0; r < RB_RM; r++)
                                a[r] = As[(size_t)kk * RB_BM + (ty * RB_RM + r)];
                            for (int c = 0; c < RB_RN; c++)
                                b[c] = dCs[(size_t)kk * RB_BN + (tx * RB_RN + c)];
                            for (int r = 0; r < RB_RM; r++)
                                for (int c = 0; c < RB_RN; c++)
                                    acc_th[r * RB_RN + c] += a[r] * b[c];
                        }
                    }
            }
            // Guarded += store (sum from 0.0f — subtotal pattern).
            for (int ty = 0; ty < RB_THREADS_Y; ty++)
                for (int tx = 0; tx < RB_THREADS_X; tx++) {
                    const float* acc_th = &acc[(size_t)(ty * RB_THREADS_X + tx) * RB_RM * RB_RN];
                    for (int r = 0; r < RB_RM; r++)
                        for (int c = 0; c < RB_RN; c++) {
                            const int grow = by + ty * RB_RM + r;
                            const int gcol = bx + tx * RB_RN + c;
                            if (grow < k && gcol < n)
                                dB[(size_t)grow * n + gcol] += acc_th[r * RB_RN + c];
                        }
                }
        }
}

// Mirrors __global__ void ns_gram_kernel_rb(const float* W, float* A, int r, int c).
static void rb_gram(const float* W, float* A, int r, int c) {
    std::vector<float> SA((size_t)RB_BM * RB_TK), SB((size_t)RB_BN * RB_TK);
    const int grid_y = (r + RB_BM - 1) / RB_BM;
    const int grid_x = (r + RB_BN - 1) / RB_BN;
    for (int blockIdx_y = 0; blockIdx_y < grid_y; blockIdx_y++)
        for (int blockIdx_x = 0; blockIdx_x < grid_x; blockIdx_x++) {
            const int by = blockIdx_y * RB_BM;  // over i
            const int bx = blockIdx_x * RB_BN;  // over j
            std::vector<float> acc((size_t)RB_THREADS_Y * RB_THREADS_X * RB_RM * RB_RN, 0.0f);
            const int num_t = (c + RB_TK - 1) / RB_TK;
            for (int t = 0; t < num_t; t++) {
                for (int ty = 0; ty < RB_THREADS_Y; ty++)
                    for (int tx = 0; tx < RB_THREADS_X; tx++) {
                        const int tid = ty * RB_THREADS_X + tx;
                        // SA[rr][kk] = guard(W[(by+rr)*c + t*TK+kk])
                        for (int idx = tid; idx < RB_BM * RB_TK; idx += 256) {
                            const int rr = idx / RB_TK;
                            const int kk = idx % RB_TK;
                            const int gi = by + rr;
                            const int gk = t * RB_TK + kk;
                            SA[(size_t)rr * RB_TK + kk] =
                                (gi < r && gk < c) ? W[(size_t)gi * c + gk] : 0.0f;
                        }
                        // SB[cc][kk] = guard(W[(bx+cc)*c + t*TK+kk])
                        for (int idx = tid; idx < RB_BN * RB_TK; idx += 256) {
                            const int cc = idx / RB_TK;
                            const int kk = idx % RB_TK;
                            const int gj = bx + cc;
                            const int gk = t * RB_TK + kk;
                            SB[(size_t)cc * RB_TK + kk] =
                                (gj < r && gk < c) ? W[(size_t)gj * c + gk] : 0.0f;
                        }
                    }
                for (int ty = 0; ty < RB_THREADS_Y; ty++)
                    for (int tx = 0; tx < RB_THREADS_X; tx++) {
                        float* acc_th = &acc[(size_t)(ty * RB_THREADS_X + tx) * RB_RM * RB_RN];
                        for (int kk = 0; kk < RB_TK; kk++) {
                            float a[RB_RM], b[RB_RN];
                            for (int rr = 0; rr < RB_RM; rr++)
                                a[rr] = SA[(size_t)(ty * RB_RM + rr) * RB_TK + kk];
                            for (int cc = 0; cc < RB_RN; cc++)
                                b[cc] = SB[(size_t)(tx * RB_RN + cc) * RB_TK + kk];
                            for (int rr = 0; rr < RB_RM; rr++)
                                for (int cc = 0; cc < RB_RN; cc++)
                                    acc_th[rr * RB_RN + cc] += a[rr] * b[cc];
                        }
                    }
            }
            for (int ty = 0; ty < RB_THREADS_Y; ty++)
                for (int tx = 0; tx < RB_THREADS_X; tx++) {
                    const float* acc_th = &acc[(size_t)(ty * RB_THREADS_X + tx) * RB_RM * RB_RN];
                    for (int rr = 0; rr < RB_RM; rr++)
                        for (int cc = 0; cc < RB_RN; cc++) {
                            const int gi = by + ty * RB_RM + rr;
                            const int gj = bx + tx * RB_RN + cc;
                            if (gi < r && gj < r)
                                A[(size_t)gi * r + gj] = acc_th[rr * RB_RN + cc];
                        }
                }
        }
}

// ---------------------------------------------------------------------------
// Case driver: one shape, one value pool, both orders, bit-compare.
// ---------------------------------------------------------------------------

static std::mt19937_64 g_rng;

static float draw(bool adversarial) {
    if (!adversarial) {
        std::uniform_real_distribution<float> u(-1.0f, 1.0f);
        return u(g_rng);
    }
    static const float pool[] = {0.0f, -0.0f, 1.0f, -1.0f, 1e-30f, -1e-30f,
                                 1e30f, -1e30f, INFINITY, -INFINITY, NAN,
                                 0.5f, -0.25f, 3.14159f};
    return pool[g_rng() % (sizeof(pool) / sizeof(pool[0]))];
}

static void run_shape(const char* tag, int m, int k, int n, bool adversarial,
                      uint64_t seed, int rep) {
    g_rng.seed(seed);
    std::vector<float> A((size_t)m * k), B((size_t)k * n), dC((size_t)m * n);
    for (auto& x : A) x = draw(adversarial);
    for (auto& x : B) x = draw(adversarial);
    for (auto& x : dC) x = draw(adversarial);

    char name[80];
    bool ok;

    // fwd
    std::vector<float> c_inc((size_t)m * n), c_rb((size_t)m * n);
    if (rep % 2 == 0) { inc_fwd(A.data(), B.data(), c_inc.data(), m, k, n);
                        rb_fwd(A.data(), B.data(), c_rb.data(), m, k, n); }
    else              { rb_fwd(A.data(), B.data(), c_rb.data(), m, k, n);
                        inc_fwd(A.data(), B.data(), c_inc.data(), m, k, n); }
    ok = true;
    for (size_t i = 0; i < c_inc.size(); i++) ok &= bits_eq(c_inc[i], c_rb[i], "fwd", (long long)i);
    std::snprintf(name, sizeof(name), "%s fwd m=%d k=%d n=%d%s rep=%d", tag, m, k, n,
                  adversarial ? " adv" : "", rep);
    report(name, ok);

    // bwd_a
    std::vector<float> da_inc((size_t)m * k), da_rb((size_t)m * k);
    if (rep % 2 == 0) { inc_bwd_a(dC.data(), B.data(), da_inc.data(), m, k, n);
                        rb_bwd_a(dC.data(), B.data(), da_rb.data(), m, k, n); }
    else              { rb_bwd_a(dC.data(), B.data(), da_rb.data(), m, k, n);
                        inc_bwd_a(dC.data(), B.data(), da_inc.data(), m, k, n); }
    ok = true;
    for (size_t i = 0; i < da_inc.size(); i++) ok &= bits_eq(da_inc[i], da_rb[i], "bwd_a", (long long)i);
    std::snprintf(name, sizeof(name), "%s bwd_a m=%d k=%d n=%d%s rep=%d", tag, m, k, n,
                  adversarial ? " adv" : "", rep);
    report(name, ok);

    // bwd_b (non-zero running init — catches subtotal-vs-running discrepancies)
    std::vector<float> db_inc((size_t)k * n), db_rb((size_t)k * n);
    for (auto& x : db_inc) x = draw(adversarial);
    db_rb = db_inc;
    if (rep % 2 == 0) { inc_bwd_b(A.data(), dC.data(), db_inc.data(), m, k, n);
                        rb_bwd_b(A.data(), dC.data(), db_rb.data(), m, k, n); }
    else              { rb_bwd_b(A.data(), dC.data(), db_rb.data(), m, k, n);
                        inc_bwd_b(A.data(), dC.data(), db_inc.data(), m, k, n); }
    ok = true;
    for (size_t i = 0; i < db_inc.size(); i++) ok &= bits_eq(db_inc[i], db_rb[i], "bwd_b", (long long)i);
    std::snprintf(name, sizeof(name), "%s bwd_b m=%d k=%d n=%d%s rep=%d", tag, m, k, n,
                  adversarial ? " adv" : "", rep);
    report(name, ok);
}

static void run_gram(const char* tag, int r, int c, bool adversarial,
                     uint64_t seed, int rep) {
    g_rng.seed(seed);
    std::vector<float> W((size_t)r * c);
    for (auto& x : W) x = draw(adversarial);
    std::vector<float> a_inc((size_t)r * r), a_rb((size_t)r * r);
    if (rep % 2 == 0) { inc_gram(W.data(), a_inc.data(), r, c);
                        rb_gram(W.data(), a_rb.data(), r, c); }
    else              { rb_gram(W.data(), a_rb.data(), r, c);
                        inc_gram(W.data(), a_inc.data(), r, c); }
    bool ok = true;
    for (size_t i = 0; i < a_inc.size(); i++) ok &= bits_eq(a_inc[i], a_rb[i], "gram", (long long)i);
    char name[80];
    std::snprintf(name, sizeof(name), "%s gram r=%d c=%d%s rep=%d", tag, r, c,
                  adversarial ? " adv" : "", rep);
    report(name, ok);
}

int main() {
    const uint64_t master = 0xF1A400000001ULL;
    std::printf("pod-fix4-device rb-kernel CPU bit-identity suite (landed CUDA kernel mirrors)\n");
    std::printf("method: incumbent loop nests vs LANDED rb CUDA kernel transcriptions\n");
    std::printf("  (BM=BN=64 RM=RN=4 TK=16, cooperative stride-256 guarded loads,\n");
    std::printf("  unbounded inner width, guarded stores, bwd_b sum-from-0.0f +=);\n");
    std::printf("  interleaved order per rep; master_seed=%llu\n", (unsigned long long)master);
    std::printf("predeclared tolerance: finite BIT-IDENTICAL; NaN->NaN both sides; "
                "signed-zero diffs counted\n");

    // config shapes (lead jobs): trunk + Muon
    const int shapes[][3] = {
        {4096, 256, 256}, {4096, 256, 1024}, {4096, 1024, 256}, {4096, 256, 32},
        {256, 256, 256}, {256, 256, 1024}, {1024, 256, 256},
    };
    for (int rep = 0; rep < 2; rep++)
        for (auto& s : shapes)
            run_shape("cfg", s[0], s[1], s[2], false, master + 100 + rep * 7 + s[1], rep);

    // odd shapes (reduction dims not multiples of 16 -> OOB guards; also not
    // multiples of 64 -> partial RB tiles on BOTH axes)
    const int odd[][3] = {{35, 20, 67}, {70, 256, 1003}, {129, 17, 33}, {64, 48, 80},
                          {65, 63, 127}, {100, 100, 100}};
    for (int rep = 0; rep < 2; rep++)
        for (auto& s : odd)
            run_shape("odd", s[0], s[1], s[2], false, master + 200 + rep * 7 + s[1], rep);

    // adversarial pools on small + config-ish shapes
    const int adv[][3] = {{64, 32, 48}, {128, 256, 64}, {35, 20, 67}, {65, 65, 65}};
    for (int rep = 0; rep < 2; rep++)
        for (auto& s : adv)
            run_shape("adv", s[0], s[1], s[2], true, master + 300 + rep * 7 + s[1], rep);

    // gram (Muon NS): config + odd + adversarial
    for (int rep = 0; rep < 2; rep++) {
        run_gram("cfg", 256, 256, false, master + 400 + rep, rep);
        run_gram("cfg", 256, 1024, false, master + 410 + rep, rep);
        run_gram("odd", 70, 100, false, master + 420 + rep, rep);
        run_gram("odd", 65, 63, false, master + 425 + rep, rep);
        run_gram("adv", 48, 64, true, master + 430 + rep, rep);
    }

    // ------------------------------------------------------------------
    // Phase B extension (lead ruling RULING-A.md sha 19151670, Phase B GO
    // item 2): bit-identity at the REAL matmul dims of the three
    // preregistered 100M+ shapes (d1024/H16/L6/ff4096, d1024/H8/L6/ff4096
    // — identical matmul dims, H does not affect them; d896/H7/L6/ff4096).
    // Scope statement (what this proves): run_shape(m,k,n) exercises fwd
    // (reduction over k), bwd_a (over n), bwd_b (over m). Cases run with
    // real reduction dims full where feasible; output dims at m=128 (2 full
    // RB M-tiles) or m=100 (partial-M guards). Production m=bt is 16384
    // (B16) / 8192 (B8) — both multiples of 64, so no partial M-tile occurs
    // in production and per-row results are M-tile-independent. bwd_b's
    // production reduction is over m=bt: covered at m=128 (real k,n) plus
    // one long-m case (2048,1024,1024); the pre-existing suite already
    // proves m-reductions up to 4096 at other k,n. gram reduces over c with
    // r x r output: cases run the full real (r,c). Full production-scale
    // O(m*k*n) mirror is computationally infeasible on CPU (Phase A note);
    // this section extends the proven dim classes, not full scale.
    // All cases non-adversarial except one adv control at a real dim.
    // ------------------------------------------------------------------
    const uint64_t pB = master + 500;
    // d1024 class (shapes 1+2): q/k/v/out (d x d), gate/up (d x ff),
    // down (ff x d), SSM z (d x R=32, partial RB n-tile), SSM coeff
    // (R x d, partial RB k-tile)
    run_shape("pB-d1024", 128, 1024, 1024, false, pB + 1, 0);
    run_shape("pB-d1024", 128, 1024, 4096, false, pB + 2, 1);
    run_shape("pB-d1024", 128, 4096, 1024, false, pB + 3, 0);
    run_shape("pB-d1024", 128, 1024, 32,   false, pB + 4, 1);
    run_shape("pB-d1024", 128, 32,   1024, false, pB + 5, 0);
    run_shape("pB-d1024", 100, 1024, 1024, false, pB + 6, 1);  // partial-M
    run_shape("pB-d1024", 2048, 1024, 1024, false, pB + 7, 0); // long-m bwd_b
    run_shape("pB-d1024", 128, 1024, 1024, true,  pB + 8, 1);  // adv control
    // d896 class (shape 3): 896 = 14x64 (full RB tiles), 896 = 56x16
    run_shape("pB-d896", 128, 896, 896,   false, pB + 11, 0);
    run_shape("pB-d896", 128, 896, 4096,  false, pB + 12, 1);
    run_shape("pB-d896", 128, 4096, 896,  false, pB + 13, 0);
    run_shape("pB-d896", 128, 896, 32,    false, pB + 14, 1);
    run_shape("pB-d896", 128, 32,   896,  false, pB + 15, 0);
    run_shape("pB-d896", 100, 896, 896,   false, pB + 16, 1);  // partial-M
    // NS gram at the full real (r,c) of every muon matrix class:
    // q/k/v/out d x d -> (1024,1024) / (896,896); gate/up d x ff and
    // down ff x d (transposed) -> r=d, c=ff -> (1024,4096) / (896,4096)
    run_gram("pB", 1024, 1024, false, pB + 21, 0);
    run_gram("pB", 896,  896,  false, pB + 22, 1);
    run_gram("pB", 1024, 4096, false, pB + 23, 0);
    run_gram("pB", 896,  4096, false, pB + 24, 1);

    std::printf("SUMMARY checks=%lld failures=%d nan_both=%lld signed_zero_diffs=%lld\n",
                g_checks, g_failures, g_nan_both, g_signed_zero_diffs);
    std::printf("VERDICT %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
