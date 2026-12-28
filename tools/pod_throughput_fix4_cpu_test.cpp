// pod-throughput Fix 4 (2026-12-28) — hermetic CPU bit-identity proof for the
// PROPOSED register-blocked fp32 matmuls (design:
// docs/research/pod-throughput-fix4-regblock-matmul-design-20261228.md).
// Base cef509c7, detached WT wt/pod-throughput-fix4; design/host proofs only
// per lead ruling (no device code, no GPU).
//
// Host-only: no CUDA compiler, GPU, provider, pool, OD data, or PMC pack.
// Build: g++ -O2 -std=c++17 tools/pod_throughput_fix4_cpu_test.cpp -o /tmp/fix4_test
// Run:   /tmp/fix4_test   (exit 0 = PASS, 1 = FAIL)
//
// Method: faithful host simulation of (a) the INCUMBENT loop nests (cef509c7
// src/model.cu: matmul_kernel, matmul_backward_a_kernel,
// matmul_backward_b_accum_kernel, ns_gram_kernel — reduction index ascending
// globally, guarded 0.0f loads, UNBOUNDED 16-wide inner tile loop) and
// (b) the PROPOSED register-blocked nests (BM=BN=64 output tile, 16x16
// threads, RM=RN=4 registers per thread, TK=16 reduction tiles, guarded
// shared loads with the same 0.0f semantics, unbounded inner width, guarded
// stores; bwd_b keeps sum-from-0.0f + guarded +=). Raw float-bit comparison
// on identical inputs; run order interleaved per rep; master seed printed.
//
// Predeclared tolerance (same as v1): finite values must be BIT-IDENTICAL
// (0 ulp); NaN inputs must yield NaN on both sides (payload may differ);
// signed-zero bit diffs are counted and reported separately.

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
    std::printf("CASE %-40s %s\n", name, ok ? "PASS" : "FAIL");
    if (!ok) g_failures++;
}

// ---------------------------------------------------------------------------
// Incumbent simulations (cef509c7 loop nests, verbatim order).
// ---------------------------------------------------------------------------

// matmul_kernel: C[row,col] = sum over t (k-tiles asc), i in 0..15 (unbounded)
// of guard(A[row*k + t*16+i]) * guard(B[(t*16+i)*n + col]).
static void inc_fwd(const float* A, const float* B, float* C, int m, int k, int n) {
    for (int row = 0; row < m; row++)
        for (int col = 0; col < n; col++) {
            float sum = 0.0f;
            for (int t = 0; t < (k + 15) / 16; t++)
                for (int i = 0; i < 16; i++) {
                    const int a_col = t * 16 + i, b_row = t * 16 + i;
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
            for (int t = 0; t < (n + 15) / 16; t++)
                for (int i = 0; i < 16; i++) {
                    const int dc_col = t * 16 + i, b_col = t * 16 + i;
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
            for (int t = 0; t < (m + 15) / 16; t++)
                for (int i = 0; i < 16; i++) {
                    const int a_row = t * 16 + i, dc_row = t * 16 + i;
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
            for (int t = 0; t < (c + 15) / 16; t++)
                for (int m2 = 0; m2 < 16; m2++) {
                    const int kk = t * 16 + m2;
                    const float a = (i < r && kk < c) ? W[(size_t)i * c + kk] : 0.0f;
                    const float b = (j < r && kk < c) ? W[(size_t)j * c + kk] : 0.0f;
                    sum += a * b;
                }
            A[(size_t)i * r + j] = sum;
        }
}

// ---------------------------------------------------------------------------
// Proposed register-blocked simulations (design section 2): BM=BN=64 output
// tile, 16x16 threads, RM=RN=4, TK=16 reduction tiles, guarded shared loads
// (same 0.0f semantics), UNBOUNDED inner width TK, guarded stores.
// ---------------------------------------------------------------------------

static constexpr int BM = 64, BN = 64, RM = 4, RN = 4, TK = 16;

// Proposed fwd: C[m,n] = A[m,k] @ B[k,n].
static void prop_fwd(const float* A, const float* B, float* C, int m, int k, int n) {
    std::vector<float> SA((size_t)BM * TK), SB((size_t)TK * BN);
    for (int by = 0; by < m; by += BM)
        for (int bx = 0; bx < n; bx += BN) {
            float acc[256][4][4];  // [thread][r][c], thread = ty*16+tx in [0,256)
            std::memset(acc, 0, sizeof(acc));
            for (int t = 0; t < (k + TK - 1) / TK; t++) {
                // cooperative guarded load of A-sub [BM x TK] and B-sub [TK x BN]
                for (int r = 0; r < BM; r++)
                    for (int kk = 0; kk < TK; kk++) {
                        const int grow = by + r, gcol = t * TK + kk;
                        SA[(size_t)r * TK + kk] =
                            (grow < m && gcol < k) ? A[(size_t)grow * k + gcol] : 0.0f;
                    }
                for (int kk = 0; kk < TK; kk++)
                    for (int c2 = 0; c2 < BN; c2++) {
                        const int grow = t * TK + kk, gcol = bx + c2;
                        SB[(size_t)kk * BN + c2] =
                            (grow < k && gcol < n) ? B[(size_t)grow * n + gcol] : 0.0f;
                    }
                for (int ty = 0; ty < 16; ty++)
                    for (int tx = 0; tx < 16; tx++) {
                        const int th = ty * 16 + tx;
                        for (int kk = 0; kk < TK; kk++) {  // unbounded full width
                            float a[RM], b[RN];
                            for (int r = 0; r < RM; r++)
                                a[r] = SA[(size_t)(ty * RM + r) * TK + kk];
                            for (int c2 = 0; c2 < RN; c2++)
                                b[c2] = SB[(size_t)kk * BN + (tx * RN + c2)];
                            for (int r = 0; r < RM; r++)
                                for (int c2 = 0; c2 < RN; c2++)
                                    acc[th][r][c2] += a[r] * b[c2];
                        }
                    }
            }
            for (int ty = 0; ty < 16; ty++)
                for (int tx = 0; tx < 16; tx++) {
                    const int th = ty * 16 + tx;
                    for (int r = 0; r < RM; r++)
                        for (int c2 = 0; c2 < RN; c2++) {
                            const int grow = by + ty * RM + r, gcol = bx + tx * RN + c2;
                            if (grow < m && gcol < n)
                                C[(size_t)grow * n + gcol] = acc[th][r][c2];
                        }
                }
        }
}

// Proposed bwd_a: dA[m,k] = dC[m,n] @ B[k,n]^T (reduction over n).
static void prop_bwd_a(const float* dC, const float* B, float* dA, int m, int k, int n) {
    std::vector<float> SA((size_t)BM * TK), SB((size_t)TK * BN);
    for (int by = 0; by < m; by += BM)
        for (int bx = 0; bx < k; bx += BN) {
            float acc[256][4][4];  // [thread][r][c], thread = ty*16+tx in [0,256)
            std::memset(acc, 0, sizeof(acc));
            for (int t = 0; t < (n + TK - 1) / TK; t++) {
                for (int r = 0; r < BM; r++)
                    for (int kk = 0; kk < TK; kk++) {
                        const int grow = by + r, gcol = t * TK + kk;
                        SA[(size_t)r * TK + kk] =
                            (grow < m && gcol < n) ? dC[(size_t)grow * n + gcol] : 0.0f;
                    }
                for (int kk = 0; kk < TK; kk++)
                    for (int c2 = 0; c2 < BN; c2++) {
                        const int grow = bx + c2, gcol = t * TK + kk;
                        SB[(size_t)kk * BN + c2] =
                            (grow < k && gcol < n) ? B[(size_t)grow * n + gcol] : 0.0f;
                    }
                for (int ty = 0; ty < 16; ty++)
                    for (int tx = 0; tx < 16; tx++) {
                        const int th = ty * 16 + tx;
                        for (int kk = 0; kk < TK; kk++) {
                            float a[RM], b[RN];
                            for (int r = 0; r < RM; r++)
                                a[r] = SA[(size_t)(ty * RM + r) * TK + kk];
                            for (int c2 = 0; c2 < RN; c2++)
                                b[c2] = SB[(size_t)kk * BN + (tx * RN + c2)];
                            for (int r = 0; r < RM; r++)
                                for (int c2 = 0; c2 < RN; c2++)
                                    acc[th][r][c2] += a[r] * b[c2];
                        }
                    }
            }
            for (int ty = 0; ty < 16; ty++)
                for (int tx = 0; tx < 16; tx++) {
                    const int th = ty * 16 + tx;
                    for (int r = 0; r < RM; r++)
                        for (int c2 = 0; c2 < RN; c2++) {
                            const int grow = by + ty * RM + r, gcol = bx + tx * RN + c2;
                            if (grow < m && gcol < k)
                                dA[(size_t)grow * k + gcol] = acc[th][r][c2];
                        }
                }
        }
}

// Proposed bwd_b: dB[k,n] += A[m,k]^T @ dC[m,n] (reduction over m; sum from
// 0.0f, guarded += at store — incumbent subtotal pattern preserved).
static void prop_bwd_b(const float* A, const float* dC, float* dB, int m, int k, int n) {
    std::vector<float> SA((size_t)BM * TK), SB((size_t)TK * BN);
    for (int by = 0; by < k; by += BM)          // output rows over k
        for (int bx = 0; bx < n; bx += BN) {    // output cols over n
            float acc[256][4][4];  // [thread][r][c], thread = ty*16+tx in [0,256)
            std::memset(acc, 0, sizeof(acc));
            for (int t = 0; t < (m + TK - 1) / TK; t++) {
                // A-sub: A[mm, row] for mm in tile, row in [by, by+BM)
                for (int r = 0; r < BM; r++)
                    for (int kk = 0; kk < TK; kk++) {
                        const int gmm = t * TK + kk, grow = by + r;
                        SA[(size_t)r * TK + kk] =
                            (gmm < m && grow < k) ? A[(size_t)gmm * k + grow] : 0.0f;
                    }
                // dC-sub: dC[mm, col] for mm in tile, col in [bx, bx+BN)
                for (int kk = 0; kk < TK; kk++)
                    for (int c2 = 0; c2 < BN; c2++) {
                        const int gmm = t * TK + kk, gcol = bx + c2;
                        SB[(size_t)kk * BN + c2] =
                            (gmm < m && gcol < n) ? dC[(size_t)gmm * n + gcol] : 0.0f;
                    }
                for (int ty = 0; ty < 16; ty++)
                    for (int tx = 0; tx < 16; tx++) {
                        const int th = ty * 16 + tx;
                        for (int kk = 0; kk < TK; kk++) {
                            float a[RM], b[RN];
                            for (int r = 0; r < RM; r++)
                                a[r] = SA[(size_t)(ty * RM + r) * TK + kk];
                            for (int c2 = 0; c2 < RN; c2++)
                                b[c2] = SB[(size_t)kk * BN + (tx * RN + c2)];
                            for (int r = 0; r < RM; r++)
                                for (int c2 = 0; c2 < RN; c2++)
                                    acc[th][r][c2] += a[r] * b[c2];
                        }
                    }
            }
            for (int ty = 0; ty < 16; ty++)
                for (int tx = 0; tx < 16; tx++) {
                    const int th = ty * 16 + tx;
                    for (int r = 0; r < RM; r++)
                        for (int c2 = 0; c2 < RN; c2++) {
                            const int grow = by + ty * RM + r, gcol = bx + tx * RN + c2;
                            if (grow < k && gcol < n)
                                dB[(size_t)grow * n + gcol] += acc[th][r][c2];
                        }
                }
        }
}

// Proposed gram: A[i,j] = sum over kk ascending of W[i*c+kk]*W[j*c+kk].
static void prop_gram(const float* W, float* A, int r, int c) {
    std::vector<float> SA((size_t)BM * TK), SB((size_t)TK * BN);
    for (int by = 0; by < r; by += BM)
        for (int bx = 0; bx < r; bx += BN) {
            float acc[256][4][4];  // [thread][r][c], thread = ty*16+tx in [0,256)
            std::memset(acc, 0, sizeof(acc));
            for (int t = 0; t < (c + TK - 1) / TK; t++) {
                for (int rr = 0; rr < BM; rr++)
                    for (int kk = 0; kk < TK; kk++) {
                        const int gi = by + rr, gk = t * TK + kk;
                        SA[(size_t)rr * TK + kk] =
                            (gi < r && gk < c) ? W[(size_t)gi * c + gk] : 0.0f;
                    }
                for (int kk = 0; kk < TK; kk++)
                    for (int c2 = 0; c2 < BN; c2++) {
                        const int gj = bx + c2, gk = t * TK + kk;
                        SB[(size_t)kk * BN + c2] =
                            (gj < r && gk < c) ? W[(size_t)gj * c + gk] : 0.0f;
                    }
                for (int ty = 0; ty < 16; ty++)
                    for (int tx = 0; tx < 16; tx++) {
                        const int th = ty * 16 + tx;
                        for (int kk = 0; kk < TK; kk++) {
                            float a[RM], b[RN];
                            for (int rr = 0; rr < RM; rr++)
                                a[rr] = SA[(size_t)(ty * RM + rr) * TK + kk];
                            for (int c2 = 0; c2 < RN; c2++)
                                b[c2] = SB[(size_t)kk * BN + (tx * RN + c2)];
                            for (int rr = 0; rr < RM; rr++)
                                for (int c2 = 0; c2 < RN; c2++)
                                    acc[th][rr][c2] += a[rr] * b[c2];
                        }
                    }
            }
            for (int ty = 0; ty < 16; ty++)
                for (int tx = 0; tx < 16; tx++) {
                    const int th = ty * 16 + tx;
                    for (int rr = 0; rr < RM; rr++)
                        for (int c2 = 0; c2 < RN; c2++) {
                            const int gi = by + ty * RM + rr, gj = bx + tx * RN + c2;
                            if (gi < r && gj < r)
                                A[(size_t)gi * r + gj] = acc[th][rr][c2];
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

    char name[64];
    bool ok;

    // fwd
    std::vector<float> c_inc((size_t)m * n), c_prop((size_t)m * n);
    if (rep % 2 == 0) { inc_fwd(A.data(), B.data(), c_inc.data(), m, k, n);
                        prop_fwd(A.data(), B.data(), c_prop.data(), m, k, n); }
    else              { prop_fwd(A.data(), B.data(), c_prop.data(), m, k, n);
                        inc_fwd(A.data(), B.data(), c_inc.data(), m, k, n); }
    ok = true;
    for (size_t i = 0; i < c_inc.size(); i++) ok &= bits_eq(c_inc[i], c_prop[i], "fwd", (long long)i);
    std::snprintf(name, sizeof(name), "%s fwd m=%d k=%d n=%d%s rep=%d", tag, m, k, n,
                  adversarial ? " adv" : "", rep);
    report(name, ok);

    // bwd_a (reduction over n; output [m,k])
    std::vector<float> da_inc((size_t)m * k), da_prop((size_t)m * k);
    if (rep % 2 == 0) { inc_bwd_a(dC.data(), B.data(), da_inc.data(), m, k, n);
                        prop_bwd_a(dC.data(), B.data(), da_prop.data(), m, k, n); }
    else              { prop_bwd_a(dC.data(), B.data(), da_prop.data(), m, k, n);
                        inc_bwd_a(dC.data(), B.data(), da_inc.data(), m, k, n); }
    ok = true;
    for (size_t i = 0; i < da_inc.size(); i++) ok &= bits_eq(da_inc[i], da_prop[i], "bwd_a", (long long)i);
    std::snprintf(name, sizeof(name), "%s bwd_a m=%d k=%d n=%d%s rep=%d", tag, m, k, n,
                  adversarial ? " adv" : "", rep);
    report(name, ok);

    // bwd_b (reduction over m; output [k,n]; running += pattern)
    std::vector<float> db_inc((size_t)k * n), db_prop((size_t)k * n);
    for (auto& x : db_inc) x = draw(adversarial);
    db_prop = db_inc;
    if (rep % 2 == 0) { inc_bwd_b(A.data(), dC.data(), db_inc.data(), m, k, n);
                        prop_bwd_b(A.data(), dC.data(), db_prop.data(), m, k, n); }
    else              { prop_bwd_b(A.data(), dC.data(), db_prop.data(), m, k, n);
                        inc_bwd_b(A.data(), dC.data(), db_inc.data(), m, k, n); }
    ok = true;
    for (size_t i = 0; i < db_inc.size(); i++) ok &= bits_eq(db_inc[i], db_prop[i], "bwd_b", (long long)i);
    std::snprintf(name, sizeof(name), "%s bwd_b m=%d k=%d n=%d%s rep=%d", tag, m, k, n,
                  adversarial ? " adv" : "", rep);
    report(name, ok);
}

static void run_gram(const char* tag, int r, int c, bool adversarial,
                     uint64_t seed, int rep) {
    g_rng.seed(seed);
    std::vector<float> W((size_t)r * c);
    for (auto& x : W) x = draw(adversarial);
    std::vector<float> a_inc((size_t)r * r), a_prop((size_t)r * r);
    if (rep % 2 == 0) { inc_gram(W.data(), a_inc.data(), r, c);
                        prop_gram(W.data(), a_prop.data(), r, c); }
    else              { prop_gram(W.data(), a_prop.data(), r, c);
                        inc_gram(W.data(), a_inc.data(), r, c); }
    bool ok = true;
    for (size_t i = 0; i < a_inc.size(); i++) ok &= bits_eq(a_inc[i], a_prop[i], "gram", (long long)i);
    char name[64];
    std::snprintf(name, sizeof(name), "%s gram r=%d c=%d%s rep=%d", tag, r, c,
                  adversarial ? " adv" : "", rep);
    report(name, ok);
}

int main() {
    const uint64_t master = 0xF1A400000001ULL;
    std::printf("pod-throughput Fix4 CPU bit-identity suite (design/host proofs only)\n");
    std::printf("method: incumbent cef509c7 loop nests vs proposed register-blocked "
                "nests (BM=BN=64 RM=RN=4 TK=16); interleaved order per rep; "
                "master_seed=%llu\n", (unsigned long long)master);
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

    // odd shapes (reduction dims not multiples of 16 -> OOB guards)
    const int odd[][3] = {{35, 20, 67}, {70, 256, 1003}, {129, 17, 33}, {64, 48, 80}};
    for (int rep = 0; rep < 2; rep++)
        for (auto& s : odd)
            run_shape("odd", s[0], s[1], s[2], false, master + 200 + rep * 7 + s[1], rep);

    // adversarial pools on small + config-ish shapes
    const int adv[][3] = {{64, 32, 48}, {128, 256, 64}, {35, 20, 67}};
    for (int rep = 0; rep < 2; rep++)
        for (auto& s : adv)
            run_shape("adv", s[0], s[1], s[2], true, master + 300 + rep * 7 + s[1], rep);

    // gram (Muon NS): config + odd + adversarial
    for (int rep = 0; rep < 2; rep++) {
        run_gram("cfg", 256, 256, false, master + 400 + rep, rep);
        run_gram("cfg", 256, 1024, false, master + 410 + rep, rep);
        run_gram("odd", 70, 100, false, master + 420 + rep, rep);
        run_gram("adv", 48, 64, true, master + 430 + rep, rep);
    }

    std::printf("SUMMARY checks=%lld failures=%d nan_both=%lld signed_zero_diffs=%lld\n",
                g_checks, g_failures, g_nan_both, g_signed_zero_diffs);
    std::printf("VERDICT %s\n", g_failures == 0 ? "PASS" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
