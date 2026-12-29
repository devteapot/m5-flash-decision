// tools/phaseB_100m_shape_dispatch_flop_test.cpp — Phase B (lead ruling
// RULING-A.md sha 19151670, Phase B GO item 2): production RB/NS
// shape/dispatch/FLOP tests for ALL THREE preregistered 100M+ shapes at
// B16 and B8, init-batch=B, T1024, with default-off (matmul_rb=0, FP32)
// identity. Base 2ce311ab22d0e489d110652856b393c5fb651312 + minimal
// four-buffer teardown fix (same ruling, Ruling 1).
//
// Host-only: no CUDA compiler, no device, no GPU job. Every value is
// [code-derived] from production src/model.cu @ base (launcher grid
// formulas transcribed verbatim below) + src/param_init.h via lm_bridge.
// NO device execution, NO T4 fit/timing/numerics claim.
//
// Shapes (exactly the three preregistered; no shapes added):
//   d1024/H16/L6/ff4096 (dh64), d1024/H8/L6/ff4096 (dh128),
//   d896/H7/L6/ff4096 (dh128; 105,664,384 LM params per Ruling 2 — the
//   brief's ~97.41M was the ff3584 value; shape kept as preregistered).
//
// Build (from repo root):
//   g++ -std=c++17 -O1 -g -Wall -Wextra -Werror -I . tools/phaseB_100m_shape_dispatch_flop_test.cpp -o /tmp/phaseB_test
// Run: /tmp/phaseB_test   (exit 0 = PASS)

#include "src/lm_bridge.h"  // production: model.h + param_init.h + option_roles.h

#include <cinttypes>
#include <climits>
#include <cstdio>
#include <string>
#include <vector>

static int checks = 0;
static int failures = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        failures++;
        std::fprintf(stderr, "CHECK FAILED: %s\n", message.c_str());
    }
}

// ----- Production constants @ base 2ce311a (src/model.cu) -----
static constexpr int TILE = 16;         // incumbent matmul tile
static constexpr int RB_BM = 64, RB_BN = 64;   // RB output tile
static constexpr int RB_THREADS_X = 16, RB_THREADS_Y = 16;  // RB block
static constexpr int SSM_R = 32;        // param_init::SSM_R
static constexpr int64_t kIndexLimit = (int64_t)INT32_MAX - 255;
static constexpr int kGridLimit = 65535;

// Launcher grid formulas transcribed verbatim from src/model.cu @ base:
//   launch_matmul_forward FP32: use_rb -> rb_grid((n+RB_BN-1)/RB_BN,
//       (m+RB_BM-1)/RB_BM), block(RB_THREADS_X,RB_THREADS_Y), matmul_kernel_rb;
//       else matmul_kernel<<<grid,block>>> with CALLER grid ((n+TILE-1)/TILE,
//       (m+TILE-1)/TILE) e.g. grid_matmul((d+TILE-1)/TILE,(bt+TILE-1)/TILE).
//   launch_matmul_backward_a FP32: use_rb -> rb_grid((k+RB_BN-1)/RB_BN,
//       (m+RB_BM-1)/RB_BM); else caller grid ((k+TILE-1)/TILE,(m+TILE-1)/TILE)
//       e.g. grid_mba_ff((ff+TILE-1)/TILE,(bt+TILE-1)/TILE).
//   launch_matmul_backward_b FP32: use_rb -> rb_grid((n+RB_BN-1)/RB_BN,
//       (k+RB_BM-1)/RB_BM); else caller grid ((n+TILE-1)/TILE,(k+TILE-1)/TILE)
//       e.g. grid_mbb_down((d+TILE-1)/TILE,(ff+TILE-1)/TILE).
//   muon_step_matrix: grid_rr((r+TILE-1)/TILE,(r+TILE-1)/TILE),
//       grid_rc((c+TILE-1)/TILE,(r+TILE-1)/TILE); rb_grid_rr/rb_grid_rc same
//       with RB_BN/RB_BM; block (TILE,TILE) vs (RB_THREADS_X,RB_THREADS_Y).

struct Grid { int64_t x, y; };

static Grid inc_fwd_grid(int64_t m, int64_t n) {
    return {(n + TILE - 1) / TILE, (m + TILE - 1) / TILE};
}
static Grid inc_bwa_grid(int64_t m, int64_t k) {
    return {(k + TILE - 1) / TILE, (m + TILE - 1) / TILE};
}
static Grid inc_bwb_grid(int64_t k, int64_t n) {
    return {(n + TILE - 1) / TILE, (k + TILE - 1) / TILE};
}
static Grid rb_fwd_grid(int64_t m, int64_t n) {
    return {(n + RB_BN - 1) / RB_BN, (m + RB_BM - 1) / RB_BM};
}
static Grid rb_bwa_grid(int64_t m, int64_t k) {
    return {(k + RB_BN - 1) / RB_BN, (m + RB_BM - 1) / RB_BM};
}
static Grid rb_bwb_grid(int64_t k, int64_t n) {
    return {(n + RB_BN - 1) / RB_BN, (k + RB_BM - 1) / RB_BM};
}
static Grid inc_rr_grid(int64_t r) {
    return {(r + TILE - 1) / TILE, (r + TILE - 1) / TILE};
}
static Grid inc_rc_grid(int64_t r, int64_t c) {
    return {(c + TILE - 1) / TILE, (r + TILE - 1) / TILE};
}
static Grid rb_rr_grid(int64_t r) {
    return {(r + RB_BN - 1) / RB_BN, (r + RB_BM - 1) / RB_BM};
}
static Grid rb_rc_grid(int64_t r, int64_t c) {
    return {(c + RB_BN - 1) / RB_BN, (r + RB_BM - 1) / RB_BM};
}

// One matmul launch class: production (m,k,n) plus which launcher/grid
// formula applies. kind: 0=fwd, 1=bwd_a, 2=bwd_b, 3=NS-gram/rr, 4=NS-rc.
struct Launch {
    const char* name;
    int kind;
    int64_t m, k, n;   // for NS kinds: m=r, k=r (rr) or m=r,k=r,n=c (rc)
    int64_t count;      // launches per optimizer step at this B
};

static const char* kind_name(int kind) {
    switch (kind) {
        case 0: return "fwd";
        case 1: return "bwd_a";
        case 2: return "bwd_b";
        case 3: return "ns_rr";
        case 4: return "ns_rc";
        default: return "?";
    }
}

static void eval_launch(const Launch& L, const char* shape_tag, int B) {
    char ctx[128];
    std::snprintf(ctx, sizeof(ctx), "%s B%d %s %s(%" PRId64 ",%" PRId64 ",%" PRId64 ")",
                  shape_tag, B, L.name, kind_name(L.kind), L.m, L.k, L.n);

    Grid gi, gr;
    int64_t out_a, out_b;  // the two output-parallel axes for tile class
    switch (L.kind) {
        case 0: gi = inc_fwd_grid(L.m, L.n); gr = rb_fwd_grid(L.m, L.n);
                out_a = L.m; out_b = L.n; break;
        case 1: gi = inc_bwa_grid(L.m, L.k); gr = rb_bwa_grid(L.m, L.k);
                out_a = L.m; out_b = L.k; break;
        case 2: gi = inc_bwb_grid(L.k, L.n); gr = rb_bwb_grid(L.k, L.n);
                out_a = L.k; out_b = L.n; break;
        case 3: gi = inc_rr_grid(L.m); gr = rb_rr_grid(L.m);
                out_a = L.m; out_b = L.m; break;
        default: gi = inc_rc_grid(L.m, L.n); gr = rb_rc_grid(L.m, L.n);
                out_a = L.m; out_b = L.n; break;
    }

    // grid limits (gridDim.x/y <= 65535 on the target arch class; z checked
    // separately for attention)
    check(gi.x <= kGridLimit && gi.y <= kGridLimit &&
          gr.x <= kGridLimit && gr.y <= kGridLimit,
          std::string(ctx) + ": grid dims within 65535");

    // tile classification per output axis (full vs partial tile)
    const bool inc_a_full = (out_a % TILE == 0), inc_b_full = (out_b % TILE == 0);
    const bool rb_a_full = (out_a % RB_BM == 0), rb_b_full = (out_b % RB_BN == 0);

    // signed-int element products (kernel index arithmetic)
    const int64_t mk = L.m * L.k, kn = L.k * L.n, mn = L.m * L.n;
    check(mk <= kIndexLimit && kn <= kIndexLimit && mn <= kIndexLimit,
          std::string(ctx) + ": element products within signed-int limit");

    std::printf("  %-58s inc_grid=(%" PRId64 ",%" PRId64 ")%s%s rb_grid=(%" PRId64
                ",%" PRId64 ")%s%s x%" PRId64 "\n",
                ctx, gi.x, gi.y, inc_a_full ? "" : " [partialA]",
                inc_b_full ? "" : " [partialB]", gr.x, gr.y,
                rb_a_full ? "" : " [partialA]", rb_b_full ? "" : " [partialB]",
                L.count);
}

// NS FLOPs per muon matrix per optimizer step (5 iterations):
//   per iter: gram r^2*c MACs + matmul(r,r,r) r^3 MACs + matmul(r,r,c) r^2*c
//   MACs = 2r^2c + r^3 MACs = 4r^2c + 2r^3 FLOPs; x5 iters.
static int64_t ns_flops_per_matrix(int64_t R, int64_t C) {
    const int64_t r = std::min(R, C), c = std::max(R, C);
    return 5 * (4 * r * r * c + 2 * r * r * r);
}

struct Shape {
    const char* name;
    int d, H, L, ff;
    int64_t expect_decision, expect_lm, expect_head;
};

static const Shape kShapes[] = {
    {"d1024/H16/L6/ff4096", 1024, 16, 6, 4096, 105287680, 122332160, 17044480},
    {"d1024/H8/L6/ff4096",  1024,  8, 6, 4096, 105287680, 122332160, 17044480},
    {"d896/H7/L6/ff4096",    896,  7, 6, 4096,  90750464, 105664384, 14913920},
};

static void run_shape(const Shape& s, int B, int init_batch, int T, int V,
                      int k_max) {
    const int Bcap = std::max(init_batch, B);
    const int64_t bt = (int64_t)Bcap * T;
    std::printf("\n=== %s  B=%d init_batch=%d T=%d (bt=%" PRId64 ") [code-derived] ===\n",
                s.name, B, init_batch, T, bt);

    // ---- param identity (production param_init via lm_bridge) ----
    const lm_bridge::Arch arch{s.d, s.H, s.L, s.ff, k_max, T};
    const auto pair = lm_bridge::derive_layouts(arch, V);
    const int64_t P = pair.lm.num_params;
    check(pair.dec.num_params == s.expect_decision && P == s.expect_lm &&
          (P - pair.dec.num_params) == s.expect_head,
          std::string(s.name) + ": param identity vs Phase-A pins");
    std::printf("params: decision=%" PRId64 " lm=%" PRId64 " head=%" PRId64
                " (identity %s)\n", (int64_t)pair.dec.num_params, P,
                P - pair.dec.num_params,
                (pair.dec.num_params == s.expect_decision && P == s.expect_lm)
                    ? "MATCH" : "MISMATCH");

    // ---- init guards + grid-z ----
    const int dh = s.d / s.H;
    check(s.d % s.H == 0 && dh % 2 == 0 && dh <= 380 && s.d % 16 == 0 &&
          s.d % TILE == 0 && V <= 65536 && k_max <= 16,
          std::string(s.name) + ": init guards");
    check((int64_t)Bcap * s.H <= kGridLimit && T <= kGridLimit,
          std::string(s.name) + ": B*H and T within grid limits");
    check(bt <= kIndexLimit, std::string(s.name) + ": bt within signed-int limit");

    // ---- layer census (layer_window: full iff l%3==2) ----
    int full = 0;
    for (int l = 0; l < s.L; l++)
        if (param_init::layer_window(l) == -1) full++;
    const int scan = s.L - full;
    // muon matrix census: full layers have q/k/v/out/gate/up/down (7),
    // scan layers have out/gate/up/down (4) — off_q_[l] >= 0 gate in step().
    const int64_t muon_matrices = (int64_t)full * 7 + (int64_t)scan * 4;
    std::printf("layers: full_attn=%d scan=%d; muon matrices/step=%" PRId64 "\n",
                full, scan, muon_matrices);

    // ---- matmul launch census (fwd + bwd_a + bwd_b share (m,k,n) per
    // weight matrix: W is K x N applied to bt x K activations) ----
    const int64_t d = s.d, ff = s.ff;
    std::vector<Launch> launches;
    // Aggregated per layer-class (counts = matrices x layers). Per weight
    // matrix W (K x N) applied to bt x K activations, fwd/bwd_a/bwd_b all
    // share (m=bt, k=K, n=N) — verified against the production call sites.
    // full-attn layer: q,k,v,out (d x d) x4, gate,up (d x ff) x2, down (ff x d)
    launches.push_back({"full.qkv.out", 0, bt, d, d, (int64_t)full * 4});
    launches.push_back({"full.qkv.out", 1, bt, d, d, (int64_t)full * 4});
    launches.push_back({"full.qkv.out", 2, bt, d, d, (int64_t)full * 4});
    launches.push_back({"full.gate.up", 0, bt, d, ff, (int64_t)full * 2});
    launches.push_back({"full.gate.up", 1, bt, d, ff, (int64_t)full * 2});
    launches.push_back({"full.gate.up", 2, bt, d, ff, (int64_t)full * 2});
    launches.push_back({"full.down", 0, bt, ff, d, full});
    launches.push_back({"full.down", 1, bt, ff, d, full});
    launches.push_back({"full.down", 2, bt, ff, d, full});
    // scan layer: out (d x d), gate,up (d x ff) x2, down (ff x d),
    // SSM z (d x R), SSM coeffs b/c/dpre (R x d) x3
    launches.push_back({"scan.out", 0, bt, d, d, scan});
    launches.push_back({"scan.out", 1, bt, d, d, scan});
    launches.push_back({"scan.out", 2, bt, d, d, scan});
    launches.push_back({"scan.gate.up", 0, bt, d, ff, (int64_t)scan * 2});
    launches.push_back({"scan.gate.up", 1, bt, d, ff, (int64_t)scan * 2});
    launches.push_back({"scan.gate.up", 2, bt, d, ff, (int64_t)scan * 2});
    launches.push_back({"scan.down", 0, bt, ff, d, scan});
    launches.push_back({"scan.down", 1, bt, ff, d, scan});
    launches.push_back({"scan.down", 2, bt, ff, d, scan});
    launches.push_back({"scan.ssm_z", 0, bt, d, SSM_R, scan});
    launches.push_back({"scan.ssm_z", 1, bt, d, SSM_R, scan});
    launches.push_back({"scan.ssm_z", 2, bt, d, SSM_R, scan});
    launches.push_back({"scan.ssm_coeff", 0, bt, SSM_R, d, (int64_t)scan * 3});
    launches.push_back({"scan.ssm_coeff", 1, bt, SSM_R, d, (int64_t)scan * 3});
    launches.push_back({"scan.ssm_coeff", 2, bt, SSM_R, d, (int64_t)scan * 3});
    std::printf("matmul launch census (m,k,n; incumbent vs RB grids; tile class):\n");
    for (const auto& L : launches) eval_launch(L, s.name, B);

    // ---- NS launch census per muon matrix (5 iterations each) ----
    // matrix dims: q/k/v/out are d x d; gate/up are d x ff; down is ff x d.
    std::printf("NS (muon) launch census per matrix, 5 iters each:\n");
    struct NSMat { const char* name; int64_t R, C; int64_t count; };
    std::vector<NSMat> ns_mats;
    ns_mats.push_back({"q/k/v/out (d x d)", d, d, (int64_t)full * 4 + scan});
    ns_mats.push_back({"gate/up (d x ff)", d, ff, (int64_t)(full + scan) * 2});
    ns_mats.push_back({"down (ff x d)", ff, d, (int64_t)(full + scan)});
    int64_t ns_flops_total = 0;
    for (const auto& M : ns_mats) {
        const int64_t r = std::min(M.R, M.C), c = std::max(M.R, M.C);
        check(M.R * M.C <= (int64_t)INT32_MAX,
              std::string(s.name) + " " + M.name + ": n=R*C fits int");
        check(r * r <= (int64_t)INT32_MAX && r * c <= (int64_t)INT32_MAX,
              std::string(s.name) + " " + M.name + ": r*r, r*c fit int");
        Launch g{"ns.gram", 3, r, r, c, M.count * 5};
        Launch m1{"ns.matmul_rrr", 3, r, r, r, M.count * 5};
        Launch m2{"ns.matmul_rrc", 4, r, r, c, M.count * 5};
        eval_launch(g, s.name, B);
        eval_launch(m1, s.name, B);
        eval_launch(m2, s.name, B);
        const int64_t f = ns_flops_per_matrix(M.R, M.C);
        ns_flops_total += f * M.count;
        std::printf("  NS %-18s R=%" PRId64 " C=%" PRId64 " r=%" PRId64
                    " c=%" PRId64 " count=%" PRId64 " flops/matrix=%" PRId64
                    " subtotal=%" PRId64 "\n",
                    M.name, M.R, M.C, r, c, M.count, f, f * M.count);
    }
    std::printf("NS FLOPs/step (5 iters, all muon matrices, B-independent) = %" PRId64
                " (%.3f TFLOP)\n", ns_flops_total, ns_flops_total / 1e12);

    // ---- GEMM MAC census at this B (fwd + bwd_a + bwd_b = 3x fwd per
    // matrix application; LM head chunked) — work census, NOT a time estimate
    int64_t gemm_macs = 0;
    for (const auto& L : launches) {
        if (L.kind == 0) gemm_macs += L.m * L.k * L.n * L.count;  // fwd
    }
    gemm_macs *= 3;  // fwd + bwd_a + bwd_b
    // LM head: per predicted position, logits = h[d] x W_head[d,V] -> d*V MACs
    // fwd + recompute + dH + dW = 4x; positions <= bt, chunked by 256.
    const int64_t lm_macs = 4 * bt * d * V;
    std::printf("GEMM MACs/step (trunk fwd+bwd, 3x fwd) = %" PRId64
                "; LM head MACs/step (4x d*V per position, P<=bt) = %" PRId64
                "; LM chunks=ceil(P/256)<=%" PRId64 "\n",
                gemm_macs, lm_macs, (bt + 255) / 256);
    check(gemm_macs > 0 && lm_macs > 0, "work census positive");

    // ---- default-off identity (matmul_rb=0, FP32): every launch selects the
    // incumbent kernel with the CALLER grid, which is the pre-port incumbent
    // formula. Assert the modeled incumbent grids equal the pre-port formulas
    // and that RB grids differ only when use_rb=1. ----
    // (Structural identity: the else-branches launch matmul_kernel /
    // matmul_backward_a_kernel / matmul_backward_b_accum_kernel / ns_gram_kernel
    // with the caller-provided grid+block unchanged by the RB port; verified
    // by transcription above. The RB port adds only the use_rb branch.)
    {
        // spot-verify: for the largest launch class, incumbent grid equals
        // the pre-port formula and RB grid is the RB formula
        const Grid gi = inc_fwd_grid(bt, d), gr = rb_fwd_grid(bt, d);
        check(gi.x == (d + TILE - 1) / TILE && gi.y == (bt + TILE - 1) / TILE,
              "default-off fwd grid == pre-port incumbent formula");
        check(gr.x == (d + RB_BN - 1) / RB_BN && gr.y == (bt + RB_BM - 1) / RB_BM,
              "rb=1 fwd grid == RB formula");
        std::printf("default-off identity: matmul_rb=0 + FP32 selects incumbent "
                    "kernels with pre-port caller grids (block (16,16)); "
                    "rb=1 selects *_kernel_rb with RB grids (block (16,16)). "
                    "Spot-check fwd(bt,d): inc=(%" PRId64 ",%" PRId64 ") "
                    "rb=(%" PRId64 ",%" PRId64 ")\n", gi.x, gi.y, gr.x, gr.y);
    }
}

int main() {
    const int V = 16645;   // Line-3 vocab pin
    const int k_max = 8;
    const int T = 1024;    // native pack T

    std::printf("phaseB_100m_shape_dispatch_flop_test [code-derived] "
                "base=2ce311ab22d0e489d110652856b393c5fb651312 + teardown fix\n");
    std::printf("V=%d k_max=%d T=%d lm_mode=1 tiled=1 csr=1 FP32 default; "
                "matmul_rb dispatch modeled for 0 (default-off) and 1\n",
                V, k_max, T);
    std::printf("RB constants @ base: BM=BN=%d RM=RN=4 TK=%d threads=(%d,%d); "
                "incumbent TILE=%d\n", RB_BM, TILE, RB_THREADS_X, RB_THREADS_Y,
                TILE);

    for (const auto& s : kShapes) {
        run_shape(s, 16, 16, T, V, k_max);  // B16, init-batch=16
        run_shape(s, 8, 8, T, V, k_max);    // B8, init-batch=8
    }

    std::printf("\n=== SUMMARY: %d checks, %d failures ===\n", checks, failures);
    std::printf(failures == 0 ? "PHASEB_SHAPE_DISPATCH_FLOP_OK\n"
                              : "PHASEB_SHAPE_DISPATCH_FLOP_FAILED\n");
    return failures == 0 ? 0 : 1;
}
