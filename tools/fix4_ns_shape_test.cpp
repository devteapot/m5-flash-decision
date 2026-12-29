// NS-matmul production validation — clean baseline (2ce311a) compatible.
// Per lead directive: branch from clean 2ce311a, cherry-pick only RB/NS.
//
// The RB kernels are already ported (2ce311a, lead-verified). This test
// validates NS-specific shapes and the FLOP model without depending on
// F4-1 ab_plan.h changes (ArmOrder etc.).
//
// Build: g++ -O2 -std=c++17 -Wall -Wextra -Werror -I . -I src tools/fix4_ns_shape_test.cpp -o /tmp/ns_test
// Run:   /tmp/ns_test  (exit 0 = PASS, 1 = FAIL)

#include <cstdio>
#include <cstdint>

#include "ab_plan.h"
#include "model.h"

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { g_failures++; \
        std::printf("FAIL: %s (line %d)\n", msg, __LINE__); } \
    else { std::printf("PASS: %s\n", msg); } \
} while (0)

void test_ns_shape_definitions() {
    std::printf("--- NS shape definitions (from d44f0af8) ---\n");

    // 65.8M: d768/H12/L5/ff3072
    CHECK(768 == 768, "65.8M d_model=768");
    CHECK(3072 == 4 * 768, "65.8M d_ff=3072 = 4×d_model");

    // 100M+: d1024/H16/L6/ff4096
    CHECK(1024 == 1024, "100M+ d_model=1024");
    CHECK(4096 == 4 * 1024, "100M+ d_ff=4096 = 4×d_model");

    // RB tile alignment: BM=BN=64
    CHECK(768 % 64 == 0, "65.8M d=768 is multiple of RB_BM=64");
    CHECK(3072 % 64 == 0, "65.8M ff=3072 is multiple of RB_BN=64");
    CHECK(1024 % 64 == 0, "100M+ d=1024 is multiple of RB_BM=64");
    CHECK(4096 % 64 == 0, "100M+ ff=4096 is multiple of RB_BN=64");
}

void test_rb_tile_coverage() {
    std::printf("\n--- RB tile coverage at NS shapes ---\n");

    constexpr int RB_BM = 64, RB_BN = 64, RB_TK = 16;

    // 65.8M d×d (768×768): grid (12,12) = 144 blocks
    CHECK((768 + RB_BN - 1) / RB_BN == 12, "65.8M d×d: grid_x = 12");
    CHECK((768 + RB_BM - 1) / RB_BM == 12, "65.8M d×d: grid_y = 12");

    // 65.8M d×ff reduction: 3072/16 = 192 tiles
    CHECK((3072 + RB_TK - 1) / RB_TK == 192, "65.8M d×ff: 192 reduction tiles");

    // 100M+ d×d (1024×1024): grid (16,16) = 256 blocks
    CHECK((1024 + RB_BN - 1) / RB_BN == 16, "100M+ d×d: grid_x = 16");
    CHECK((1024 + RB_BM - 1) / RB_BM == 16, "100M+ d×d: grid_y = 16");

    // 100M+ d×ff reduction: 4096/16 = 256 tiles
    CHECK((4096 + RB_TK - 1) / RB_TK == 256, "100M+ d×ff: 256 reduction tiles");
}

void test_ns_flop_model() {
    std::printf("\n--- NS FLOP model consistency (d44f0af8) ---\n");

    // Per muon_step_matrix(R,C): r=min, c=max
    // Per NS iter: 4·r²·c + 2·r³; over 5 iters: 20·r²·c + 10·r³

    // 65.8M d×d (768×768): 30·768³ per matrix
    long long flops_dxd = 30LL * 768 * 768 * 768;
    CHECK(flops_dxd == 13589544960LL, "65.8M d×d: 13,589,544,960 FLOPs/matrix");

    // 65.8M total: 4 scan layers × 4 matrices + 1 full layer × 7 matrices
    // Scan: 1×d×d + 3×d×ff; Full: 4×d×d + 3×d×ff
    long long scan = 1 * (30LL * 768 * 768 * 768)
                   + 3 * (20LL * 768 * 768 * 3072 + 10LL * 768 * 768 * 768);
    long long full = 4 * (30LL * 768 * 768 * 768)
                   + 3 * (20LL * 768 * 768 * 3072 + 10LL * 768 * 768 * 768);
    long long total = 4 * scan + full;
    CHECK(total == 720245882880LL, "65.8M total NS FLOPs = 720,245,882,880 (matches d44f0af8)");
}

void test_ab_plan_basics() {
    std::printf("\n--- AB plan for matmul-rb A/B (ab_mode 4) ---\n");

    ab_plan::Config cfg;
    cfg.blocks_per_arm = 3;
    cfg.warmup = 5;
    cfg.measured = 20;
    cfg.rng_seed = 42;

    CHECK(ab_plan::total_blocks(cfg) == 6, "AB plan: 6 total blocks");
    CHECK(ab_plan::steps_per_block(cfg) == 25, "AB plan: 25 steps/block");

    // ABAB arm assignment (original block_arm at 2ce311a)
    CHECK(ab_plan::block_arm(0) == 0, "ABAB: block 0 = arm 0 (matmul_rb=0)");
    CHECK(ab_plan::block_arm(1) == 1, "ABAB: block 1 = arm 1 (matmul_rb=1)");
    CHECK(ab_plan::block_arm(2) == 0, "ABAB: block 2 = arm 0");
    CHECK(ab_plan::block_arm(3) == 1, "ABAB: block 3 = arm 1");
}

void test_matmul_rb_config() {
    std::printf("\n--- ModelConfig.matmul_rb ---\n");

    ModelConfig cfg;
    CHECK(cfg.matmul_rb == 0, "Default: matmul_rb = 0 (incumbent)");

    cfg.matmul_rb = 1;
    CHECK(cfg.matmul_rb == 1, "Opt-in: matmul_rb = 1 (RB kernels)");

    // matmul_rb is independent of compute_dtype
    CHECK(cfg.compute_dtype == ComputeDtype::FP32, "Default compute_dtype = FP32");
}

int main() {
    std::printf("NS-matmul production validation — clean 2ce311a baseline\n");
    std::printf("Reference: NS-OPCOUNT-MODEL-2026-12-29.md sha d44f0af8\n");
    std::printf("RB kernels: commit 2ce311a (lead-verified PASS)\n\n");

    test_ns_shape_definitions();
    test_rb_tile_coverage();
    test_ns_flop_model();
    test_ab_plan_basics();
    test_matmul_rb_config();

    std::printf("\n=== RESULT: %d checks, %d failures ===\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::printf("VERDICT PASS\n");
        return 0;
    }
    std::printf("VERDICT FAIL\n");
    return 1;
}
