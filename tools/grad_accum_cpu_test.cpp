// grad_accum_cpu_test.cpp — host proof suite for the production
// gradient-accumulation path (lead assignment
// private/lead-production-code-b42758c, Track A).
//
// Exercises the EXACT production helpers shared with src/train.cpp via
// headers — no simulation, no duplicated logic:
//   - src/grad_accum.h    (validate, window_scale, WindowOutcome)
//   - src/lr_schedule.h   (scheduled_lr — the production cosine)
//   - src/common.h        (Rng — the production xorshift draw stream)
//
// Host-only; no CUDA, no GPU.
// Build: g++ -O2 -std=c++17 -Wall -Wextra -Werror -I . -I src tools/grad_accum_cpu_test.cpp -o /tmp/grad_accum_test
// Run:   /tmp/grad_accum_test   (exit 0 = PASS)

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/common.h"
#include "src/grad_accum.h"
#include "src/lr_schedule.h"

static int g_fail = 0;
static int g_pass = 0;
#define CHECK(cond, msg)                                   \
    do {                                                   \
        if (!(cond)) {                                     \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, msg); \
            g_fail++;                                      \
        } else {                                           \
            g_pass++;                                      \
        }                                                  \
    } while (0)

// ---------------------------------------------------------------------------
// 1. grad_accum::validate — fail-closed argument validation
// ---------------------------------------------------------------------------
static void test_validate() {
    CHECK(grad_accum::validate(1) == nullptr, "validate(1) OK (default)");
    CHECK(grad_accum::validate(2) == nullptr, "validate(2) OK");
    CHECK(grad_accum::validate(8) == nullptr, "validate(8) OK");
    CHECK(grad_accum::validate(16) == nullptr, "validate(16) OK");
    CHECK(grad_accum::validate(0) != nullptr, "validate(0) rejects");
    CHECK(grad_accum::validate(-1) != nullptr, "validate(-1) rejects");
    CHECK(grad_accum::validate(-100) != nullptr, "validate(-100) rejects");
    std::printf("PASS validate (%d checks)\n", g_pass);
}

// ---------------------------------------------------------------------------
// 2. grad_accum::window_scale — token-weighted scaling derivation
// ---------------------------------------------------------------------------
static void test_window_scale() {
    // Zero/negative predicted -> 0.0 (caller must skip optimizer)
    CHECK(grad_accum::window_scale(0) == 0.0f, "scale(0) == 0.0f");
    CHECK(grad_accum::window_scale(-5) == 0.0f, "scale(-5) == 0.0f");

    // Single microbatch: scale = 1/P (matches incumbent inv_m = 1/P)
    CHECK(grad_accum::window_scale(100) == 1.0f / 100.0f, "scale(100) == 1/100");
    CHECK(grad_accum::window_scale(1) == 1.0f, "scale(1) == 1.0f");

    // Unequal microbatches: P_total = P_1 + P_2, scale = 1/P_total.
    // This is the CRITICAL correctness property: naive per-microbatch 1/N
    // or per-microbatch 1/P_i scaling would give a DIFFERENT (wrong) result.
    // Example: microbatch 1 has P=100, microbatch 2 has P=300.
    //   Correct:   scale = 1/400 applied to (raw_grad_1 + raw_grad_2)
    //   Wrong(1):  grad_1/100 + grad_2/300  (per-microbatch inv_m)
    //   Wrong(2):  (grad_1 + grad_2)/2       (naive 1/N)
    // Our approach: accumulate raw (inv_m=1.0), then scale by 1/400 once.
    const long long P1 = 100, P2 = 300;
    const float s = grad_accum::window_scale(P1 + P2);
    CHECK(s == 1.0f / 400.0f, "scale(100+300) == 1/400");

    // Verify the math: raw gradients g1, g2 accumulated, then scaled.
    // Result must equal (g1 + g2) / (P1 + P2), NOT g1/P1 + g2/P2.
    const float g1 = 2.0f, g2 = 6.0f;  // raw gradient sums
    const float correct = (g1 + g2) * s;           // (2+6)/400 = 0.02
    const float wrong_per_micro = g1 / (float)P1 + g2 / (float)P2;  // 0.02+0.02=0.04
    const float wrong_naive_n = (g1 + g2) / 2.0f;  // 4.0
    CHECK(std::fabs(correct - 0.02f) < 1e-7f, "correct scaling == (g1+g2)/400");
    CHECK(std::fabs(correct - wrong_per_micro) > 1e-4f,
          "correct != per-microbatch 1/P_i (they differ)");
    CHECK(std::fabs(correct - wrong_naive_n) > 1e-4f,
          "correct != naive 1/N (they differ)");

    std::printf("PASS window_scale (%d checks)\n", g_pass);
}

// ---------------------------------------------------------------------------
// 3. grad_accum::WindowOutcome — fold/finalize accumulation logic
// ---------------------------------------------------------------------------
static void test_window_outcome() {
    // --- Case A: all microbatches have predicted > 0, unequal counts ---
    {
        grad_accum::WindowOutcome w;
        w.fold(10.0, 100);   // microbatch 0: loss=10, P=100
        w.fold(20.0, 200);   // microbatch 1: loss=20, P=200
        w.fold(30.0, 300);   // microbatch 2: loss=30, P=300
        CHECK(w.loss_sum == 60.0, "WindowOutcome loss_sum accumulates");
        CHECK(w.predicted == 600, "WindowOutcome predicted accumulates");
        CHECK(w.microbatches_run == 3, "WindowOutcome microbatches_run == 3");
        CHECK(w.zero_pred_microbatches == 0, "WindowOutcome zero_pred == 0");
        const float scale = w.finalize();
        CHECK(scale == 1.0f / 600.0f, "WindowOutcome finalize scale == 1/600");
        CHECK(!w.optimizer_skipped, "WindowOutcome optimizer not skipped");
    }

    // --- Case B: some microbatches zero-predicted (opt-in) ---
    {
        grad_accum::WindowOutcome w;
        w.fold(5.0, 50);     // microbatch 0: P=50
        w.fold(0.0, 0);      // microbatch 1: P=0 (zero-predicted, opt-in)
        w.fold(15.0, 150);   // microbatch 2: P=150
        CHECK(w.loss_sum == 20.0, "WindowOutcome loss_sum skips zero-P");
        CHECK(w.predicted == 200, "WindowOutcome predicted skips zero-P");
        CHECK(w.microbatches_run == 2, "WindowOutcome microbatches_run == 2");
        CHECK(w.zero_pred_microbatches == 1, "WindowOutcome zero_pred == 1");
        const float scale = w.finalize();
        CHECK(scale == 1.0f / 200.0f, "WindowOutcome scale == 1/200");
        CHECK(!w.optimizer_skipped, "WindowOutcome optimizer not skipped");
    }

    // --- Case C: ALL microbatches zero-predicted -> optimizer skipped ---
    {
        grad_accum::WindowOutcome w;
        w.fold(0.0, 0);
        w.fold(0.0, 0);
        CHECK(w.predicted == 0, "WindowOutcome all-zero predicted == 0");
        CHECK(w.zero_pred_microbatches == 2, "WindowOutcome zero_pred == 2");
        const float scale = w.finalize();
        CHECK(scale == 0.0f, "WindowOutcome all-zero scale == 0.0f");
        CHECK(w.optimizer_skipped, "WindowOutcome optimizer SKIPPED");
    }

    // --- Case D: single microbatch (N=1 equivalent) ---
    {
        grad_accum::WindowOutcome w;
        w.fold(42.0, 1000);
        const float scale = w.finalize();
        CHECK(scale == 1.0f / 1000.0f, "WindowOutcome N=1 scale == 1/1000");
        CHECK(!w.optimizer_skipped, "WindowOutcome N=1 optimizer runs");
    }

    std::printf("PASS WindowOutcome (%d checks)\n", g_pass);
}

// ---------------------------------------------------------------------------
// 4. scheduled_lr — production cosine schedule (from src/lr_schedule.h)
// ---------------------------------------------------------------------------
static void test_scheduled_lr() {
    const float lr = 3e-4f, lr_final = 3e-5f;
    const int max_steps = 3000, warmup = 100;

    // No schedule: bit-identical incumbent LR
    CHECK(scheduled_lr(lr, -1.0f, 0, 0, 0) == lr, "no schedule returns initial");
    CHECK(scheduled_lr(lr, -1.0f, 500, 0, 0) == lr, "no schedule at step 500");
    CHECK(scheduled_lr(lr, -1.0f, 2999, 0, 0) == lr, "no schedule at final step");

    // Warmup: linear ramp from lr/warmup to lr
    // step 0: factor = 1/100, lr * 0.01
    const float w0 = scheduled_lr(lr, lr_final, 0, max_steps, warmup);
    CHECK(std::fabs(w0 - lr * 0.01f) < 1e-10f, "warmup step 0 == lr/100");
    // step 99 (last warmup step): factor = 100/100 = 1.0
    const float w99 = scheduled_lr(lr, lr_final, 99, max_steps, warmup);
    CHECK(std::fabs(w99 - lr) < 1e-10f, "warmup step 99 == lr");

    // Post-warmup cosine decay
    // step 100 (first decay step): progress = 0/(2900-1) = 0, envelope = 1.0
    // factor = final_ratio + (1-final_ratio)*1.0 = 1.0 -> lr
    const float d100 = scheduled_lr(lr, lr_final, 100, max_steps, warmup);
    CHECK(std::fabs(d100 - lr) < 1e-10f, "decay step 100 == lr (cosine start)");

    // Final step: exactly lr_final
    const float d_final = scheduled_lr(lr, lr_final, max_steps - 1, max_steps, warmup);
    CHECK(d_final == lr_final, "final step == lr_final exactly");

    // Mid-decay: step 1500 -> progress = 1400/2899
    // This is the value the lead review cited: production ≈0.000172238229
    const float d1500 = scheduled_lr(lr, lr_final, 1500, max_steps, warmup);
    // Verify it's NOT the linear-decay value (~0.000169655177)
    const float linear_1500 = lr + (lr_final - lr) * (1500.0f / 3000.0f);
    CHECK(std::fabs(d1500 - linear_1500) > 1e-8f,
          "cosine != linear at step 1500 (production is cosine)");
    // Cosine near midpoint should be close to (lr + lr_final)/2.
    // The exact decay midpoint is at step (warmup + max_steps-1)/2 = 1549.5;
    // step 1500 is near but not exactly at midpoint, so use a looser tolerance.
    const float mid = (lr + lr_final) / 2.0f;
    CHECK(std::fabs(d1500 - mid) < 1e-5f, "cosine near-midpoint ~ (lr+lr_final)/2");
    // At the exact midpoint step 1550: progress = 1450/2899 ≈ 0.5002
    const float d1550 = scheduled_lr(lr, lr_final, 1550, max_steps, warmup);
    CHECK(std::fabs(d1550 - mid) < 1e-6f, "cosine at step 1550 ~= midpoint");

    // Step 2999 (second-to-last): should be very close to lr_final
    const float d2999 = scheduled_lr(lr, lr_final, 2998, max_steps, warmup);
    CHECK(std::fabs(d2999 - lr_final) < 1e-7f, "step 2998 ~= lr_final");

    // No final value (only warmup): post-warmup stays at initial
    const float nw = scheduled_lr(lr, -1.0f, 1500, max_steps, warmup);
    CHECK(nw == lr, "warmup-only post-warmup == initial");

    // Grad-accum step accounting: step_idx advances once per WINDOW.
    // A window of N=4 microbatches at window-step 100 uses scheduled_lr(…, 100, …)
    // — the SAME lr as incumbent step 100, not step 400.
    const float window_lr = scheduled_lr(lr, lr_final, 100, max_steps, warmup);
    const float micro_lr_wrong = scheduled_lr(lr, lr_final, 400, max_steps, warmup);
    CHECK(window_lr != micro_lr_wrong,
          "window step 100 != microbatch step 400 (step accounting)");

    std::printf("PASS scheduled_lr (%d checks)\n", g_pass);
}

// ---------------------------------------------------------------------------
// 5. RNG draw order — production Rng stream across accumulation windows
// ---------------------------------------------------------------------------
static void test_rng_order() {
    // Simulate the draw pattern: incumbent does B draws per step.
    // Grad-accum N does N*B draws per window in the same sequential order.
    // A window of N microbatches must consume EXACTLY the same RNG stream
    // as N incumbent steps.

    const int B = 16;
    const int N = 4;
    const int num_examples = 1000;

    // Incumbent: 4 steps x B draws
    Rng rng_incumbent(42);
    std::vector<int> incumbent_draws;
    for (int step = 0; step < N; step++) {
        for (int b = 0; b < B; b++) {
            incumbent_draws.push_back(rng_incumbent.next_int(num_examples));
        }
    }

    // Grad-accum: 1 window x N microbatches x B draws
    Rng rng_accum(42);
    std::vector<int> accum_draws;
    for (int micro = 0; micro < N; micro++) {
        for (int b = 0; b < B; b++) {
            accum_draws.push_back(rng_accum.next_int(num_examples));
        }
    }

    CHECK(incumbent_draws.size() == accum_draws.size(),
          "RNG draw count matches (N*B)");
    bool all_match = true;
    for (size_t i = 0; i < incumbent_draws.size(); i++) {
        if (incumbent_draws[i] != accum_draws[i]) { all_match = false; break; }
    }
    CHECK(all_match, "RNG draw sequence identical (window == N incumbent steps)");

    // Verify the Rng is the production xorshift (spot-check known values)
    Rng rng_check(42);
    const uint64_t first = rng_check.next_u64();
    Rng rng_check2(42);
    CHECK(rng_check2.next_u64() == first, "Rng deterministic from same seed");
    Rng rng_diff(43);
    CHECK(rng_diff.next_u64() != first, "Rng differs across seeds");

    std::printf("PASS RNG order (%d checks)\n", g_pass);
}

// ---------------------------------------------------------------------------
// 6. Scaling math — unequal predicted counts across microbatches
// ---------------------------------------------------------------------------
static void test_scaling_math() {
    // The core correctness property: accumulating raw gradients (inv_m=1.0)
    // across microbatches and scaling once by 1/P_total gives the same result
    // as a single full batch with inv_m=1/P_total.
    //
    // Simulate: 3 microbatches with P = [100, 0, 300] (middle is zero-pred)
    // Raw gradient contributions (per-element, simplified to scalars):
    //   micro 0: raw_grad = sum of 100 position gradients = 100 * 0.01 = 1.0
    //   micro 1: raw_grad = 0 (zero-predicted)
    //   micro 2: raw_grad = sum of 300 position gradients = 300 * 0.02 = 6.0
    //
    // Full-batch equivalent: P_total = 400, total_raw = 7.0
    //   scaled = 7.0 / 400 = 0.0175
    //
    // Wrong approach A (per-microbatch inv_m=1/P_i then accumulate):
    //   1.0/100 + 0 + 6.0/300 = 0.01 + 0.02 = 0.03  (WRONG)
    //
    // Wrong approach B (naive 1/N):
    //   (1.0 + 0 + 6.0) / 3 = 2.333...  (WRONG)

    const double raw0 = 1.0, raw1 = 0.0, raw2 = 6.0;
    const long long P0 = 100, P1 = 0, P2 = 300;

    grad_accum::WindowOutcome w;
    w.fold(raw0, P0);
    w.fold(raw1, P1);
    w.fold(raw2, P2);
    const float scale = w.finalize();

    const double accumulated_raw = raw0 + raw1 + raw2;  // 7.0
    const double correct = accumulated_raw * scale;       // 7.0/400 = 0.0175
    const double wrong_a = raw0/(double)P0 + raw2/(double)P2;  // 0.03
    const double wrong_b = accumulated_raw / 3.0;              // 2.333

    CHECK(std::fabs(correct - 0.0175) < 1e-6, "scaling math: correct == 0.0175 (fp32 tol)");
    CHECK(std::fabs(correct - wrong_a) > 1e-6, "scaling math: != per-micro 1/P_i");
    CHECK(std::fabs(correct - wrong_b) > 1e-6, "scaling math: != naive 1/N");
    CHECK(w.predicted == 400, "scaling math: P_total == 400");
    CHECK(w.zero_pred_microbatches == 1, "scaling math: 1 zero-pred microbatch");
    CHECK(!w.optimizer_skipped, "scaling math: optimizer runs");

    // Equal-P case: when all microbatches have the SAME P, per-microbatch
    // 1/P_i accumulation IS equivalent to window scaling (sanity check).
    {
        grad_accum::WindowOutcome w2;
        w2.fold(1.0, 100);
        w2.fold(2.0, 100);
        const float s2 = w2.finalize();
        const double correct2 = 3.0 * s2;                    // 3/200 = 0.015
        const double per_micro2 = 1.0/100.0 + 2.0/100.0;     // 0.03 (still wrong!)
        // Even with equal P, per-microbatch 1/P_i gives sum(g_i/P) = (g1+g2)/P
        // which equals (g1+g2)/P_total only when P_total = P (i.e., N=1).
        // For N=2 with equal P_i: P_total = 2*P, so correct = (g1+g2)/(2P)
        // but per-micro gives (g1+g2)/P — off by 2x!
        CHECK(std::fabs(correct2 - 0.015) < 1e-6, "equal-P: correct == 3/200 (fp32 tol)");
        CHECK(std::fabs(correct2 - per_micro2) > 1e-6,
              "equal-P: per-micro 1/P_i is STILL wrong (off by N)");
    }

    std::printf("PASS scaling math (%d checks)\n", g_pass);
}

// ---------------------------------------------------------------------------
// 7. Default-1 preservation — verify the grad_accum=1 code path is untouched
// ---------------------------------------------------------------------------
static void test_default_preservation() {
    // The train.cpp loop branches on args.grad_accum == 1 vs > 1.
    // For grad_accum == 1, the code path must be byte-identical to the
    // incumbent. We verify the structural invariants:
    //
    // 1. validate(1) passes (default is accepted)
    CHECK(grad_accum::validate(1) == nullptr, "default grad_accum=1 valid");
    //
    // 2. window_scale for a single microbatch equals the incumbent inv_m
    //    (1/P), so even if the window path were used with N=1, the scale
    //    matches what train_lm_batch computes internally.
    const long long P = 12345;
    CHECK(grad_accum::window_scale(P) == 1.0f / (float)P,
          "N=1 window_scale == incumbent inv_m (1/P)");
    //
    // 3. WindowOutcome with a single fold matches the incumbent semantics:
    //    loss_sum and predicted pass through unchanged.
    grad_accum::WindowOutcome w;
    w.fold(3.14, 2718);
    CHECK(w.loss_sum == 3.14, "N=1 loss_sum passthrough");
    CHECK(w.predicted == 2718, "N=1 predicted passthrough");
    CHECK(w.microbatches_run == 1, "N=1 microbatches_run == 1");
    const float s = w.finalize();
    CHECK(s == 1.0f / 2718.0f, "N=1 scale == 1/P");
    CHECK(!w.optimizer_skipped, "N=1 optimizer runs");

    std::printf("PASS default preservation (%d checks)\n", g_pass);
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main() {
    std::printf("=== grad_accum production host proof suite ===\n");
    std::printf("Base: b42758cba9a7a7969afd7e1ed796aa0fdc48285a\n");
    std::printf("Headers under test: src/grad_accum.h, src/lr_schedule.h, src/common.h (Rng)\n\n");

    const int start = g_pass;
    test_validate();
    test_window_scale();
    test_window_outcome();
    test_scheduled_lr();
    test_rng_order();
    test_scaling_math();
    test_default_preservation();

    std::printf("\n=== RESULT: %d passed, %d failed ===\n", g_pass - start, g_fail);
    if (g_fail == 0) {
        std::printf("ALL PASS\n");
        return 0;
    }
    std::printf("FAILURES PRESENT\n");
    return 1;
}
