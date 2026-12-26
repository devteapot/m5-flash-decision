// temperature_cpu_test.cpp — hermetic CPU gate for the global inference
// temperature (pod-calib-ts wave v1, src/temperature.h). No CUDA compiler or
// device is used; build with a host compiler only, for example:
//   g++ -std=c++17 -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -I. tools/temperature_cpu_test.cpp -o /tmp/temperature_cpu_test
//
// Covers:
//   1. Default identity: T == 1.0 leaves the probability buffer bit-identical
//      (memcmp) across representative rows, including K=1, ties, interior
//      zeros, and k >= K zero padding.
//   2. Known-answer scaling: tempered rows match an independent long-double
//      p_k^(1/T) normalization for T below and above 1; rows still sum to 1;
//      argmax is invariant; T > 1 flattens (max prob strictly decreases unless
//      already uniform) and 0 < T < 1 sharpens.
//   3. Invalid T fail-safe: 0, negative, inf, -inf, nan leave the buffer
//      bit-identical (the argument layer rejects these with exit 2; this is
//      defense in depth so a caller bug can never corrupt probabilities).
//   4. Degenerate rows: K=0, all-zero rows, and rows with interior zeros are
//      handled without UB; interior zeros stay zero and the row renormalizes.
//   5. Output ordering: prob_emission_order indexed mode returns option-index
//      order; default mode is differential-tested against a verbatim copy of
//      the original infer.cpp inline stable_sort algorithm (pre-refactor) on
//      deterministic pseudo-random rows with forced ties, and satisfies the
//      descending + stable-tie properties.

#include "src/temperature.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) throw std::runtime_error("CHECK FAILED: " + message);
}

// Verbatim copy of the ORIGINAL infer.cpp inline emission sort (pre-refactor)
// used as the differential reference for prob_emission_order's default branch.
static std::vector<int> reference_original_order(const float* p, int K) {
    std::vector<int> order((size_t)K);
    for (int k = 0; k < K; k++) order[(size_t)k] = k;
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return p[a] > p[b]; });
    return order;
}

// Independent known-answer reference: p_k^(1/T) normalized, in long double.
static std::vector<long double> reference_temper(const std::vector<float>& p,
                                                 int K, long double T) {
    std::vector<long double> w((size_t)K);
    long double z = 0.0L;
    for (int k = 0; k < K; k++) {
        w[(size_t)k] = p[(size_t)k] > 0.0f
                           ? std::pow((long double)p[(size_t)k], 1.0L / T)
                           : 0.0L;
        z += w[(size_t)k];
    }
    for (int k = 0; k < K; k++) w[(size_t)k] /= z;
    return w;
}

static uint64_t lcg_state = 0x9E3779B97F4A7C15ULL;
static uint32_t lcg_next() {
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t)(lcg_state >> 33);
}

static std::vector<float> random_row(int K, int k_max, bool force_ties) {
    std::vector<float> row((size_t)k_max, 0.0f);
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        float v = 0.05f + (float)(lcg_next() % 1000) / 1000.0f;
        if (force_ties && k >= 2) v = row[(size_t)(k - 2)];  // force exact ties
        row[(size_t)k] = v;
        sum += v;
    }
    for (int k = 0; k < K; k++) row[(size_t)k] /= sum;
    return row;  // entries k >= K stay exactly 0, like eval_probs
}

static void test_default_identity() {
    const int k_max = 8;
    // Rows are k_max-wide with exactly K leading entries and exact zero
    // padding beyond K, matching the eval_probs output contract.
    std::vector<std::pair<std::vector<float>, int>> rows = {
        {{1.0f, 0, 0, 0, 0, 0, 0, 0}, 1},
        {{0.5f, 0.5f, 0, 0, 0, 0, 0, 0}, 2},
        {{0.7f, 0.0f, 0.3f, 0, 0, 0, 0, 0}, 3},
        {{0.25f, 0.25f, 0.25f, 0.25f, 0, 0, 0, 0}, 4},
        {{0.97f, 0.01f, 0.01f, 0.005f, 0.005f, 0, 0, 0}, 5},
    };
    for (int trial = 0; trial < 200; trial++) {
        const int K = 1 + (int)(lcg_next() % k_max);
        rows.push_back({random_row(K, k_max, trial % 3 == 0), K});
    }
    for (size_t r = 0; r < rows.size(); r++) {
        std::vector<float> buf = rows[r].first;
        std::vector<float> before = buf;
        apply_temperature(buf.data(), rows[r].second, 1.0);
        check(std::memcmp(buf.data(), before.data(),
                          before.size() * sizeof(float)) == 0,
              "T=1.0 must be bit-identical (row " + std::to_string(r) + ")");
    }
    // Explicit padding check: entries k >= K are untouched for any T.
    std::vector<float> padded = {0.6f, 0.4f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> before = padded;
    apply_temperature(padded.data(), 2, 2.0);
    for (int k = 2; k < 8; k++)
        check(padded[(size_t)k] == before[(size_t)k],
              "entries k >= K must stay exactly 0");
}

static void test_known_answer_scaling() {
    const double temps[] = {4.0, 2.0, 1.5, 0.75, 0.5, 0.25};
    const int k_max = 8;
    for (int trial = 0; trial < 300; trial++) {
        const int K = 1 + (int)(lcg_next() % k_max);
        std::vector<float> row = random_row(K, k_max, trial % 4 == 0);
        std::vector<float> base(row.begin(), row.begin() + K);
        int argmax_base = 0;
        for (int k = 1; k < K; k++)
            if (base[(size_t)k] > base[(size_t)argmax_base]) argmax_base = k;
        for (double T : temps) {
            std::vector<float> buf = base;
            apply_temperature(buf.data(), K, T);
            std::vector<long double> expected =
                reference_temper(base, K, (long double)T);
            long double sum = 0.0L;
            int argmax_new = 0;
            for (int k = 0; k < K; k++) {
                const long double got = (long double)buf[(size_t)k];
                const long double want = expected[(size_t)k];
                const long double denom =
                    want > 1e-12L ? want : 1e-12L;
                check(std::fabs(got - want) / (double)denom < 5e-6,
                      "known-answer mismatch T=" + std::to_string(T) +
                          " k=" + std::to_string(k));
                sum += got;
                if (got > (long double)buf[(size_t)argmax_new]) argmax_new = k;
            }
            check(std::fabs((double)sum - 1.0) < 2e-6,
                  "tempered row must sum to 1");
            check(argmax_new == argmax_base,
                  "argmax must be invariant under T > 0");
        }
    }
    // Direction anchors on clearly non-uniform rows: T > 1 flattens (max prob
    // strictly decreases), 0 < T < 1 sharpens (max prob strictly increases).
    const std::vector<float> peaked = {0.97f, 0.01f, 0.01f, 0.005f, 0.005f};
    const std::vector<float> flat = {0.4f, 0.3f, 0.2f, 0.1f};
    for (const std::vector<float>* row : {&peaked, &flat}) {
        const int K = (int)row->size();
        float max_base = 0.0f;
        for (float v : *row) if (v > max_base) max_base = v;
        for (double T : {4.0, 2.0, 1.5}) {
            std::vector<float> buf = *row;
            apply_temperature(buf.data(), K, T);
            float max_new = 0.0f;
            for (float v : buf) if (v > max_new) max_new = v;
            check(max_new < max_base, "T > 1 must strictly flatten the max prob");
        }
        for (double T : {0.75, 0.5, 0.25}) {
            std::vector<float> buf = *row;
            apply_temperature(buf.data(), K, T);
            float max_new = 0.0f;
            for (float v : buf) if (v > max_new) max_new = v;
            check(max_new > max_base, "T < 1 must strictly sharpen the max prob");
        }
    }
    // Hand-computed anchor: p = [0.5, 0.25, 0.25], T = 2.
    // p^(1/2) = [0.7071..., 0.5, 0.5]; z = 1.7071...;
    // expected = [0.41421..., 0.29289..., 0.29289...].
    std::vector<float> anchor = {0.5f, 0.25f, 0.25f};
    apply_temperature(anchor.data(), 3, 2.0);
    check(std::fabs(anchor[0] - 0.41421356f) < 1e-6f, "anchor T=2 p0");
    check(std::fabs(anchor[1] - 0.29289322f) < 1e-6f, "anchor T=2 p1");
    check(std::fabs(anchor[2] - 0.29289322f) < 1e-6f, "anchor T=2 p2");
}

static void test_invalid_t_fail_safe() {
    const double bad[] = {0.0, -0.0, -1.0, -2.5,
                          std::numeric_limits<double>::infinity(),
                          -std::numeric_limits<double>::infinity(),
                          std::numeric_limits<double>::quiet_NaN()};
    for (double T : bad) {
        std::vector<float> buf = {0.5f, 0.3f, 0.2f, 0.0f, 0.0f};
        std::vector<float> before = buf;
        apply_temperature(buf.data(), 3, T);
        check(std::memcmp(buf.data(), before.data(),
                          before.size() * sizeof(float)) == 0,
              "invalid T must be a fail-safe no-op");
    }
}

static void test_degenerate_rows() {
    // K = 0: no-op, no UB.
    std::vector<float> buf = {0.5f, 0.5f};
    std::vector<float> before = buf;
    apply_temperature(buf.data(), 0, 2.0);
    check(std::memcmp(buf.data(), before.data(), sizeof(float) * 2) == 0,
          "K=0 must be a no-op");
    // All-zero row: no finite max logit; leave unchanged.
    std::vector<float> zeros = {0.0f, 0.0f, 0.0f};
    before = zeros;
    apply_temperature(zeros.data(), 3, 2.0);
    check(std::memcmp(zeros.data(), before.data(), sizeof(float) * 3) == 0,
          "all-zero row must be left unchanged");
    // Interior zeros stay zero; the rest renormalizes to sum 1.
    std::vector<float> interior = {0.7f, 0.0f, 0.3f};
    apply_temperature(interior.data(), 3, 2.0);
    check(interior[1] == 0.0f, "interior zero must stay zero");
    check(std::fabs(interior[0] + interior[2] - 1.0f) < 2e-6f,
          "interior-zero row must renormalize to 1");
    check(interior[0] > interior[2], "order preserved for interior-zero row");
}

static void test_output_ordering() {
    const int k_max = 8;
    // Indexed mode: option-index order.
    for (int trial = 0; trial < 100; trial++) {
        const int K = 1 + (int)(lcg_next() % k_max);
        std::vector<float> row = random_row(K, k_max, trial % 2 == 0);
        std::vector<int> order = prob_emission_order(row.data(), K, true);
        check((int)order.size() == K, "indexed order size");
        for (int k = 0; k < K; k++)
            check(order[(size_t)k] == k, "indexed order must be 0..K-1");
    }
    // Default mode: differential vs the verbatim original inline algorithm,
    // plus descending + stable-tie properties.
    for (int trial = 0; trial < 500; trial++) {
        const int K = 1 + (int)(lcg_next() % k_max);
        std::vector<float> row = random_row(K, k_max, trial % 2 == 0);
        std::vector<int> got = prob_emission_order(row.data(), K, false);
        std::vector<int> want = reference_original_order(row.data(), K);
        check(got == want,
              "default order must match the original inline sort exactly");
        for (int i = 1; i < K; i++)
            check(row[(size_t)got[(size_t)i]] <=
                      row[(size_t)got[(size_t)(i - 1)]],
                  "default order must be descending by probability");
        for (int i = 1; i < K; i++) {
            if (row[(size_t)got[(size_t)i]] == row[(size_t)got[(size_t)(i - 1)]])
                check(got[(size_t)i] > got[(size_t)(i - 1)],
                      "ties must keep ascending option index (stable)");
        }
    }
    // Ordering is computed on the post-temperature probabilities: tempering
    // is strictly monotonic for T > 0, so the default sorted order of a
    // tempered row equals the sorted order of the base row (no ties introduced
    // beyond fp rounding); argmax position is unchanged.
    std::vector<float> row = {0.5f, 0.3f, 0.15f, 0.05f};
    std::vector<float> tempered = row;
    apply_temperature(tempered.data(), 4, 0.5);
    std::vector<int> order_base = prob_emission_order(row.data(), 4, false);
    std::vector<int> order_tempered =
        prob_emission_order(tempered.data(), 4, false);
    check(order_base == order_tempered,
          "monotonic tempering must not change the sorted emission order");
}

int main() {
    try {
        test_default_identity();
        test_known_answer_scaling();
        test_invalid_t_fail_safe();
        test_degenerate_rows();
        test_output_ordering();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    std::printf("ALL CHECKS PASSED (%d checks)\n", checks);
    return 0;
}
