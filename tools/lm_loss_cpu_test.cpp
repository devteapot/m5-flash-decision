// Hermetic CPU reference for the Option A auxiliary LM loss (pod-nl1-lm-design,
// lead Stage-1 ruling 2026-12-27; design+host proofs only). Proves the pinned
// loss/gradient MATH that a future CUDA kernel must reproduce; no CUDA
// compiler, GPU, provider, pool, or dataset is used.
//
// Pinned policies (design doc docs/research/pod-nl1-lm-design-optionA.md):
//   - Label boundary: within each row of valid length len, position t predicts
//     token t+1 for t in [0, len-2]; the last valid position and all padding
//     positions are never predicted, and no label ever crosses a row boundary.
//   - Specials: a pad_id or unk_id label at a predicted position is a data
//     error (fail closed, throws); padding-region tokens are never read as
//     labels; other IDs (including decision specials) are valid labels.
//   - No output-side masking: softmax runs over the full vocab V.
//   - Normalization: token-weighted — numerator is the sum of per-position
//     cross-entropy over every predicted position in the batch, denominator is
//     the predicted-position count; never a mean of per-row means. A batch
//     with zero predicted positions is a data error (throws).
//
// The reference computes in double; gradients are analytic and verified
// against central finite differences.
//
// Build: g++ -std=c++17 -O1 -Wall -Wextra -Werror -I.
//          tools/lm_loss_cpu_test.cpp -o /tmp/lm_loss_cpu_test
// Run:   /tmp/lm_loss_cpu_test

#include "src/common.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

static int checks = 0;

static void check(bool condition, const std::string& message) {
    checks++;
    if (!condition) {
        std::cerr << "CHECK FAILED: " << message << "\n";
        std::exit(1);
    }
}

static bool throws(std::function<void()> fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

namespace lm_ref {

[[noreturn]] inline void fail(const std::string& msg) {
    throw std::runtime_error("lm_ref: " + msg);
}

struct Result {
    double loss = 0.0;
    int64_t predicted = 0;
    std::vector<double> dW;  // [d * V]
    std::vector<double> dH;  // [B * T * d]
};

// Batched reference. H: [B*T*d] row-major hidden states; W: [d*V] row-major
// (W[i*V + v], exactly the off_lm_head storage order); tokens: [B*T] uint16
// PAD-right; lens: [B] valid lengths.
inline Result loss(const std::vector<double>& H, int B, int T, int d,
                   const std::vector<double>& W, int V,
                   const std::vector<uint16_t>& tokens,
                   const std::vector<int>& lens, int pad_id, int unk_id) {
    if (B <= 0 || T <= 0 || d <= 0 || V <= 0) fail("bad dims");
    if ((int)H.size() != B * T * d || (int)W.size() != d * V ||
        (int)tokens.size() != B * T || (int)lens.size() != B)
        fail("input size mismatch");
    Result res;
    res.dW.assign((size_t)d * V, 0.0);
    res.dH.assign(H.size(), 0.0);
    double numerator = 0.0;
    int64_t count = 0;
    std::vector<double> logits((size_t)V);
    std::vector<double> probs((size_t)V);
    for (int b = 0; b < B; b++) {
        const int len = lens[b];
        if (len < 0 || len > T) fail("valid length out of range");
        for (int t = 0; t < len - 1; t++) {  // label boundary: t < len-1 only
            const int label = tokens[b * T + t + 1];
            if (label < 0 || label >= V) fail("label id out of vocab range");
            if (label == pad_id) fail("pad_id label at a predicted position");
            if (unk_id >= 0 && label == unk_id)
                fail("unk_id label at a predicted position");
            const double* h = &H[(size_t)(b * T + t) * d];
            // logits[v] = sum_i h[i] * W[i*V + v]  (full-V softmax: no
            // output-side masking)
            double max_logit = -INFINITY;
            for (int v = 0; v < V; v++) {
                double s = 0.0;
                for (int i = 0; i < d; i++) s += h[i] * W[(size_t)i * V + v];
                logits[v] = s;
                if (s > max_logit) max_logit = s;
            }
            double lse = 0.0;
            for (int v = 0; v < V; v++) lse += std::exp(logits[v] - max_logit);
            lse = max_logit + std::log(lse);
            const double ce = lse - logits[label];
            numerator += ce;
            count++;
            // softmax probs for the gradient
            for (int v = 0; v < V; v++) probs[v] = std::exp(logits[v] - lse);
            // Accumulate unnormalized gradient sums; scaled by 1/M once the
            // total predicted count M is known (token-weighted normalization).
            for (int v = 0; v < V; v++) {
                const double g = probs[v] - (v == label ? 1.0 : 0.0);
                for (int i = 0; i < d; i++) {
                    res.dW[(size_t)i * V + v] += g * h[i];
                    res.dH[(size_t)(b * T + t) * d + i] += g * W[(size_t)i * V + v];
                }
            }
        }
    }
    if (count == 0) fail("no predicted positions in batch");
    const double inv_m = 1.0 / (double)count;
    res.loss = numerator * inv_m;
    res.predicted = count;
    for (auto& x : res.dW) x *= inv_m;
    for (auto& x : res.dH) x *= inv_m;
    return res;
}

inline double value(const std::vector<double>& H, int B, int T, int d,
                    const std::vector<double>& W, int V,
                    const std::vector<uint16_t>& tokens,
                    const std::vector<int>& lens, int pad_id, int unk_id) {
    return loss(H, B, T, d, W, V, tokens, lens, pad_id, unk_id).loss;
}

}  // namespace lm_ref

// Central finite-difference check of every dW and dH entry.
static void fd_check(const std::vector<double>& H, int B, int T, int d,
                     const std::vector<double>& W, int V,
                     const std::vector<uint16_t>& tokens,
                     const std::vector<int>& lens, int pad_id, int unk_id,
                     const std::string& tag) {
    const lm_ref::Result ref =
        lm_ref::loss(H, B, T, d, W, V, tokens, lens, pad_id, unk_id);
    const double eps = 1e-6;
    const double tol = 1e-5;
    auto rel_err = [](double a, double b) {
        return std::fabs(a - b) / std::max(1.0, std::max(std::fabs(a), std::fabs(b)));
    };
    // dW
    for (size_t idx = 0; idx < W.size(); idx++) {
        std::vector<double> wp = W, wm = W;
        wp[idx] += eps;
        wm[idx] -= eps;
        const double fp = lm_ref::value(H, B, T, d, wp, V, tokens, lens, pad_id, unk_id);
        const double fm = lm_ref::value(H, B, T, d, wm, V, tokens, lens, pad_id, unk_id);
        const double fd = (fp - fm) / (2.0 * eps);
        check(rel_err(fd, ref.dW[idx]) < tol,
              tag + ": dW[" + std::to_string(idx) + "] fd=" + std::to_string(fd) +
                  " analytic=" + std::to_string(ref.dW[idx]));
    }
    // dH
    for (size_t idx = 0; idx < H.size(); idx++) {
        std::vector<double> hp = H, hm = H;
        hp[idx] += eps;
        hm[idx] -= eps;
        const double fp = lm_ref::value(hp, B, T, d, W, V, tokens, lens, pad_id, unk_id);
        const double fm = lm_ref::value(hm, B, T, d, W, V, tokens, lens, pad_id, unk_id);
        const double fd = (fp - fm) / (2.0 * eps);
        check(rel_err(fd, ref.dH[idx]) < tol,
              tag + ": dH[" + std::to_string(idx) + "] fd=" + std::to_string(fd) +
                  " analytic=" + std::to_string(ref.dH[idx]));
    }
}

static void fill_random(std::vector<double>& x, uint64_t seed) {
    Rng rng(seed);
    for (auto& v : x) v = (double)rng.next_normal();
}

int main() {
    const int pad_id = 0, unk_id = 1, sep_id = 3;

    // [1] FD gradient check, full-length rows.
    {
        const int B = 2, T = 6, d = 8, V = 16;
        std::vector<double> H((size_t)B * T * d), W((size_t)d * V);
        fill_random(H, 7);
        fill_random(W, 8);
        std::vector<uint16_t> tokens((size_t)B * T);
        Rng rng(9);
        for (auto& t : tokens) t = (uint16_t)(2 + rng.next_int(V - 2));
        std::vector<int> lens = {T, T};
        fd_check(H, B, T, d, W, V, tokens, lens, pad_id, unk_id, "fd-full");
        const lm_ref::Result ref =
            lm_ref::loss(H, B, T, d, W, V, tokens, lens, pad_id, unk_id);
        check(ref.predicted == (int64_t)B * (T - 1), "fd-full predicted count");
    }

    // [2] FD gradient check with PAD-right padding (masked positions).
    {
        const int B = 2, T = 6, d = 8, V = 16;
        std::vector<double> H((size_t)B * T * d), W((size_t)d * V);
        fill_random(H, 11);
        fill_random(W, 12);
        std::vector<uint16_t> tokens((size_t)B * T, (uint16_t)pad_id);
        Rng rng(13);
        const int lens_arr[2] = {4, T};
        for (int b = 0; b < B; b++)
            for (int t = 0; t < lens_arr[b]; t++)
                tokens[b * T + t] = (uint16_t)(2 + rng.next_int(V - 2));
        std::vector<int> lens = {4, T};
        fd_check(H, B, T, d, W, V, tokens, lens, pad_id, unk_id, "fd-padded");
        const lm_ref::Result ref =
            lm_ref::loss(H, B, T, d, W, V, tokens, lens, pad_id, unk_id);
        check(ref.predicted == 3 + (T - 1), "fd-padded predicted count");
        // Padding tokens are never read as labels: changing them cannot
        // change the loss.
        std::vector<uint16_t> tokens2 = tokens;
        tokens2[4] = 5;  // padding region of row 0 (len=4)
        tokens2[5] = 7;
        const double l1 = lm_ref::value(H, B, T, d, W, V, tokens, lens, pad_id, unk_id);
        const double l2 = lm_ref::value(H, B, T, d, W, V, tokens2, lens, pad_id, unk_id);
        check(l1 == l2, "padding-region tokens never read as labels");
    }

    // [3] normalization: token-weighted, never mean-of-row-means.
    {
        const int B = 2, T = 4, d = 2, V = 8;
        std::vector<double> H((size_t)B * T * d), W((size_t)d * V);
        fill_random(H, 21);
        fill_random(W, 22);
        std::vector<uint16_t> tokens = {2, 3, 4, 5, 6, 7, 0, 0};
        std::vector<int> lens = {4, 2};  // row0: 3 predicted; row1: 1 predicted
        const double batch = lm_ref::value(H, B, T, d, W, V, tokens, lens, pad_id, unk_id);
        // Per-row means via single-row batches.
        std::vector<double> H0(H.begin(), H.begin() + T * d);
        std::vector<double> H1(H.begin() + T * d, H.end());
        std::vector<uint16_t> tok0(tokens.begin(), tokens.begin() + T);
        std::vector<uint16_t> tok1(tokens.begin() + T, tokens.end());
        const double r0 = lm_ref::value(H0, 1, T, d, W, V, tok0, {4}, pad_id, unk_id);
        const double r1 = lm_ref::value(H1, 1, T, d, W, V, tok1, {2}, pad_id, unk_id);
        const double weighted = (3.0 * r0 + 1.0 * r1) / 4.0;
        const double mean_of_means = (r0 + r1) / 2.0;
        check(std::fabs(batch - weighted) < 1e-12,
              "token-weighted normalization matches hand computation");
        check(std::fabs(weighted - mean_of_means) > 1e-9,
              "test case distinguishes token-weighted from mean-of-means");
        check(std::fabs(batch - mean_of_means) > 1e-9,
              "batch loss is NOT the mean of row means");
    }

    // [4] label boundary: a len=1 row contributes nothing; an all-len-1 batch
    // is a data error.
    {
        const int T = 4, d = 2, V = 8;
        std::vector<double> H((size_t)2 * T * d), W((size_t)d * V);
        fill_random(H, 31);
        fill_random(W, 32);
        std::vector<uint16_t> tokens = {2, 3, 4, 5, 6, 7, 2, 3};
        const double with_len1 =
            lm_ref::value(H, 2, T, d, W, V, tokens, {1, 4}, pad_id, unk_id);
        std::vector<double> H1(H.begin() + T * d, H.end());
        std::vector<uint16_t> tok1(tokens.begin() + T, tokens.end());
        const double only_row1 =
            lm_ref::value(H1, 1, T, d, W, V, tok1, {4}, pad_id, unk_id);
        check(with_len1 == only_row1, "len=1 row contributes zero predicted positions");
        check(throws([&] {
                  lm_ref::value(H, 2, T, d, W, V, tokens, {1, 1}, pad_id, unk_id);
              }),
              "batch with zero predicted positions must throw");
    }

    // [5] specials policy.
    {
        const int B = 1, T = 4, d = 2, V = 8;
        std::vector<double> H((size_t)B * T * d), W((size_t)d * V);
        fill_random(H, 41);
        fill_random(W, 42);
        std::vector<int> lens = {T};
        // pad_id label at a predicted position -> data error
        std::vector<uint16_t> tok_pad = {2, 3, pad_id, 5};
        check(throws([&] {
                  lm_ref::value(H, B, T, d, W, V, tok_pad, lens, pad_id, unk_id);
              }),
              "pad_id label at predicted position must throw");
        // unk_id label at a predicted position -> data error
        std::vector<uint16_t> tok_unk = {2, 3, unk_id, 5};
        check(throws([&] {
                  lm_ref::value(H, B, T, d, W, V, tok_unk, lens, pad_id, unk_id);
              }),
              "unk_id label at predicted position must throw");
        // other specials (e.g. sep_id) are valid labels (no label-side masking)
        std::vector<uint16_t> tok_sep = {2, 3, sep_id, 5};
        check(!throws([&] {
                  lm_ref::value(H, B, T, d, W, V, tok_sep, lens, pad_id, unk_id);
              }),
              "non-pad/unk special labels are accepted");
        // last vocab ID is a valid label (full-V softmax, no output masking)
        std::vector<uint16_t> tok_last = {2, 3, (uint16_t)(V - 1), 5};
        check(!throws([&] {
                  lm_ref::value(H, B, T, d, W, V, tok_last, lens, pad_id, unk_id);
              }),
              "last vocab id label accepted (no output-side masking)");
    }

    // [6] no output-side masking + normalization pin: with W == 0 every
    // position CE is exactly log(V), so the token-weighted loss is log(V).
    {
        const int B = 2, T = 5, d = 3, V = 16;
        std::vector<double> H((size_t)B * T * d), W((size_t)d * V, 0.0);
        fill_random(H, 51);
        std::vector<uint16_t> tokens = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        std::vector<int> lens = {5, 3};
        const double l = lm_ref::value(H, B, T, d, W, V, tokens, lens, pad_id, unk_id);
        check(std::fabs(l - std::log((double)V)) < 1e-12,
              "W=0 loss == log(V) (full-V softmax, token-weighted)");
    }

    std::cout << "LM_LOSS_CPU_TEST_OK checks=" << checks << "\n";
    return 0;
}
