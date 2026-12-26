#pragma once
// temperature.h — global inference temperature scaling for the option readout
// (pod-calib-ts wave v1).
//
// p'_k = softmax(log(p_k) / T)_k over the valid option positions k < K,
// computed in double precision with a max-logit shift for stability.
// Equivalent to p_k^(1/T) normalized: T > 1 flattens the distribution,
// 0 < T < 1 sharpens it. Argmax is invariant for any finite T > 0.
//
// Contract:
//  - T must be finite and > 0. This is enforced at the argument layer
//    (infer.cpp exits 2 on invalid --temperature); invalid T is a fail-safe
//    no-op here so a caller bug can never corrupt emitted probabilities.
//  - T == 1.0 exactly returns without touching the buffer, so the default
//    inference path stays bit-identical.
//  - Only the first K entries are transformed. eval_probs guarantees entries
//    k >= K are exactly 0 and each row sums to 1 over k < K (src/model.h).

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

inline void apply_temperature(float* probs, int K, double temperature) {
    if (temperature == 1.0) return;  // default: bit-identical, no transform
    if (!(temperature > 0.0) || !std::isfinite(temperature))
        return;  // fail-safe no-op on invalid T (argument layer rejects it)
    if (K <= 0 || probs == nullptr) return;

    const double inv_t = 1.0 / temperature;
    std::vector<double> weights((size_t)K);
    double max_logit = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < K; k++) {
        const double p = (double)probs[k];
        const double logit = p > 0.0 ? std::log(p)
                                     : -std::numeric_limits<double>::infinity();
        weights[(size_t)k] = logit;
        if (logit > max_logit) max_logit = logit;
    }
    if (!std::isfinite(max_logit)) return;  // degenerate all-zero row; unchanged
    double z = 0.0;
    for (int k = 0; k < K; k++) {
        const double logit = weights[(size_t)k];
        weights[(size_t)k] =
            std::isfinite(logit) ? std::exp((logit - max_logit) * inv_t) : 0.0;
        z += weights[(size_t)k];
    }
    if (!(z > 0.0) || !std::isfinite(z)) return;  // fail-safe; unchanged
    for (int k = 0; k < K; k++) probs[k] = (float)(weights[(size_t)k] / z);
}

// Emission order for option probabilities: option-index order when `indexed`
// is set (non-OD fit arms, full precision), otherwise the official stable
// descending-by-probability order. The descending branch is the same
// std::stable_sort + comparator as the original infer.cpp inline sort, so
// the default official emission is unchanged.
inline std::vector<int> prob_emission_order(const float* probs, int K,
                                             bool indexed) {
    std::vector<int> order((size_t)K);
    for (int k = 0; k < K; k++) order[(size_t)k] = k;
    if (!indexed) {
        std::stable_sort(order.begin(), order.end(),
                         [&](int a, int b) { return probs[a] > probs[b]; });
    }
    return order;
}
