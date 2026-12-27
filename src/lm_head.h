#pragma once
// lm_head.h — Option A auxiliary LM head math (pod-nl1-lm-design, lead Stage-1
// ruling 2026-12-27; CUDA implementation seat pod-nl1-lm-cuda).
//
// Pinned LM math (design doc docs/research/pod-nl1-lm-design-optionA-stage1-
// 20261227.md section 5, lead ruling R4 APPROVED as pinned). This header is the
// single source of truth for the math that BOTH the host proof suite
// (tools/lm_entry_cpu_test.cpp) and the CUDA kernels (src/model.cu) reproduce:
//
//   - Full-V logits from the final trunk hidden states with the tail
//     off_lm_head[d, V] (row-major W[i*V + v]): logits[v] = sum_i h[i]*W[i*V+v].
//   - Label boundary: within a row of valid length len, position t predicts
//     token t+1 only for t in [0, len-2]; the last valid position and all
//     PAD-right padding positions are never predicted; no label crosses a row
//     boundary; padding-region tokens are never read as labels.
//   - Specials: a pad_id or unk_id label at a predicted position is a data
//     error (fail closed); every other ID (including decision specials and the
//     last vocab ID) is a valid label.
//   - No output-side masking: softmax runs over the full vocab V.
//   - Normalization (token-weighted): numerator = sum of per-position
//     cross-entropy over every predicted position in the batch (fixed-order
//     accumulation); denominator = predicted-position count. Never a mean of
//     per-row/per-batch means. A batch with zero predicted positions is a data
//     error (fail closed).
//   - Gradients (scaled by 1/M, M = predicted count): for each predicted
//     position with hidden h and label y, g_v = softmax(logits)_v - (v==y);
//     dW[i*V+v] += g_v * h[i]; dH[pos*d+i] += sum_v g_v * W[i*V+v].
//
// The per-row primitives below are __host__ __device__ so the CUDA kernels call
// the exact same arithmetic the host proof verifies. The host-only batched
// reference (lm_head::reference) is float, fixed-order, and is proven against
// the double-precision reference (tools/lm_loss_cpu_test.cpp) and central
// finite differences in tools/lm_entry_cpu_test.cpp.
//
// No CUDA includes are required to compile the host path; the device path is
// only compiled under __CUDACC__ (src/model.cu). Default lm_mode=0 is unaffected
// by this header (nothing here runs unless lm_mode==1).

#include <cmath>
#include <cstdint>

#if !defined(__CUDACC__)
#include <stdexcept>
#include <string>
#include <vector>
#endif

#if defined(__CUDACC__)
#define M5_LM_HOST_DEVICE __host__ __device__ __forceinline__
#else
#define M5_LM_HOST_DEVICE inline
#endif

namespace lm_head {

// ---------------------------------------------------------------------------
// Per-row device/host primitives (the exact arithmetic the kernels reproduce).
// ---------------------------------------------------------------------------

// One logit element: logits[v] = sum_i h[i] * W[i*V + v], accumulated over i
// ascending in float. This is the exact per-element arithmetic of logits_row;
// the CUDA kernels compute each element with this same primitive (block-
// parallel over v) so every logit element reproduces the host-proven dot
// product order bit-for-bit (modulo the build's float contraction flags,
// which the predeclared probe tolerance covers).
M5_LM_HOST_DEVICE float logit_one(const float* h, const float* W, int d, int V,
                                   int v) {
    float s = 0.0f;
    for (int i = 0; i < d; i++) s += h[i] * W[(int64_t)i * V + v];
    return s;
}

// Full-V logits for one position: logits[v] = sum_i h[i] * W[i*V + v].
// h: [d]; W: [d*V] row-major (the off_lm_head storage order); out: [V].
M5_LM_HOST_DEVICE void logits_row(const float* h, const float* W, int d, int V,
                                  float* out) {
    for (int v = 0; v < V; v++) out[v] = logit_one(h, W, d, V, v);
}

// Numerically stable full-V log-sum-exp: max + log(sum(exp(logits - max))).
M5_LM_HOST_DEVICE float log_sum_exp(const float* logits, int V) {
    float mx = logits[0];
    for (int v = 1; v < V; v++)
        if (logits[v] > mx) mx = logits[v];
    float sum = 0.0f;
    for (int v = 0; v < V; v++) sum += expf(logits[v] - mx);
    return mx + logf(sum);
}

// Per-position cross-entropy: CE = log_sum_exp(logits) - logits[label].
// Full-V softmax; no output-side masking.
M5_LM_HOST_DEVICE float cross_entropy(const float* logits, int V, int label) {
    return log_sum_exp(logits, V) - logits[label];
}

// Label validity at a predicted position. Returns true when the label may be
// used; false when it is a data error (fail closed by the caller).
//   - out of vocab range [0, V): invalid
//   - pad_id label: invalid (padding is never a label)
//   - unk_id label (when unk_id >= 0): invalid (UNK unreachable by construction;
//     an UNK label indicates a data problem, not a case to silently mask)
//   - every other ID (decision specials, last vocab ID): valid
M5_LM_HOST_DEVICE bool label_valid(int label, int V, int pad_id, int unk_id) {
    if (label < 0 || label >= V) return false;
    if (label == pad_id) return false;
    if (unk_id >= 0 && label == unk_id) return false;
    return true;
}

// Number of predicted positions in one row of valid length len: positions
// t in [0, len-2] predict t+1, so a row contributes max(0, len-1).
M5_LM_HOST_DEVICE int row_predicted_count(int len) {
    return len >= 1 ? (len - 1) : 0;
}

// ---------------------------------------------------------------------------
// Host-only batched float reference (fixed-order accumulation). This is the
// executable spec the CUDA kernels must reproduce; the proof suite compares it
// against the double-precision reference and central finite differences.
// Guarded to host so the device TU never sees std::vector.
// ---------------------------------------------------------------------------
#if !defined(__CUDACC__)

namespace detail {
[[noreturn]] inline void fail(const std::string& msg) {
    throw std::runtime_error("lm_head: " + msg);
}
}  // namespace detail

struct ReferenceResult {
    double loss = 0.0;       // token-weighted: sum(CE) / predicted
    int64_t predicted = 0;   // total predicted positions M
    std::vector<double> dW;  // [d*V] row-major, scaled by 1/M
    std::vector<double> dH;  // [B*T*d], scaled by 1/M
};

// Batched float reference. H: [B*T*d] row-major final trunk hidden states;
// W: [d*V] row-major (off_lm_head order); tokens: [B*T] uint16 PAD-right;
// lens: [B] valid lengths. Computes in float per-row (matching the kernels)
// with the loss/gradient accumulation in double for a stable reference value;
// the per-row CE and softmax gradients use the float primitives above so the
// host proof exercises the exact kernel arithmetic.
inline ReferenceResult reference(const float* H, int B, int T, int d,
                                 const float* W, int V,
                                 const uint16_t* tokens, const int32_t* lens,
                                 int pad_id, int unk_id) {
    if (B <= 0 || T <= 0 || d <= 0 || V <= 0) detail::fail("bad dims");
    ReferenceResult res;
    res.dW.assign((size_t)d * V, 0.0);
    res.dH.assign((size_t)B * T * d, 0.0);
    std::vector<float> logits((size_t)V);
    std::vector<float> probs((size_t)V);
    double numerator = 0.0;
    int64_t count = 0;
    for (int b = 0; b < B; b++) {
        const int len = lens[b];
        if (len < 0 || len > T) detail::fail("valid length out of range");
        for (int t = 0; t < len - 1; t++) {  // label boundary: t < len-1 only
            const int label = (int)tokens[(size_t)b * T + t + 1];
            if (!label_valid(label, V, pad_id, unk_id))
                detail::fail("invalid label at a predicted position (pad/unk/range)");
            const float* h = H + ((size_t)(b * T + t)) * d;
            logits_row(h, W, d, V, logits.data());
            const float lse = log_sum_exp(logits.data(), V);
            const double ce = (double)(lse - logits[label]);
            numerator += ce;
            count++;
            // softmax probs (float, matching the kernels) for the gradient
            for (int v = 0; v < V; v++) probs[v] = expf(logits[v] - lse);
            // Accumulate unnormalized gradient sums; scaled by 1/M once the
            // total predicted count M is known (token-weighted normalization).
            for (int v = 0; v < V; v++) {
                const double g = (double)probs[v] - (v == label ? 1.0 : 0.0);
                if (g == 0.0) continue;
                for (int i = 0; i < d; i++) {
                    res.dW[(size_t)i * V + v] += g * (double)h[i];
                    res.dH[(size_t)(b * T + t) * d + i] +=
                        g * (double)W[(size_t)i * V + v];
                }
            }
        }
    }
    if (count == 0) detail::fail("no predicted positions in batch");
    const double inv_m = 1.0 / (double)count;
    res.loss = numerator * inv_m;
    res.predicted = count;
    for (auto& x : res.dW) x *= inv_m;
    for (auto& x : res.dH) x *= inv_m;
    return res;
}

// Value-only convenience wrapper.
inline double reference_value(const float* H, int B, int T, int d,
                              const float* W, int V, const uint16_t* tokens,
                              const int32_t* lens, int pad_id, int unk_id) {
    return reference(H, B, T, d, W, V, tokens, lens, pad_id, unk_id).loss;
}

// ---------------------------------------------------------------------------
// Host simulations of the device fixed-order reductions (pod-nl1-lm-device).
// The CUDA kernels reduce with deterministic fixed orders (no atomicAdd);
// these host functions replicate those exact orders in float so the proof
// suite can pin (a) determinism, (b) the order itself, and (c) the
// predeclared probe tolerance vs the double-precision reference. They are
// host-only (guarded) and are NOT called by the device kernels.
// ---------------------------------------------------------------------------
namespace host_sim {

// Replicates lm_loss_reduce_kernel (src/model.cu): one 256-thread block over
// P per-position CE values; each thread accumulates its strided subset in
// ascending index order, then a pairwise tree reduce over the 256 slots
// (stride 128, 64, ..., 1). Bit-exact replication of the device order when
// the device block dim is 256.
inline float tree_reduce_sum_256(const float* vals, int n) {
    float partial[256];
    for (int t = 0; t < 256; t++) {
        float acc = 0.0f;
        for (int i = t; i < n; i += 256) acc += vals[i];
        partial[t] = acc;
    }
    for (int stride = 128; stride > 0; stride >>= 1)
        for (int t = 0; t < stride; t++) partial[t] += partial[t + stride];
    return partial[0];
}

// Replicates the per-element dW_lm accumulation order of
// lm_dw_chunk_kernel: for one (i, v) element, positions are accumulated in
// ascending global position index (chunk-sequential launches preserve the
// global ascending order), each contribution g_p[v] * h_p[i] added in float
// to the running element value. g_rows[p*V+v] holds the scaled gradient
// g_p[v]; H[p*d+i] the hidden row of predicted position p.
inline float dw_element_accum_sim(const float* g_rows, const float* H,
                                  int P, int d, int V, int i, int v,
                                  float initial) {
    float acc = initial;
    for (int p = 0; p < P; p++)
        acc += g_rows[(size_t)p * V + v] * H[(size_t)p * d + i];
    return acc;
}

// Replicates the per-element dH accumulation order of
// lm_backward_chunk_kernel: for one hidden element i of predicted position
// p, the gradient sums g_p[v] * W[i*V+v] over v ascending in float.
inline float dh_element_accum_sim(const float* g_row, const float* W,
                                  int V, int i) {
    float acc = 0.0f;
    for (int v = 0; v < V; v++) acc += g_row[v] * W[(size_t)i * V + v];
    return acc;
}

}  // namespace host_sim

#endif  // !defined(__CUDACC__)

}  // namespace lm_head

#undef M5_LM_HOST_DEVICE
