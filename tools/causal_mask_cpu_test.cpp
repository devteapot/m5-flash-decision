// causal_mask_cpu_test.cpp — hermetic host proof suite for the Workstream A
// LM-only causal attention mask (seat pod-nl1-causal-fix; lead remediation
// plan private/lead-nl1-remediation-v1/PLAN.md; hold ruling
// private/lead-nl1-objective-audit-v1/HOLD-RULING.md).
//
// Base under repair: 0932206eb8e0ae6aa24674b9c5761d0e634cadc5, audited
// src/model.cu SHA256 c533ae1b8c5cca31e5e37099f14350b517dcbff07171924c7c0f79fd19c35041
// (lead control future-leak-control.txt SHA256
// fdc218140893c44c8b57109c9e3cbd4ee26df22d13dd1d21d66ad4035774485d:
// full and sliding128 query0 future mass 0.75, verdict LEAK_PROVEN).
//
// Everything here runs on the host against the ONE shared mask definition
// src/causal_mask.h (the same header src/model.cu's attn_scores_kernel uses
// in forward AND backward recomputation). No CUDA compiler, GPU, provider,
// pool, dataset, checkpoint, or OD data is used.
//
// Proven here:
//   A. Default-off byte identity: the shared mask with causal=0 is
//      EXHAUSTIVELY equivalent to the verbatim incumbent base-HEAD predicate
//      (padding + |t1-t2|<=window only), and full simulated
//      scores/probs/out arrays are bit-identical between the two.
//   B. Causal spec: with causal=1 the mask equals the required rule
//      (full t2<=t1; sliding t2<=t1 && t1-t2<=window; padding unchanged),
//      exhaustively, and no visible pair ever has t2>t1.
//   C. Future-perturbation invariance (forward): host simulations that
//      mirror the exact attn_scores_kernel / softmax_forward_kernel /
//      attn_out_kernel per-element arithmetic prove that perturbing q/k/v at
//      any t>pos leaves out[pos] BIT-IDENTICAL, for full and sliding
//      windows, every predicted (next-label) position, padding rows, and
//      len<2 rows — in both the eval configuration (forward only) and the
//      train configuration (forward + backward below).
//   D. Control has teeth / current code fails: the SAME invariance proof
//      with causal=0 (incumbent behavior) DOES detect changes, and the
//      lead's exact control case (T=4, len=4, q=k=1, v[t]=t, dh=1) reproduced
//      through the simulated kernel arithmetic yields the pinned LEAK_PROVEN
//      numbers (future mass 0.75, next-label probability 0.25, value output
//      1.5) for full and sliding128 with the incumbent mask, and future mass
//      0 with the fixed causal mask.
//   E. Backward future-invariance (train): host simulations mirroring
//      attn_dprobs_kernel / softmax_backward_kernel / attn_dv_kernel /
//      attn_dk_kernel / attn_dq_kernel prove the gradient of a loss term at
//      pos w.r.t. any input at t>pos is EXACTLY 0 with causal=1 (and nonzero
//      somewhere with causal=0 — teeth), and padding-position gradients are
//      exactly 0 in both modes.
//   F. SSM audit (executable): host simulations mirroring ssm_scan_kernel /
//      ssm_scan_backward_kernel prove the Gem-4 scan path is already causal
//      (y[t] invariant to inputs at t'>t; loss-at-pos gradients at t>pos
//      exactly 0) with padding rows zeroed — no code change needed there.
//   G. len<2 / zero-predicted: len=0 and len=1 rows expose no future path and
//      contribute zero predicted positions (lm_head::row_predicted_count).
//
// Build (from repo root): see tools/test_causal_mask.py, which compiles this
// file with g++ and clang++ (plain and ASan+UBSan) and runs each build.
//   g++ -std=c++17 -O1 -Wall -Wextra -Werror -I. tools/causal_mask_cpu_test.cpp
// Run: prints CAUSAL_MASK_CPU_TEST_OK on success; exit 1 on any failure.

#include "src/causal_mask.h"
#include "src/lm_head.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

long long g_checks = 0;

[[noreturn]] void fail(const std::string& msg) {
    std::fprintf(stderr, "CAUSAL_MASK_CPU_TEST_FAIL: %s\n", msg.c_str());
    std::exit(1);
}

void check(bool ok, const std::string& msg) {
    g_checks++;
    if (!ok) fail(msg);
}

// ---------------------------------------------------------------------------
// Verbatim incumbent base-HEAD mask predicate (src/model.cu at 0932206e,
// SHA256 c533ae1b...; the audited leaky expression):
//   if (t1 >= len || t2 >= len || (window >= 0 && abs(t1 - t2) > window))
// Re-expressed as "masked" exactly as written.
// ---------------------------------------------------------------------------
bool incumbent_masked(int t1, int t2, int len, int window) {
    return t1 >= len || t2 >= len ||
           (window >= 0 && std::abs(t1 - t2) > window);
}

// Required causal rule, re-derived directly from the hold-ruling requirement
// text (independent of the header implementation):
//   full (window < 0):     visible iff t1<len && t2<len && t2<=t1
//   sliding (window >= 0): visible iff t1<len && t2<len && t2<=t1 && t1-t2<=window
bool causal_spec_visible(int t1, int t2, int len, int window) {
    if (t1 >= len || t2 >= len) return false;
    if (t2 > t1) return false;
    if (window >= 0 && t1 - t2 > window) return false;
    return true;
}

// ---------------------------------------------------------------------------
// Deterministic RNG (xorshift64*) — no <random>, fixed across builds.
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (float)(next() >> 11) *
                     (1.0f / 9007199254740992.0f);
    }
};

// ---------------------------------------------------------------------------
// Host simulation of the EXACT production kernel per-element arithmetic.
// Layouts mirror src/model.cu: q/k/v/out are [B*T, d] with d = H*dh,
// element (b,t,h,i) at ((b*T + t)*d + h*dh + i); scores/probs are
// [B*H, T, T] at (bh*T + t1)*T + t2; lens is [B].
// ---------------------------------------------------------------------------
struct Sim {
    int B, T, H, dh, d;
    std::vector<int32_t> lens;
    std::vector<float> q, k, v;  // [B*T*d]

    Sim(int b, int t, int h, int dh_, std::vector<int32_t> lens_)
        : B(b), T(t), H(h), dh(dh_), d(h * dh_), lens(std::move(lens_)),
          q((size_t)b * t * d), k((size_t)b * t * d), v((size_t)b * t * d) {}

    size_t tok(int b, int t) const { return ((size_t)b * T + t) * d; }
    size_t score(int bh, int t1, int t2) const {
        return ((size_t)bh * T + t1) * T + t2;
    }
};

// Mirrors attn_scores_kernel: masked pairs get -INFINITY; visible pairs get
// sum over i ascending of q*k, times scale = 1.0f/sqrtf((float)dh), in the
// original order (the kernel's tiled load keeps this per-element arithmetic
// bit-identical by construction).
void sim_scores(const Sim& s, int window, int causal, std::vector<float>& scores) {
    scores.assign((size_t)s.B * s.H * s.T * s.T, 0.0f);
    const float scale = 1.0f / sqrtf((float)s.dh);
    for (int b = 0; b < s.B; b++) {
        const int len = s.lens[b];
        for (int h = 0; h < s.H; h++) {
            const int bh = b * s.H + h;
            for (int t1 = 0; t1 < s.T; t1++) {
                for (int t2 = 0; t2 < s.T; t2++) {
                    float* out = &scores[s.score(bh, t1, t2)];
                    if (!m5_causal::attn_pair_visible(t1, t2, len, window, causal)) {
                        *out = -INFINITY;
                        continue;
                    }
                    float sum = 0.0f;
                    for (int i = 0; i < s.dh; i++) {
                        sum += s.q[s.tok(b, t1) + h * s.dh + i] *
                               s.k[s.tok(b, t2) + h * s.dh + i];
                    }
                    *out = sum * scale;
                }
            }
        }
    }
}

// Mirrors softmax_forward_kernel: rows t1>=len are all zero; otherwise max
// and sum run over ALL t2 in fixed order (masked entries are -inf and
// contribute exp(-inf)=0); every valid row contains itself, so sum >= 1.
void sim_softmax(const Sim& s, const std::vector<float>& scores,
                 std::vector<float>& probs) {
    probs.assign((size_t)s.B * s.H * s.T * s.T, 0.0f);
    for (int b = 0; b < s.B; b++) {
        const int len = s.lens[b];
        for (int h = 0; h < s.H; h++) {
            const int bh = b * s.H + h;
            for (int t1 = 0; t1 < s.T; t1++) {
                float* p = &probs[s.score(bh, t1, 0)];
                const float* sc = &scores[s.score(bh, t1, 0)];
                if (t1 >= len) {
                    for (int t2 = 0; t2 < s.T; t2++) p[t2] = 0.0f;
                    continue;
                }
                float maxv = -INFINITY;
                for (int t2 = 0; t2 < s.T; t2++) maxv = fmaxf(maxv, sc[t2]);
                float sum = 0.0f;
                for (int t2 = 0; t2 < s.T; t2++) {
                    p[t2] = expf(sc[t2] - maxv);
                    sum += p[t2];
                }
                const float inv = 1.0f / sum;
                for (int t2 = 0; t2 < s.T; t2++) p[t2] *= inv;
            }
        }
    }
}

// Mirrors attn_out_kernel: out[b,t1,h,i] = sum over t2 ascending of
// probs[bh,t1,t2] * v[b,t2,h,i]; probs are exactly 0 at masked/padding
// positions, so padding rows sum to exactly 0.
void sim_out(const Sim& s, const std::vector<float>& probs,
             std::vector<float>& out) {
    out.assign((size_t)s.B * s.T * s.d, 0.0f);
    for (int b = 0; b < s.B; b++) {
        for (int h = 0; h < s.H; h++) {
            const int bh = b * s.H + h;
            for (int t1 = 0; t1 < s.T; t1++) {
                const float* p = &probs[s.score(bh, t1, 0)];
                for (int i = 0; i < s.dh; i++) {
                    float sum = 0.0f;
                    for (int t2 = 0; t2 < s.T; t2++) {
                        sum += p[t2] * s.v[s.tok(b, t2) + h * s.dh + i];
                    }
                    out[s.tok(b, t1) + h * s.dh + i] = sum;
                }
            }
        }
    }
}

void sim_forward(const Sim& s, int window, int causal, std::vector<float>& out,
                 std::vector<float>* probs_out = nullptr) {
    std::vector<float> scores, probs;
    sim_scores(s, window, causal, scores);
    sim_softmax(s, scores, probs);
    sim_out(s, probs, out);
    if (probs_out) *probs_out = probs;
}

// Perturb every q/k/v element at positions t > pos (strictly future) with a
// guaranteed-nonzero deterministic delta.
void perturb_future(Sim& s, int pos) {
    for (int b = 0; b < s.B; b++) {
        for (int t = pos + 1; t < s.T; t++) {
            for (int e = 0; e < s.d; e++) {
                const float delta =
                    0.5f + 0.25f * (float)((t * 31 + e * 7 + b * 3) % 7);
                s.q[s.tok(b, t) + e] += delta;
                s.k[s.tok(b, t) + e] += delta * 1.25f;
                s.v[s.tok(b, t) + e] += delta * 0.75f;
            }
        }
    }
}

// Perturb only row b at the single position t (used for the next-label
// position and padding-region checks; rows are independent batch elements).
void perturb_position(Sim& s, int b, int t) {
    for (int e = 0; e < s.d; e++) {
        const float delta = 0.5f + 0.25f * (float)((t * 31 + e * 7) % 7);
        s.q[s.tok(b, t) + e] += delta;
        s.k[s.tok(b, t) + e] += delta * 1.25f;
        s.v[s.tok(b, t) + e] += delta * 0.75f;
    }
}

bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// Bit-exact float comparison (distinguishes +0.0/-0.0; NaN never equals).
bool bit_eq(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

// ---------------------------------------------------------------------------
// Backward chain simulations (mirror the production backward kernels).
// ---------------------------------------------------------------------------

// Mirrors attn_dprobs_kernel (no mask logic in the kernel; masked pairs are
// handled downstream because probs are exactly 0 there):
//   d_probs[bh,t1,t2] = sum_i d_out[b,t1,h,i] * v[b,t2,h,i]  (i ascending)
void sim_dprobs(const Sim& s, const std::vector<float>& d_out,
                std::vector<float>& d_probs) {
    d_probs.assign((size_t)s.B * s.H * s.T * s.T, 0.0f);
    for (int b = 0; b < s.B; b++) {
        for (int h = 0; h < s.H; h++) {
            const int bh = b * s.H + h;
            for (int t1 = 0; t1 < s.T; t1++) {
                for (int t2 = 0; t2 < s.T; t2++) {
                    float acc = 0.0f;
                    for (int i = 0; i < s.dh; i++) {
                        acc += d_out[s.tok(b, t1) + h * s.dh + i] *
                               s.v[s.tok(b, t2) + h * s.dh + i];
                    }
                    d_probs[s.score(bh, t1, t2)] = acc;
                }
            }
        }
    }
}

// Mirrors softmax_backward_kernel:
//   dot = sum_t2 d_probs[t2]*probs[t2]; d_scores[t2] = probs[t2]*(d_probs[t2]-dot)
// probs are exactly 0 at masked pairs, so those d_scores come out 0.
void sim_softmax_backward(const Sim& s, const std::vector<float>& probs,
                          const std::vector<float>& d_probs,
                          std::vector<float>& d_scores) {
    d_scores.assign((size_t)s.B * s.H * s.T * s.T, 0.0f);
    for (int b = 0; b < s.B; b++) {
        for (int h = 0; h < s.H; h++) {
            const int bh = b * s.H + h;
            for (int t1 = 0; t1 < s.T; t1++) {
                const float* p = &probs[s.score(bh, t1, 0)];
                const float* dp = &d_probs[s.score(bh, t1, 0)];
                float* ds = &d_scores[s.score(bh, t1, 0)];
                float dot = 0.0f;
                for (int t2 = 0; t2 < s.T; t2++) dot += dp[t2] * p[t2];
                for (int t2 = 0; t2 < s.T; t2++) ds[t2] = p[t2] * (dp[t2] - dot);
            }
        }
    }
}

// Mirrors attn_dv_kernel: d_v[(b,t2),i] = sum_t1 probs[bh,t1,t2] *
// d_out[(b,t1),i] (t1 ascending; i flat over d).
void sim_dv(const Sim& s, const std::vector<float>& probs,
            const std::vector<float>& d_out, std::vector<float>& d_v) {
    d_v.assign((size_t)s.B * s.T * s.d, 0.0f);
    for (int b = 0; b < s.B; b++) {
        for (int t2 = 0; t2 < s.T; t2++) {
            for (int i = 0; i < s.d; i++) {
                const int h = i / s.dh;
                const int bh = b * s.H + h;
                float acc = 0.0f;
                for (int t1 = 0; t1 < s.T; t1++) {
                    acc += probs[s.score(bh, t1, t2)] *
                           d_out[s.tok(b, t1) + i];
                }
                d_v[s.tok(b, t2) + i] = acc;
            }
        }
    }
}

// Mirrors attn_dk_kernel: d_k[(b,t2),i] = (sum_t1 d_scores[bh,t1,t2] *
// q[(b,t1),i]) * scale.
void sim_dk(const Sim& s, const std::vector<float>& d_scores,
            std::vector<float>& d_k) {
    d_k.assign((size_t)s.B * s.T * s.d, 0.0f);
    const float scale = 1.0f / std::sqrt((float)s.dh);
    for (int b = 0; b < s.B; b++) {
        for (int t2 = 0; t2 < s.T; t2++) {
            for (int i = 0; i < s.d; i++) {
                const int h = i / s.dh;
                const int bh = b * s.H + h;
                float acc = 0.0f;
                for (int t1 = 0; t1 < s.T; t1++) {
                    acc += d_scores[s.score(bh, t1, t2)] *
                           s.q[s.tok(b, t1) + i];
                }
                d_k[s.tok(b, t2) + i] = acc * scale;
            }
        }
    }
}

// Mirrors attn_dq_kernel: d_q[(b,t1),i] = (sum_t2 d_scores[bh,t1,t2] *
// k[(b,t2),i]) * scale.
void sim_dq(const Sim& s, const std::vector<float>& d_scores,
            std::vector<float>& d_q) {
    d_q.assign((size_t)s.B * s.T * s.d, 0.0f);
    const float scale = 1.0f / std::sqrt((float)s.dh);
    for (int b = 0; b < s.B; b++) {
        for (int t1 = 0; t1 < s.T; t1++) {
            for (int i = 0; i < s.d; i++) {
                const int h = i / s.dh;
                const int bh = b * s.H + h;
                float acc = 0.0f;
                for (int t2 = 0; t2 < s.T; t2++) {
                    acc += d_scores[s.score(bh, t1, t2)] *
                           s.k[s.tok(b, t2) + i];
                }
                d_q[s.tok(b, t1) + i] = acc * scale;
            }
        }
    }
}

struct BackResult {
    std::vector<float> d_v, d_k, d_q;
};

// Full simulated attention backward for a loss term whose d_out is nonzero
// only at (b_loss, pos) with per-element weights w.
BackResult sim_backward(const Sim& s, int window, int causal, int b_loss,
                        int pos, const std::vector<float>& w) {
    std::vector<float> out, probs;
    sim_forward(s, window, causal, out, &probs);
    std::vector<float> d_out((size_t)s.B * s.T * s.d, 0.0f);
    for (int i = 0; i < s.d; i++) d_out[s.tok(b_loss, pos) + i] = w[i];
    std::vector<float> d_probs, d_scores;
    sim_dprobs(s, d_out, d_probs);
    sim_softmax_backward(s, probs, d_probs, d_scores);
    BackResult r;
    sim_dv(s, probs, d_out, r.d_v);
    sim_dk(s, d_scores, r.d_k);
    sim_dq(s, d_scores, r.d_q);
    return r;
}

// ---------------------------------------------------------------------------
// SSM scan simulations (mirror ssm_scan_kernel / ssm_scan_backward_kernel;
// the Gem-4 scan layers' only cross-position operation).
// ---------------------------------------------------------------------------
float sim_softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

struct SsmSim {
    int B, T, d;
    std::vector<int32_t> lens;
    // x/Dpre/b/c/y/hsave are [B*T, d] token-major; A/D are [d].
    std::vector<float> x, dpre, b, c, A, D;

    SsmSim(int b, int t, int d_, std::vector<int32_t> lens_)
        : B(b), T(t), d(d_), lens(std::move(lens_)),
          x((size_t)b * t * d_), dpre((size_t)b * t * d_),
          b((size_t)b * t * d_), c((size_t)b * t * d_), A(d_), D(d_) {}

    size_t idx(int ex, int t) const { return ((size_t)ex * T + t) * d; }
};

// Mirrors ssm_scan_kernel (forward): ascending-time recurrence per channel.
void ssm_forward(const SsmSim& s, std::vector<float>& y,
                 std::vector<float>* hsave_out = nullptr) {
    y.assign((size_t)s.B * s.T * s.d, 0.0f);
    std::vector<float> hsave;
    if (hsave_out) hsave.assign((size_t)s.B * s.T * s.d, 0.0f);
    for (int ex = 0; ex < s.B; ex++) {
        const int len = s.lens[ex];
        for (int i = 0; i < s.d; i++) {
            float h = 0.0f;
            const float Ai = s.A[i], Di = s.D[i];
            for (int t = 0; t < len; t++) {
                const size_t id = s.idx(ex, t) + i;
                const float sp = sim_softplus(s.dpre[id]);
                const float a = expf(sp * Ai);
                const float xi = s.x[id];
                h = a * h + s.b[id] * xi;
                y[id] = s.c[id] * h + Di * xi;
                if (hsave_out) hsave[id] = h;
            }
            for (int t = len; t < s.T; t++) y[s.idx(ex, t) + i] = 0.0f;
        }
    }
    if (hsave_out) *hsave_out = std::move(hsave);
}

struct SsmBackResult {
    std::vector<float> d_x, d_dpre, d_b, d_c, d_Ap, d_Dp;
};

// Mirrors ssm_scan_backward_kernel: reverse fixed-order chain per channel.
SsmBackResult ssm_backward(const SsmSim& s, const std::vector<float>& d_y,
                           const std::vector<float>& hsave) {
    SsmBackResult r;
    const size_t n = (size_t)s.B * s.T * s.d;
    r.d_x.assign(n, 0.0f);
    r.d_dpre.assign(n, 0.0f);
    r.d_b.assign(n, 0.0f);
    r.d_c.assign(n, 0.0f);
    r.d_Ap.assign((size_t)s.B * s.d, 0.0f);
    r.d_Dp.assign((size_t)s.B * s.d, 0.0f);
    for (int ex = 0; ex < s.B; ex++) {
        const int len = s.lens[ex];
        for (int i = 0; i < s.d; i++) {
            const float Ai = s.A[i], Di = s.D[i];
            float carry = 0.0f, accA = 0.0f, accD = 0.0f;
            for (int t = len - 1; t >= 0; t--) {
                const size_t id = s.idx(ex, t) + i;
                const float dpre = s.dpre[id];
                const float sp = sim_softplus(dpre);
                const float a = expf(sp * Ai);
                const float h_t = hsave[id];
                const float h_prev = (t > 0) ? hsave[id - s.d] : 0.0f;
                const float dy = d_y[id];
                const float xi = s.x[id];
                const float g = dy * s.c[id] + carry;
                const float d_a = g * h_prev;
                r.d_b[id] = g * xi;
                r.d_c[id] = dy * h_t;
                r.d_x[id] = g * s.b[id] + dy * Di;
                accD += dy * xi;
                r.d_dpre[id] = d_a * (a * Ai) / (1.0f + expf(-dpre));
                accA += d_a * sp * a;
                carry = g * a;
            }
            for (int t = len; t < s.T; t++) {
                const size_t id = s.idx(ex, t) + i;
                r.d_x[id] = 0.0f;
                r.d_dpre[id] = 0.0f;
                r.d_b[id] = 0.0f;
                r.d_c[id] = 0.0f;
            }
            r.d_Ap[(size_t)ex * s.d + i] = accA;
            r.d_Dp[(size_t)ex * s.d + i] = accD;
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Section A: default-off exhaustive equivalence + bit-identical arrays.
// ---------------------------------------------------------------------------
void section_default_off_equivalence() {
    const int windows[] = {-1, 0, 1, 2, 3, 5, 127, 128, 129, 256, 1000};
    for (int T = 1; T <= 64; T++) {
        for (int len = 0; len <= T; len++) {
            for (int w : windows) {
                for (int t1 = 0; t1 < T; t1++) {
                    for (int t2 = 0; t2 < T; t2++) {
                        const bool shared =
                            m5_causal::attn_pair_visible(t1, t2, len, w, 0);
                        const bool incumbent = !incumbent_masked(t1, t2, len, w);
                        check(shared == incumbent,
                              "A: default-off mask differs from incumbent at "
                              "T=" + std::to_string(T) +
                                  " len=" + std::to_string(len) +
                                  " window=" + std::to_string(w) +
                                  " t1=" + std::to_string(t1) +
                                  " t2=" + std::to_string(t2));
                    }
                }
            }
        }
    }

    // Bit-identical simulated scores/probs/out between the verbatim incumbent
    // predicate and the shared mask with causal=0 (random q/k/v, several
    // shapes incl. padding and sliding windows).
    Rng rng(0xC0FFEE);
    const int windows2[] = {-1, 3, 128};
    const int lens_cases[][2] = {{17, 17}, {17, 11}, {6, 1}};
    for (int T : {17, 6}) {
        for (auto& lc : lens_cases) {
            if (lc[0] > T || lc[1] > T) continue;
            for (int w : windows2) {
                Sim s(2, T, 2, 4, {lc[0], lc[1]});
                for (auto* arr : {&s.q, &s.k, &s.v}) {
                    for (auto& e : *arr) e = rng.uniform(-2.0f, 2.0f);
                }
                // Shared mask, causal=0.
                std::vector<float> scores_a, probs_a, out_a;
                sim_scores(s, w, 0, scores_a);
                sim_softmax(s, scores_a, probs_a);
                sim_out(s, probs_a, out_a);
                // Verbatim incumbent predicate, same arithmetic.
                std::vector<float> scores_b(
                    (size_t)s.B * s.H * s.T * s.T, 0.0f);
                const float scale = 1.0f / sqrtf((float)s.dh);
                for (int b = 0; b < s.B; b++) {
                    const int len = s.lens[b];
                    for (int h = 0; h < s.H; h++) {
                        const int bh = b * s.H + h;
                        for (int t1 = 0; t1 < s.T; t1++) {
                            for (int t2 = 0; t2 < s.T; t2++) {
                                float* o = &scores_b[s.score(bh, t1, t2)];
                                if (incumbent_masked(t1, t2, len, w)) {
                                    *o = -INFINITY;
                                    continue;
                                }
                                float sum = 0.0f;
                                for (int i = 0; i < s.dh; i++) {
                                    sum += s.q[s.tok(b, t1) + h * s.dh + i] *
                                           s.k[s.tok(b, t2) + h * s.dh + i];
                                }
                                *o = sum * scale;
                            }
                        }
                    }
                }
                std::vector<float> probs_b, out_b;
                sim_softmax(s, scores_b, probs_b);
                sim_out(s, probs_b, out_b);
                check(bits_equal(scores_a, scores_b),
                      "A: scores not bit-identical (causal=0 vs incumbent)");
                check(bits_equal(probs_a, probs_b),
                      "A: probs not bit-identical (causal=0 vs incumbent)");
                check(bits_equal(out_a, out_b),
                      "A: out not bit-identical (causal=0 vs incumbent)");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Section B: causal spec exhaustive check.
// ---------------------------------------------------------------------------
void section_causal_spec() {
    const int windows[] = {-1, 0, 1, 2, 3, 5, 127, 128, 129, 256, 1000};
    for (int T = 1; T <= 64; T++) {
        for (int len = 0; len <= T; len++) {
            for (int w : windows) {
                for (int t1 = 0; t1 < T; t1++) {
                    for (int t2 = 0; t2 < T; t2++) {
                        const bool got =
                            m5_causal::attn_pair_visible(t1, t2, len, w, 1);
                        check(got == causal_spec_visible(t1, t2, len, w),
                              "B: causal mask differs from required rule");
                        // No visible pair may ever look into the future.
                        if (got) {
                            check(t2 <= t1, "B: future pair visible (causal)");
                            check(t1 < len && t2 < len,
                                  "B: padding pair visible (causal)");
                            if (w >= 0) {
                                check(t1 - t2 <= w,
                                      "B: sliding window exceeded (causal)");
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sections C/D/E: future-perturbation invariance suite (forward + backward),
// run for the eval configuration (forward only) and the train configuration
// (forward + backward). The mask function has no train/eval input — the same
// shared definition serves both; the configurations differ only in whether
// the backward chain runs, exactly like train_lm_batch vs eval_lm_nll.
// ---------------------------------------------------------------------------
void run_invariance_suite(const char* tag, bool with_backward) {
    Rng rng(0x5EED1234);
    const int T = 17, H = 2, dh = 4;
    const int windows[] = {-1, 128, 3};  // full, sliding128, small sliding
    const int lens_cases[][2] = {{17, 11}, {5, 5}, {1, 0}};  // incl. padding, len<2

    for (auto& lc : lens_cases) {
        for (int w : windows) {
            Sim base(2, T, H, dh, {lc[0], lc[1]});
            for (auto* arr : {&base.q, &base.k, &base.v}) {
                for (auto& e : *arr) e = rng.uniform(-2.0f, 2.0f);
            }

            // Baseline forward (causal=1).
            std::vector<float> out0;
            sim_forward(base, w, 1, out0);

            // Padding rows must be exactly zero in both modes.
            for (int causal = 0; causal <= 1; causal++) {
                std::vector<float> outc;
                sim_forward(base, w, causal, outc);
                for (int b = 0; b < base.B; b++) {
                    for (int t = base.lens[b]; t < T; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(outc[base.tok(b, t) + e] == 0.0f,
                                  std::string(tag) +
                                      ": padding row not zero");
                        }
                    }
                }
            }

            // (C) Forward future-perturbation invariance, causal=1: for every
            // pos, perturbing ALL t>pos leaves out[pos'<=pos] bit-identical.
            for (int pos = 0; pos < T; pos++) {
                Sim pert = base;
                perturb_future(pert, pos);
                std::vector<float> out1;
                sim_forward(pert, w, 1, out1);
                for (int b = 0; b < base.B; b++) {
                    for (int t = 0; t <= pos && t < base.lens[b]; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(bit_eq(out1[base.tok(b, t) + e],
                                         out0[base.tok(b, t) + e]),
                                  std::string(tag) +
                                      ": forward invariance violated at pos=" +
                                      std::to_string(pos));
                        }
                    }
                }
            }

            // (C-next-label) Every predicted position pos in [0, len-1) has
            // its label at pos+1 (> pos): perturbing ONLY the next-label
            // position must not change out[pos].
            for (int b = 0; b < base.B; b++) {
                const int len = base.lens[b];
                check(lm_head::row_predicted_count(len) ==
                          (len >= 1 ? len - 1 : 0),
                      std::string(tag) + ": row_predicted_count mismatch");
                for (int pos = 0; pos + 1 < len; pos++) {
                    Sim pert = base;
                    perturb_position(pert, b, pos + 1);  // the label position
                    std::vector<float> out1;
                    sim_forward(pert, w, 1, out1);
                    for (int e = 0; e < base.d; e++) {
                        check(bit_eq(out1[base.tok(b, pos) + e],
                                     out0[base.tok(b, pos) + e]),
                              std::string(tag) +
                                  ": next-label position leaked into out[pos]");
                    }
                }
            }

            // (D-teeth) The SAME forward invariance proof with causal=0 (the
            // incumbent behavior) MUST detect changes — proving the proof
            // fails on the current (unfixed) code. Compared against the
            // causal=0 baseline (not the causal=1 baseline).
            if (w == -1 && lc[0] == T) {
                std::vector<float> outc0;
                sim_forward(base, w, 0, outc0);
                bool detected = false;
                for (int pos = 0; pos + 2 < T && !detected; pos++) {
                    Sim pert = base;
                    perturb_future(pert, pos);
                    std::vector<float> out1;
                    sim_forward(pert, w, 0, out1);
                    for (int e = 0; e < base.d && !detected; e++) {
                        if (!bit_eq(out1[base.tok(0, pos) + e],
                                    outc0[base.tok(0, pos) + e])) {
                            detected = true;
                        }
                    }
                }
                check(detected,
                      std::string(tag) +
                          ": control has no teeth — incumbent (causal=0) "
                          "behavior unexpectedly invariant");
            }

            // Padding-region perturbation must not change valid outputs in
            // EITHER mode (padding masked via lens in both).
            for (int causal = 0; causal <= 1; causal++) {
                std::vector<float> outc0;
                sim_forward(base, w, causal, outc0);
                for (int b = 0; b < base.B; b++) {
                    for (int t = base.lens[b]; t < T; t++) {
                        Sim pert = base;
                        perturb_position(pert, b, t);
                        std::vector<float> out1;
                        sim_forward(pert, w, causal, out1);
                        for (int bb = 0; bb < base.B; bb++) {
                            for (int tt = 0; tt < base.lens[bb]; tt++) {
                                for (int e = 0; e < base.d; e++) {
                                    check(bit_eq(out1[base.tok(bb, tt) + e],
                                                 outc0[base.tok(bb, tt) + e]),
                                          std::string(tag) +
                                              ": padding perturbation changed "
                                              "a valid output");
                                }
                            }
                        }
                    }
                }
            }

            if (!with_backward) continue;

            // (E) Backward future-invariance, causal=1: gradient of a loss
            // term at (b=0, pos) w.r.t. any input at t>pos is EXACTLY 0, and
            // perturbing future inputs leaves all t<=pos gradients
            // bit-identical.
            std::vector<float> wts(base.d);
            for (auto& e : wts) e = rng.uniform(-1.0f, 1.0f);
            for (int pos = 0; pos < base.lens[0] && pos < T; pos++) {
                BackResult r0 = sim_backward(base, w, 1, 0, pos, wts);
                for (int b = 0; b < base.B; b++) {
                    for (int t = pos + 1; t < T; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(r0.d_v[base.tok(b, t) + e] == 0.0f,
                                  std::string(tag) +
                                      ": d_v nonzero in the future");
                            check(r0.d_k[base.tok(b, t) + e] == 0.0f,
                                  std::string(tag) +
                                      ": d_k nonzero in the future");
                            check(r0.d_q[base.tok(b, t) + e] == 0.0f,
                                  std::string(tag) +
                                      ": d_q nonzero in the future");
                        }
                    }
                }
                Sim pert = base;
                perturb_future(pert, pos);
                BackResult r1 = sim_backward(pert, w, 1, 0, pos, wts);
                for (int b = 0; b < base.B; b++) {
                    for (int t = 0; t <= pos; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(bit_eq(r1.d_v[base.tok(b, t) + e],
                                         r0.d_v[base.tok(b, t) + e]) &&
                                      bit_eq(r1.d_k[base.tok(b, t) + e],
                                             r0.d_k[base.tok(b, t) + e]) &&
                                      bit_eq(r1.d_q[base.tok(b, t) + e],
                                             r0.d_q[base.tok(b, t) + e]),
                                  std::string(tag) +
                                      ": backward invariance violated");
                        }
                    }
                }
            }

            // (E-teeth) With causal=0 the same backward proof MUST find
            // nonzero future gradients (incumbent leaks in backward too).
            if (w == -1 && lc[0] == T) {
                std::vector<float> wts2(base.d);
                for (auto& e : wts2) e = rng.uniform(-1.0f, 1.0f);
                BackResult r0 = sim_backward(base, w, 0, 0, 0, wts2);
                bool nonzero_future = false;
                for (int t = 1; t < T && !nonzero_future; t++) {
                    for (int e = 0; e < base.d && !nonzero_future; e++) {
                        if (r0.d_v[base.tok(0, t) + e] != 0.0f ||
                            r0.d_k[base.tok(0, t) + e] != 0.0f ||
                            r0.d_q[base.tok(0, t) + e] != 0.0f) {
                            nonzero_future = true;
                        }
                    }
                }
                check(nonzero_future,
                      std::string(tag) +
                          ": backward control has no teeth (causal=0)");
            }

            // (E-padding) Padding-position gradients are exactly 0 in both
            // modes for a loss at a valid position.
            for (int causal = 0; causal <= 1; causal++) {
                BackResult r0 = sim_backward(base, w, causal, 0, 0, wts);
                for (int b = 0; b < base.B; b++) {
                    for (int t = base.lens[b]; t < T; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(r0.d_v[base.tok(b, t) + e] == 0.0f,
                                  std::string(tag) +
                                      ": padding d_v nonzero");
                        }
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Section D-control: reproduce the lead's pinned control case exactly
// (T=4, len=4, q=k=1, v[t]=t, dh=1 so score = 1.0 through the real kernel
// arithmetic) through the simulated kernels, with the incumbent mask
// (current code: LEAK_PROVEN numbers) and the fixed causal mask (pass).
// ---------------------------------------------------------------------------
void section_lead_control_reproduction() {
    const int T = 4, H = 1, dh = 1;
    Sim s(1, T, H, dh, {T});
    for (int t = 0; t < T; t++) {
        s.q[s.tok(0, t)] = 1.0f;
        s.k[s.tok(0, t)] = 1.0f;
        s.v[s.tok(0, t)] = (float)t;
    }
    for (int w : {-1, 128}) {  // full, sliding128
        // Incumbent mask (causal=0) — the current-code control.
        std::vector<float> scores, probs, out;
        sim_scores(s, w, 0, scores);
        sim_softmax(s, scores, probs);
        sim_out(s, probs, out);
        float future_mass = 0.0f;
        for (int t2 = 1; t2 < T; t2++) future_mass += probs[s.score(0, 0, t2)];
        const float next_label = probs[s.score(0, 0, 1)];
        const float value_out = out[s.tok(0, 0)];
        std::printf("control incumbent window=%d: future_mass=%.6f "
                    "next_label_probability=%.6f value_output=%.6f\n",
                    w, (double)future_mass, (double)next_label,
                    (double)value_out);
        check(future_mass == 0.75f && next_label == 0.25f &&
                  value_out == 1.5f,
              "D: incumbent control numbers do not reproduce LEAK_PROVEN "
              "(future mass 0.75 / next-label 0.25 / value 1.5)");

        // Fixed causal mask (causal=1) — must pass.
        sim_scores(s, w, 1, scores);
        sim_softmax(s, scores, probs);
        sim_out(s, probs, out);
        future_mass = 0.0f;
        for (int t2 = 1; t2 < T; t2++) future_mass += probs[s.score(0, 0, t2)];
        const float next_label_c = probs[s.score(0, 0, 1)];
        const float value_out_c = out[s.tok(0, 0)];
        std::printf("control causal    window=%d: future_mass=%.6f "
                    "next_label_probability=%.6f value_output=%.6f\n",
                    w, (double)future_mass, (double)next_label_c,
                    (double)value_out_c);
        check(future_mass == 0.0f && next_label_c == 0.0f &&
                  value_out_c == 0.0f && probs[s.score(0, 0, 0)] == 1.0f,
              "D: fixed causal mask fails the control (future mass must be 0)");
    }
}

// ---------------------------------------------------------------------------
// Section F: executable SSM audit — the Gem-4 scan path must already be
// causal (forward invariance + backward exact-zero future gradients +
// padding zeroing). No code change is made to the SSM path; this proves it.
// ---------------------------------------------------------------------------
void section_ssm_audit() {
    Rng rng(0x55AA11ULL);
    const int T = 17, d = 8;
    const int lens_cases[][2] = {{17, 11}, {1, 0}};
    for (auto& lc : lens_cases) {
        SsmSim s(2, T, d, {lc[0], lc[1]});
        for (auto* arr : {&s.x, &s.dpre, &s.b, &s.c}) {
            for (auto& e : *arr) e = rng.uniform(-2.0f, 2.0f);
        }
        for (auto& e : s.A) e = rng.uniform(-2.0f, -0.1f);  // A < 0 (decay)
        for (auto& e : s.D) e = rng.uniform(-2.0f, 2.0f);

        std::vector<float> y0, h0;
        ssm_forward(s, y0, &h0);

        // Padding rows exactly zero.
        for (int ex = 0; ex < s.B; ex++) {
            for (int t = s.lens[ex]; t < T; t++) {
                for (int i = 0; i < d; i++) {
                    check(y0[s.idx(ex, t) + i] == 0.0f,
                          "F: SSM padding row not zero");
                }
            }
        }

        // Forward future-perturbation invariance: perturb x/Dpre/b/c at all
        // t>pos; y[t<=pos] bit-identical.
        for (int pos = 0; pos < T; pos++) {
            SsmSim pert = s;
            for (int ex = 0; ex < s.B; ex++) {
                for (int t = pos + 1; t < T; t++) {
                    for (int i = 0; i < d; i++) {
                        const float delta =
                            0.5f + 0.25f * (float)((t * 31 + i * 7) % 7);
                        pert.x[pert.idx(ex, t) + i] += delta;
                        pert.dpre[pert.idx(ex, t) + i] += delta * 1.25f;
                        pert.b[pert.idx(ex, t) + i] += delta * 0.75f;
                        pert.c[pert.idx(ex, t) + i] += delta * 1.5f;
                    }
                }
            }
            std::vector<float> y1;
            ssm_forward(pert, y1);
            for (int ex = 0; ex < s.B; ex++) {
                for (int t = 0; t <= pos && t < s.lens[ex]; t++) {
                    for (int i = 0; i < d; i++) {
                        check(bit_eq(y1[s.idx(ex, t) + i],
                                     y0[s.idx(ex, t) + i]),
                              "F: SSM forward invariance violated");
                    }
                }
            }
        }

        // Backward: loss term at (ex=0, pos) — d_y nonzero only there.
        // Future gradients (t>pos) must be EXACTLY 0; perturbing future
        // inputs must not change t<=pos gradients.
        std::vector<float> wts(d);
        for (auto& e : wts) e = rng.uniform(-1.0f, 1.0f);
        for (int pos = 0; pos < s.lens[0] && pos < T; pos++) {
            std::vector<float> d_y((size_t)s.B * T * d, 0.0f);
            for (int i = 0; i < d; i++) d_y[s.idx(0, pos) + i] = wts[i];
            SsmBackResult r0 = ssm_backward(s, d_y, h0);
            for (int ex = 0; ex < s.B; ex++) {
                for (int t = pos + 1; t < T; t++) {
                    for (int i = 0; i < d; i++) {
                        const size_t id = s.idx(ex, t) + i;
                        check(r0.d_x[id] == 0.0f && r0.d_dpre[id] == 0.0f &&
                                  r0.d_b[id] == 0.0f && r0.d_c[id] == 0.0f,
                              "F: SSM backward future gradient nonzero");
                    }
                }
            }
            SsmSim pert = s;
            for (int ex = 0; ex < s.B; ex++) {
                for (int t = pos + 1; t < T; t++) {
                    for (int i = 0; i < d; i++) {
                        const float delta =
                            0.5f + 0.25f * (float)((t * 31 + i * 7) % 7);
                        pert.x[pert.idx(ex, t) + i] += delta;
                        pert.dpre[pert.idx(ex, t) + i] += delta;
                        pert.b[pert.idx(ex, t) + i] += delta;
                        pert.c[pert.idx(ex, t) + i] += delta;
                    }
                }
            }
            std::vector<float> y1, h1;
            ssm_forward(pert, y1, &h1);
            SsmBackResult r1 = ssm_backward(pert, d_y, h1);
            for (int ex = 0; ex < s.B; ex++) {
                for (int t = 0; t <= pos; t++) {
                    for (int i = 0; i < d; i++) {
                        const size_t id = s.idx(ex, t) + i;
                        check(bit_eq(r1.d_x[id], r0.d_x[id]) &&
                                  bit_eq(r1.d_dpre[id], r0.d_dpre[id]) &&
                                  bit_eq(r1.d_b[id], r0.d_b[id]) &&
                                  bit_eq(r1.d_c[id], r0.d_c[id]),
                              "F: SSM backward invariance violated");
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Section G: len<2 / zero-predicted coverage.
// ---------------------------------------------------------------------------
void section_len_lt_2() {
    // len=0 and len=1 rows contribute zero predicted positions.
    check(lm_head::row_predicted_count(0) == 0, "G: len=0 predicted count");
    check(lm_head::row_predicted_count(1) == 0, "G: len=1 predicted count");
    check(lm_head::row_predicted_count(2) == 1, "G: len=2 predicted count");

    // len=1 row: only the (0,0) pair is visible in both modes; out[0] = v[0]
    // and is invariant to everything at t>=1.
    const int T = 8, H = 2, dh = 4;
    Rng rng(77);
    for (int w : {-1, 128, 3}) {
        for (int causal = 0; causal <= 1; causal++) {
            Sim s(1, T, H, dh, {1});
            for (auto* arr : {&s.q, &s.k, &s.v}) {
                for (auto& e : *arr) e = rng.uniform(-2.0f, 2.0f);
            }
            std::vector<float> out0;
            sim_forward(s, w, causal, out0);
            for (int t = 1; t < T; t++) {
                Sim pert = s;
                perturb_position(pert, 0, t);
                std::vector<float> out1;
                sim_forward(pert, w, causal, out1);
                for (int e = 0; e < s.d; e++) {
                    check(bit_eq(out1[s.tok(0, 0) + e],
                                 out0[s.tok(0, 0) + e]),
                          "G: len=1 row leaked future input");
                }
            }
            // out[0] equals v[0] exactly (single visible pair, prob 1).
            for (int h = 0; h < H; h++) {
                for (int i = 0; i < dh; i++) {
                    check(out0[s.tok(0, 0) + h * dh + i] ==
                              s.v[s.tok(0, 0) + h * dh + i],
                          "G: len=1 out[0] != v[0]");
                }
            }
        }
    }

    // len=0 row: everything padded, all outputs exactly zero, no predicted
    // positions, invariant to any perturbation.
    for (int w : {-1, 128}) {
        for (int causal = 0; causal <= 1; causal++) {
            Sim s(1, T, H, dh, {0});
            for (auto* arr : {&s.q, &s.k, &s.v}) {
                for (auto& e : *arr) e = rng.uniform(-2.0f, 2.0f);
            }
            std::vector<float> out0;
            sim_forward(s, w, causal, out0);
            for (auto& e : out0) check(e == 0.0f, "G: len=0 output nonzero");
            Sim pert = s;
            perturb_future(pert, -1);  // perturb everything (t > -1)
            std::vector<float> out1;
            sim_forward(pert, w, causal, out1);
            check(bits_equal(out0, out1), "G: len=0 output changed");
        }
    }
}

}  // namespace

int main() {
    std::printf("causal_mask_cpu_test: base under repair 0932206eb8e0ae6aa24674b9c5761d0e634cadc5\n");
    section_default_off_equivalence();
    std::printf("A default-off exhaustive equivalence + bit-identity OK (%lld checks)\n",
                g_checks);
    section_causal_spec();
    std::printf("B causal spec exhaustive OK (%lld checks)\n", g_checks);
    run_invariance_suite("eval", /*with_backward=*/false);
    std::printf("C/D eval-configuration invariance OK (%lld checks)\n", g_checks);
    run_invariance_suite("train", /*with_backward=*/true);
    std::printf("C/D/E train-configuration invariance OK (%lld checks)\n",
                g_checks);
    section_lead_control_reproduction();
    std::printf("D lead control reproduction OK (%lld checks)\n", g_checks);
    section_ssm_audit();
    std::printf("F SSM audit OK (%lld checks)\n", g_checks);
    section_len_lt_2();
    std::printf("G len<2 OK (%lld checks)\n", g_checks);
    std::printf("CAUSAL_MASK_CPU_TEST_OK checks=%lld\n", g_checks);
    return 0;
}
