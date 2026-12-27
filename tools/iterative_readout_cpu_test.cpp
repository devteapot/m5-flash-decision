// tools/iterative_readout_cpu_test.cpp — hermetic CPU controls for the Arm E
// iterative pooled readout (lead WAVE-1011, seat pod-readout-e).
//
// Ports the EXACT new device math from src/model.cu (iterative_pool_refine_
// forward/backward_dh/backward_dw/grad_o kernels and the iterative_pool_
// backward_dh scatter interface) as templates instantiable in float
// (kernel-faithful: the float port mimics the device 128-thread tree
// reductions and per-thread fixed-order loops) and double (FD reference).
// The pooled probit quadrature port (forward logP, masked-softmax CE
// epilogue, stage-1 dmu/draw backward) is condensed from the CPU-validated
// tools/verify_loop14_combo.cpp so the FULL refine->probit->loss chain can be
// finite-difference checked end to end.
//
// Tests:
//   T1  known-answer cell forward (identity/zero cases bit-exact; float port
//       vs independent double reference)
//   T2  cell BPTT vs central finite differences (double): do_raw, dW1, dW2,
//       dW3, de_r; float port vs double port agreement
//   T3  full chain vs central finite differences (double): loss =
//       CE(softmax(logP(refine(o_raw)))) w.r.t. o_raw, w_mu, w_tau, W1/W2/W3,
//       step emb, and the incumbent dw_mu/dw_tau maps on the refined pool;
//       masked-K exact-zero propagation for k >= K
//   T4  masked K cases: K=1, K<k_max (probs exactly 0 beyond K, rows sum to
//       1), pool_ok=0 gating (refinement skipped, no NaN)
//   T5  deterministic repeat: float forward+backward+dw twice bit-identical
//   T6  finiteness on extreme synthetic inputs (no NaN in probs)
//   T7  layout/identity/warm-start derivation on the real host headers
//       (param_init.h, iterative_readout.h, option_roles.h): R=0 v1 payload,
//       R=3 v2 payload + 12,672-param envelope, prefix bit-identity of the
//       from-scratch fills, derivation roundtrip, and fail-closed negatives
//       (wrong mode/geometry/layout/identity/truncated/corrupted inputs)
//   T8  mode validation negatives (validate_a1_iterative_config)
//
// Build: g++ -std=c++17 -O1 -g -Wall -Wextra -I. -o /tmp/it_cpu tools/iterative_readout_cpu_test.cpp
// Run:   /tmp/it_cpu            (prints ITERATIVE_CPU_TEST_OK checks=N)

#include "src/model.h"
#include "src/param_init.h"
#include "src/iterative_readout.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, msg) do { \
    g_checks++; \
    if (!(cond)) { g_failures++; \
        std::printf("FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); } \
} while (0)

// ---- scalar traits: float instantiation mirrors the CUDA device code ----#
template <typename T> struct Traits;
template <> struct Traits<float> {
    static float exp_(float x) { return ::expf(x); }
    static float log_(float x) { return ::logf(x); }
    static float sqrt_(float x) { return ::sqrtf(x); }
    static float fabs_(float x) { return ::fabsf(x); }
    static float fmax_(float a, float b) { return ::fmaxf(a, b); }
    static float INF() { return INFINITY; }
    // Device rmsnorm uses rsqrtf; the host has no rsqrtf, so the port uses
    // 1/sqrtf (documented possible 1-ulp difference vs the device rsqrtf;
    // all bit-exact known-answer cases are constructed to not depend on it).
    static float rsqrt_(float x) { return 1.0f / ::sqrtf(x); }
    // Mimics the device 128-thread fixed-order tree reduction bit-exactly.
    static float reduce_ss(const float* h, int d) {
        float partial[128] = {};
        for (int t = 0; t < 128; t++) {
            float acc = 0.0f;
            for (int i = t; i < d; i += 128) acc += h[i] * h[i];
            partial[t] = acc;
        }
        for (int s = 64; s > 0; s >>= 1)
            for (int t = 0; t < s; t++) partial[t] += partial[t + s];
        return partial[0];
    }
    static float reduce_dot(const float* a, const float* b, int d) {
        float partial[128] = {};
        for (int t = 0; t < 128; t++) {
            float acc = 0.0f;
            for (int i = t; i < d; i += 128) acc += a[i] * b[i];
            partial[t] = acc;
        }
        for (int s = 64; s > 0; s >>= 1)
            for (int t = 0; t < s; t++) partial[t] += partial[t + s];
        return partial[0];
    }
};
template <> struct Traits<double> {
    static double exp_(double x) { return ::exp(x); }
    static double log_(double x) { return ::log(x); }
    static double sqrt_(double x) { return ::sqrt(x); }
    static double fabs_(double x) { return ::fabs(x); }
    static double fmax_(double a, double b) { return a > b ? a : b; }
    static double INF() { return INFINITY; }
    static double rsqrt_(double x) { return 1.0 / ::sqrt(x); }
    // FD reference: plain sequential sums (tolerance absorbs association).
    static double reduce_ss(const double* h, int d) {
        double acc = 0.0;
        for (int i = 0; i < d; i++) acc += h[i] * h[i];
        return acc;
    }
    static double reduce_dot(const double* a, const double* b, int d) {
        double acc = 0.0;
        for (int i = 0; i < d; i++) acc += a[i] * b[i];
        return acc;
    }
};

// ---- Arm E cell math port (mirrors the src/model.cu device kernels) ----#
template <typename T> T iter_silu(T x) { return x / ((T)1.0 + Traits<T>::exp_(-x)); }
template <typename T> T iter_silu_grad(T x) {
    T s = (T)1.0 / ((T)1.0 + Traits<T>::exp_(-x));
    return s * ((T)1.0 + x * ((T)1.0 - s));
}

template <typename T>
struct CellParams {
    std::vector<T> W1, W2, W3, step;  // [d*rb], [d*rb], [rb*d], [R*d]
};

// Forward port of iterative_pool_refine_forward_kernel for one (b,k) row.
// fwd_save layout per r (stride 2d+3rb): h_r[d] | n_r[d] | z1[rb] | z2[rb] | g[rb].
template <typename T>
void cell_forward(const std::vector<T>& h0, const CellParams<T>& P, int R, int d, int rb,
                  std::vector<T>& hR, std::vector<T>& fwd_save) {
    const int stride = 2 * d + 3 * rb;
    fwd_save.assign((size_t)R * stride, (T)0);
    std::vector<T> h = h0, n(d), z1(rb), z2(rb), g(rb), out(d);
    for (int r = 0; r < R; r++) {
        T ss = Traits<T>::reduce_ss(h.data(), d);
        T rstd = Traits<T>::rsqrt_(ss / (T)d + (T)1e-6);
        for (int i = 0; i < d; i++) n[i] = h[i] * rstd;
        for (int rp = 0; rp < rb; rp++) {
            T a = 0, c = 0;
            for (int i = 0; i < d; i++) {
                a += n[i] * P.W1[i * rb + rp];
                c += n[i] * P.W2[i * rb + rp];
            }
            z1[rp] = a;
            z2[rp] = c;
        }
        for (int rp = 0; rp < rb; rp++) g[rp] = iter_silu(z1[rp]) * z2[rp];
        for (int i = 0; i < d; i++) {
            T acc = 0;
            for (int rp = 0; rp < rb; rp++) acc += P.W3[rp * d + i] * g[rp];
            out[i] = acc;
        }
        T* sv = &fwd_save[(size_t)r * stride];
        for (int i = 0; i < d; i++) { sv[i] = h[i]; sv[d + i] = n[i]; }
        for (int rp = 0; rp < rb; rp++) {
            sv[2 * d + rp] = z1[rp];
            sv[2 * d + rb + rp] = z2[rp];
            sv[2 * d + 2 * rb + rp] = g[rp];
        }
        for (int i = 0; i < d; i++) h[i] = h[i] + out[i] + P.step[r * d + i];
    }
    hR = h;
}

// Backward-dh port of iterative_pool_refine_backward_dh_kernel for one row.
// bwd_save layout per r (stride d+2rb): dout_r[d] | dz1_r[rb] | dz2_r[rb].
template <typename T>
void cell_backward_dh(const std::vector<T>& do_ref, const std::vector<T>& fwd_save,
                      const CellParams<T>& P, int R, int d, int rb,
                      std::vector<T>& do_raw, std::vector<T>& bwd_save) {
    const int fwd_stride = 2 * d + 3 * rb;
    const int bwd_stride = d + 2 * rb;
    bwd_save.assign((size_t)R * bwd_stride, (T)0);
    std::vector<T> dh = do_ref, dn(d), h_r(d), dg(rb), dz1(rb), dz2(rb);
    for (int r = R - 1; r >= 0; r--) {
        const T* sv = &fwd_save[(size_t)r * fwd_stride];
        T* bs = &bwd_save[(size_t)r * bwd_stride];
        for (int i = 0; i < d; i++) h_r[i] = sv[i];
        for (int i = 0; i < d; i++) bs[i] = dh[i];  // dout_r = dL/dh_{r+1}
        for (int rp = 0; rp < rb; rp++) {
            T acc = 0;
            for (int i = 0; i < d; i++) acc += P.W3[rp * d + i] * dh[i];
            dg[rp] = acc;
        }
        for (int rp = 0; rp < rb; rp++) {
            T z1v = sv[2 * d + rp];
            T z2v = sv[2 * d + rb + rp];
            T gv = dg[rp];
            dz2[rp] = gv * iter_silu(z1v);
            dz1[rp] = gv * z2v * iter_silu_grad(z1v);
            bs[d + rp] = dz1[rp];
            bs[d + rb + rp] = dz2[rp];
        }
        for (int i = 0; i < d; i++) {
            T acc = 0;
            for (int rp = 0; rp < rb; rp++)
                acc += P.W1[i * rb + rp] * dz1[rp] + P.W2[i * rb + rp] * dz2[rp];
            dn[i] = acc;
        }
        T ss = Traits<T>::reduce_ss(h_r.data(), d);
        T rstd = Traits<T>::rsqrt_(ss / (T)d + (T)1e-6);
        T dot = Traits<T>::reduce_dot(dn.data(), h_r.data(), d);
        T rstd3 = rstd * rstd * rstd;
        for (int i = 0; i < d; i++) {
            T v = rstd * dn[i] - (rstd3 / (T)d) * dot * h_r[i];
            dh[i] = dh[i] + v;
        }
    }
    do_raw = dh;
}

// dw port of iterative_pool_refine_backward_dw_kernel: thread-per-element
// accumulation over b, then k, then r in fixed order, single += per element.
// fwd_save/bwd_save are [B*k_max*R*stride] with per-(b,k) blocks.
template <typename T>
void cell_dw(const std::vector<T>& fwd_save, const std::vector<T>& bwd_save,
             const std::vector<int>& pool_ok, int B, int k_max, int R, int d, int rb,
             std::vector<T>& dw_tail) {
    const int fwd_stride = 2 * d + 3 * rb;
    const int bwd_stride = d + 2 * rb;
    const int n_w1 = d * rb, n_w3 = rb * d, n_step = R * d;
    const int total = 2 * n_w1 + n_w3 + n_step;
    dw_tail.assign(total, (T)0);
    for (int idx = 0; idx < total; idx++) {
        T acc = 0;
        for (int b = 0; b < B; b++) {
            if (!pool_ok[b]) continue;
            for (int k = 0; k < k_max; k++) {
                int bk = b * k_max + k;
                const T* fsave = &fwd_save[(size_t)bk * R * fwd_stride];
                const T* bsave = &bwd_save[(size_t)bk * R * bwd_stride];
                for (int r = 0; r < R; r++) {
                    const T* fsv = fsave + (size_t)r * fwd_stride;
                    const T* bsv = bsave + (size_t)r * bwd_stride;
                    if (idx < n_w1) {
                        int i = idx / rb, rp = idx - i * rb;
                        acc += fsv[d + i] * bsv[d + rp];
                    } else if (idx < 2 * n_w1) {
                        int j = idx - n_w1;
                        int i = j / rb, rp = j - i * rb;
                        acc += fsv[d + i] * bsv[d + rb + rp];
                    } else if (idx < 2 * n_w1 + n_w3) {
                        int j = idx - 2 * n_w1;
                        int rp = j / d, i = j - rp * d;
                        acc += fsv[2 * d + 2 * rb + rp] * bsv[i];
                    } else {
                        int j = idx - 2 * n_w1 - n_w3;
                        int r2 = j / d, i = j - r2 * d;
                        if (r2 == r) acc += bsv[i];
                    }
                }
            }
        }
        dw_tail[idx] += acc;
    }
}

// grad_o port of iterative_pool_grad_o_kernel for one row.
template <typename T>
void grad_o_port(const std::vector<T>& dmu, const std::vector<T>& draw, int k,
                 const std::vector<T>& w_mu, const std::vector<T>& w_tau, int d,
                 std::vector<T>& do_ref_row) {
    do_ref_row.assign(d, (T)0);
    for (int i = 0; i < d; i++)
        do_ref_row[i] = dmu[k] * w_mu[i] + draw[k] * w_tau[i];
}

// ---- pooled probit quadrature port (condensed from the CPU-validated
// tools/verify_loop14_combo.cpp; forward logP + masked-softmax CE epilogue +
// stage-1 dmu/draw backward) ----#
static constexpr int PROBIT_G = 256;
template <typename T> static constexpr T TAU_FLOOR = (T)0.02;
template <typename T> static constexpr T LOG_SQRT_2PI = (T)0.91893853;
template <typename T> static constexpr T INV_SQRT2 = (T)0.70710678;
template <typename T> static constexpr T LOGW_BASE = (T)-6.6437898;
template <typename T> static constexpr T LOG2C = (T)0.69314718;
template <typename T> static constexpr T LOG4C = (T)1.3862944;

template <typename T> T probit_logPhi(T x) {
    using Tr = Traits<T>;
    if (x >= (T)-12.0) {
        T t = -x * INV_SQRT2<T>;
        T v = (T)0.5 * ::erfc((double)t);
        return Tr::log_(v);
    }
    T x2 = x * x;
    T inv2 = (T)1.0 / x2;
    T i2 = inv2 * inv2;
    T i3 = i2 * inv2;
    T i4 = i2 * i2;
    T corr = (T)1.0 - inv2;
    corr = (T)3.0 * i2 + corr;
    corr = (T)-15.0 * i3 + corr;
    corr = (T)105.0 * i4 + corr;
    T r = (T)-0.5 * x2;
    r = r - Tr::log_(-x);
    r = r - LOG_SQRT_2PI<T>;
    r = r + Tr::log_(corr);
    return r;
}

template <typename T> T probit_logPhiDiff(T hi, T lo) {
    using Tr = Traits<T>;
    if (!(hi > lo)) return -Tr::INF();
    if (lo >= (T)0.0) { T t = hi; hi = -lo; lo = -t; }
    T lhi = probit_logPhi(hi);
    T llo = probit_logPhi(lo);
    T d = llo - lhi;
    T e = Tr::exp_(d);
    T m = -e;
    T l1 = ::log1p((double)m);
    return lhi + l1;
}

template <typename T> T probit_logphi(T x) {
    T x2 = x * x;
    T r = (T)-0.5 * x2;
    r = r - LOG_SQRT_2PI<T>;
    return r;
}

template <typename T> T probit_softplus(T x) {
    using Tr = Traits<T>;
    T a = Tr::fabs_(x);
    T e = Tr::exp_(-a);
    T l = ::log1p((double)e);
    T m = x > (T)0 ? x : (T)0;
    return m + l;
}

template <typename T> T probit_sigmoid(T x) {
    T e = Traits<T>::exp_(-x);
    T d = (T)1.0 + e;
    return (T)1.0 / d;
}

template <typename T>
void option_params(const T* o, const T* w_mu, const T* w_tau, int d,
                   T* mu, T* raw, T* tau, T* a0, T* a1, T* logZ) {
    T m = 0, r = 0;
    for (int i = 0; i < d; i++) {
        m += o[i] * w_mu[i];
        r += o[i] * w_tau[i];
    }
    T t = probit_softplus(r);
    t += TAU_FLOOR<T>;
    *mu = m; *raw = r; *tau = t;
    *a0 = ((T)0.0 - m) / t;
    *a1 = ((T)1.0 - m) / t;
    *logZ = probit_logPhiDiff(*a1, *a0);
}

template <typename T>
T logF_entry(const T* s_mu, const T* s_tau, const T* s_a0, const T* s_logZ, int j, int g) {
    T z = (T)g / (T)PROBIT_G;
    T az = (z - s_mu[j]) / s_tau[j];
    T raw = probit_logPhiDiff(az, s_a0[j]);
    return raw - s_logZ[j];
}

template <typename T>
T term_at(const T* s_logF, const T* s_mu, const T* s_tau, const T* s_logZ,
          int k, int g, int K) {
    using Tr = Traits<T>;
    T z = (T)g / (T)PROBIT_G;
    T u = (z - s_mu[k]) / s_tau[k];
    T u2 = u * u;
    T logf_k = (T)-0.5 * u2;
    logf_k = logf_k - Tr::log_(s_tau[k]);
    logf_k = logf_k - LOG_SQRT_2PI<T>;
    logf_k = logf_k - s_logZ[k];
    T logw = LOGW_BASE<T>;
    if (g == 0 || g == PROBIT_G) {
    } else if (g & 1) {
        logw = logw + LOG4C<T>;
    } else {
        logw = logw + LOG2C<T>;
    }
    T term = logw + logf_k;
    for (int j = 0; j < K; j++) {
        if (j == k) continue;
        term = term + s_logF[j * (PROBIT_G + 1) + g];
    }
    return term;
}

// Forward: o [k_max][d] (rows k >= K are ignored by the K-bounded loops),
// w_mu/w_tau [d] -> logP[k_max] (port of the pooled path of
// head_forward_kernel; only k < K are meaningful).
template <typename T>
void forward_logP(const std::vector<T>& o, const std::vector<T>& w_mu,
                  const std::vector<T>& w_tau, int K, int k_max, int d,
                  std::vector<T>& logP) {
    using Tr = Traits<T>;
    std::vector<T> s_mu(k_max), s_raw(k_max), s_tau(k_max), s_a0(k_max),
        s_a1(k_max), s_logZ(k_max);
    for (int k = 0; k < k_max; k++)
        option_params(&o[k * d], w_mu.data(), w_tau.data(), d,
                      &s_mu[k], &s_raw[k], &s_tau[k], &s_a0[k], &s_a1[k], &s_logZ[k]);
    std::vector<T> s_logF(k_max * (PROBIT_G + 1));
    for (int j = 0; j < k_max; j++)
        for (int g = 0; g <= PROBIT_G; g++)
            s_logF[j * (PROBIT_G + 1) + g] =
                logF_entry(s_mu.data(), s_tau.data(), s_a0.data(), s_logZ.data(), j, g);
    logP.assign(k_max, -Tr::INF());
    for (int k = 0; k < k_max; k++) {
        T m = -Tr::INF();
        for (int g = 0; g <= PROBIT_G; g++)
            m = Tr::fmax_(m, term_at(s_logF.data(), s_mu.data(), s_tau.data(),
                                     s_logZ.data(), k, g, K));
        if (m > -Tr::INF()) {
            T sum = 0;
            for (int g = 0; g <= PROBIT_G; g++) {
                T term = term_at(s_logF.data(), s_mu.data(), s_tau.data(),
                                 s_logZ.data(), k, g, K);
                sum += Tr::exp_(term - m);
            }
            logP[k] = m + Tr::log_(sum);
        }
    }
}

// Masked softmax + CE loss (port of the thread-0 epilogue, train mode,
// brier_aux=0, B=1): loss = -sum_{k<K} t_k * logp_k; writes probs[k_max]
// (exactly 0 for k >= K) and dlogits[k_max] (= dL/dlogP_k, 0 for k >= K).
template <typename T>
T ce_loss(const std::vector<T>& logP, const std::vector<T>& target, int K, int k_max,
          std::vector<T>& probs, std::vector<T>& dlogits) {
    using Tr = Traits<T>;
    T maxv = -Tr::INF();
    for (int k = 0; k < K; k++) maxv = Tr::fmax_(maxv, logP[k]);
    T sum = 0;
    for (int k = 0; k < K; k++) sum += Tr::exp_(logP[k] - maxv);
    T log_sum = Tr::log_(sum);
    T nll = 0;
    probs.assign(k_max, (T)0);
    dlogits.assign(k_max, (T)0);
    for (int k = 0; k < K; k++) {
        T logp = (logP[k] - maxv) - log_sum;
        probs[k] = Tr::exp_(logp);
        nll -= target[k] * logp;
        dlogits[k] = probs[k] - target[k];
    }
    return nll;
}

// Stage-1 analytic backward port: dlogits -> dmu[j], draw[j] (verbatim port
// of probit_pool_backward_kernel's math, condensed from
// tools/verify_loop14_combo.cpp).
template <typename T>
void stage1_backward(const std::vector<T>& o, const std::vector<T>& w_mu,
                     const std::vector<T>& w_tau, int K, int k_max, int d,
                     const std::vector<T>& dlogits,
                     std::vector<T>& dmu_out, std::vector<T>& draw_out) {
    using Tr = Traits<T>;
    std::vector<T> s_mu(k_max), s_raw(k_max), s_tau(k_max), s_a0(k_max),
        s_a1(k_max), s_logZ(k_max);
    for (int k = 0; k < k_max; k++)
        option_params(&o[k * d], w_mu.data(), w_tau.data(), d,
                      &s_mu[k], &s_raw[k], &s_tau[k], &s_a0[k], &s_a1[k], &s_logZ[k]);
    std::vector<T> s_logF(k_max * (PROBIT_G + 1));
    for (int j = 0; j < k_max; j++)
        for (int g = 0; g <= PROBIT_G; g++)
            s_logF[j * (PROBIT_G + 1) + g] =
                logF_entry(s_mu.data(), s_tau.data(), s_a0.data(), s_logZ.data(), j, g);
    std::vector<T> s_q(k_max * (PROBIT_G + 1));
    for (int k = 0; k < k_max; k++) {
        T m = -Tr::INF();
        for (int g = 0; g <= PROBIT_G; g++)
            m = Tr::fmax_(m, term_at(s_logF.data(), s_mu.data(), s_tau.data(),
                                     s_logZ.data(), k, g, K));
        if (m > -Tr::INF()) {
            T sum = 0;
            for (int g = 0; g <= PROBIT_G; g++) {
                T term = term_at(s_logF.data(), s_mu.data(), s_tau.data(),
                                 s_logZ.data(), k, g, K);
                s_q[k * (PROBIT_G + 1) + g] = term;
                sum += Tr::exp_(term - m);
            }
            T logP = m + Tr::log_(sum);
            for (int g = 0; g <= PROBIT_G; g++)
                s_q[k * (PROBIT_G + 1) + g] = Tr::exp_(s_q[k * (PROBIT_G + 1) + g] - logP);
        } else {
            for (int g = 0; g <= PROBIT_G; g++) s_q[k * (PROBIT_G + 1) + g] = 0;
        }
    }
    std::vector<T> s_T(PROBIT_G + 1);
    for (int g = 0; g <= PROBIT_G; g++) {
        T acc = 0;
        for (int k = 0; k < k_max; k++) acc += dlogits[k] * s_q[k * (PROBIT_G + 1) + g];
        s_T[g] = acc;
    }
    dmu_out.assign(k_max, 0);
    draw_out.assign(k_max, 0);
    for (int j = 0; j < k_max; j++) {
        T dmu = 0, dtau = 0;
        if (j < K) {
            T gj = dlogits[j];
            T mu = s_mu[j], tau = s_tau[j], a0 = s_a0[j], a1 = s_a1[j], logZ = s_logZ[j];
            T lphi_a0 = probit_logphi(a0);
            T lphi_a1 = probit_logphi(a1);
            T e_a1 = Tr::exp_(lphi_a1 - logZ);
            T e_a0Z = Tr::exp_(lphi_a0 - logZ);
            T inv_tau = (T)1.0 / tau;
            for (int g = 0; g <= PROBIT_G; g++) {
                T q_jg = s_q[j * (PROBIT_G + 1) + g];
                T gjq = gj * q_jg;
                T A_jg = s_T[g] - gjq;
                if (A_jg != (T)0.0) {
                    T z = (T)g / (T)PROBIT_G;
                    T az = (z - mu) / tau;
                    T Draw = s_logF[j * (PROBIT_G + 1) + g] + logZ;
                    T e_az = Tr::exp_(probit_logphi(az) - Draw);
                    T e_a0F = Tr::exp_(lphi_a0 - Draw);
                    T t1 = -e_az + e_a0F;
                    t1 += e_a1;
                    t1 -= e_a0Z;
                    T dlogF_dmu = t1 * inv_tau;
                    T u1 = az * e_az, u2 = a0 * e_a0F, u3 = a1 * e_a1, u4 = a0 * e_a0Z;
                    T t2 = -u1 + u2;
                    t2 += u3;
                    t2 -= u4;
                    T dlogF_dtau = t2 * inv_tau;
                    dmu += A_jg * dlogF_dmu;
                    dtau += A_jg * dlogF_dtau;
                }
                if (gjq != (T)0.0) {
                    T z = (T)g / (T)PROBIT_G;
                    T az = (z - mu) / tau;
                    T v1 = az + e_a1;
                    v1 -= e_a0Z;
                    T dlogf_dmu = v1 * inv_tau;
                    T w1 = az * az;
                    w1 -= (T)1.0;
                    T w2 = a1 * e_a1;
                    w1 += w2;
                    T w3 = a0 * e_a0Z;
                    w1 -= w3;
                    T dlogf_dtau = w1 * inv_tau;
                    dmu += gjq * dlogf_dmu;
                    dtau += gjq * dlogf_dtau;
                }
            }
        }
        dmu_out[j] = dmu;
        T sig = probit_sigmoid(s_raw[j]);
        draw_out[j] = dtau * sig;
    }
}

// ---- deterministic synthetic RNG (independent of the production Rng) ----#
struct TestRng {
    uint64_t s;
    explicit TestRng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t next_u64() {
        s ^= s >> 12; s ^= s << 25; s ^= s >> 27;
        return s * 0x2545F4914F6CDD1DULL;
    }
    double uniform() { return (double)(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        double u1 = uniform(); if (u1 < 1e-12) u1 = 1e-12;
        double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

template <typename T>
std::vector<T> rand_vec(TestRng& rng, size_t n, double scale) {
    std::vector<T> v(n);
    for (size_t i = 0; i < n; i++) v[i] = (T)(rng.normal() * scale);
    return v;
}

// ---- T1: known-answer cell forward ----#
static void test_t1_known_answer() {
    const int d = 128, rb = 32, R = 3;
    TestRng rng(1234);
    CellParams<float> Pf;
    Pf.W1 = rand_vec<float>(rng, d * rb, 0.08);
    Pf.W2 = rand_vec<float>(rng, d * rb, 0.08);
    Pf.W3 = rand_vec<float>(rng, rb * d, 0.18);
    Pf.step = rand_vec<float>(rng, R * d, 0.02);
    std::vector<float> h0 = rand_vec<float>(rng, d, 0.5);

    // (a) identity cell: W1=W2=W3=0, step=0 -> refined == raw bit-exact.
    {
        CellParams<float> P0;
        P0.W1.assign(d * rb, 0.0f); P0.W2.assign(d * rb, 0.0f);
        P0.W3.assign(rb * d, 0.0f); P0.step.assign(R * d, 0.0f);
        std::vector<float> hR, save;
        cell_forward(h0, P0, R, d, rb, hR, save);
        CHECK(hR == h0, "T1a identity cell must be bit-exact");
    }
    // (b) zero W3 + zero step -> out == 0 for any W1/W2 -> refined == raw.
    {
        CellParams<float> Pz = Pf;
        Pz.W3.assign(rb * d, 0.0f);
        Pz.step.assign(R * d, 0.0f);
        std::vector<float> hR, save;
        cell_forward(h0, Pz, R, d, rb, hR, save);
        CHECK(hR == h0, "T1b zero-W3 cell must be bit-exact identity");
    }
    // (c) zero input + W3=0 -> out == 0 at every iteration (any W1/W2), so
    // refined == the fixed-order sum of the step embeddings, bit-exact.
    {
        CellParams<float> Pz = Pf;
        Pz.W3.assign(rb * d, 0.0f);
        std::vector<float> zero(d, 0.0f), hR, save;
        cell_forward(zero, Pz, R, d, rb, hR, save);
        bool ok = true;
        for (int i = 0; i < d; i++) {
            float acc = 0.0f;
            for (int r = 0; r < R; r++) acc = acc + Pz.step[r * d + i];
            if (hR[i] != acc) ok = false;
        }
        CHECK(ok, "T1c zero-input zero-W3 cell must equal the fixed-order step sum");
    }
    // (c2) zero input, full params, R=1 -> single iteration sees h=0, so
    // out == 0 and refined == e_0 exactly.
    {
        std::vector<float> zero(d, 0.0f), hR, save;
        cell_forward(zero, Pf, 1, d, rb, hR, save);
        bool ok = true;
        for (int i = 0; i < d; i++) if (hR[i] != Pf.step[i]) ok = false;
        CHECK(ok, "T1c2 zero-input R=1 cell must equal e_0 exactly");
    }
    // (d) float port vs independent double reference (rel err small).
    {
        CellParams<double> Pd;
        Pd.W1 = rand_vec<double>(rng, d * rb, 0.08);
        Pd.W2 = rand_vec<double>(rng, d * rb, 0.08);
        Pd.W3 = rand_vec<double>(rng, rb * d, 0.18);
        Pd.step = rand_vec<double>(rng, R * d, 0.02);
        std::vector<double> h0d(d);
        for (int i = 0; i < d; i++) h0d[i] = h0[i];
        // Use the SAME values in both ports for a fair comparison.
        CellParams<double> Pd2;
        Pd2.W1.assign(Pf.W1.begin(), Pf.W1.end());
        Pd2.W2.assign(Pf.W2.begin(), Pf.W2.end());
        Pd2.W3.assign(Pf.W3.begin(), Pf.W3.end());
        Pd2.step.assign(Pf.step.begin(), Pf.step.end());
        std::vector<float> hRf, savef;
        cell_forward(h0, Pf, R, d, rb, hRf, savef);
        std::vector<double> hRd, saved;
        cell_forward(h0d, Pd2, R, d, rb, hRd, saved);
        double max_rel = 0.0;
        for (int i = 0; i < d; i++) {
            double denom = std::max(1e-12, std::fabs(hRd[i]));
            max_rel = std::max(max_rel, std::fabs((double)hRf[i] - hRd[i]) / denom);
        }
        CHECK(max_rel < 1e-4, "T1d float port vs double reference agreement");
        (void)Pd;
    }
}

// ---- T2: cell BPTT vs central finite differences (double) ----#
static void test_t2_cell_fd() {
    const int d = 128, rb = 32, R = 3;
    TestRng rng(777);
    CellParams<double> P;
    P.W1 = rand_vec<double>(rng, d * rb, 0.08);
    P.W2 = rand_vec<double>(rng, d * rb, 0.08);
    P.W3 = rand_vec<double>(rng, rb * d, 0.18);
    P.step = rand_vec<double>(rng, R * d, 0.02);
    std::vector<double> h0 = rand_vec<double>(rng, d, 0.5);
    // Loss: L = sum_i c_i*hR[i] + 0.5*sum_i q_i*hR[i]^2 (exercise more paths).
    std::vector<double> c = rand_vec<double>(rng, d, 0.3);
    std::vector<double> q = rand_vec<double>(rng, d, 0.2);

    auto loss_of = [&](const std::vector<double>& h0v, const CellParams<double>& Pv) {
        std::vector<double> hR, save;
        cell_forward(h0v, Pv, R, d, rb, hR, save);
        double L = 0.0;
        for (int i = 0; i < d; i++) L += c[i] * hR[i] + 0.5 * q[i] * hR[i] * hR[i];
        return L;
    };

    // Analytic backward with upstream grad dL/dhR = c + q*hR.
    std::vector<double> hR, fwd_save;
    cell_forward(h0, P, R, d, rb, hR, fwd_save);
    std::vector<double> do_ref(d);
    for (int i = 0; i < d; i++) do_ref[i] = c[i] + q[i] * hR[i];
    std::vector<double> do_raw, bwd_save;
    cell_backward_dh(do_ref, fwd_save, P, R, d, rb, do_raw, bwd_save);
    std::vector<int> pool_ok(1, 1);
    std::vector<double> fwd_all = fwd_save, bwd_all = bwd_save;
    std::vector<double> dw;
    cell_dw(fwd_all, bwd_all, pool_ok, 1, 1, R, d, rb, dw);

    const double eps = 1e-6;
    auto fd_check = [&](double analytic, double fp, double fm, const char* what) {
        double fd = (fp - fm) / (2 * eps);
        double denom = std::max(1.0, std::fabs(fd));
        bool ok = std::fabs(analytic - fd) <= 1e-5 * denom;
        if (!ok)
            std::printf("  T2 mismatch %s: analytic=%.10g fd=%.10g\n", what, analytic, fd);
        CHECK(ok, what);
    };

    // do_raw[i] for all i.
    for (int i = 0; i < d; i++) {
        std::vector<double> hp = h0, hm = h0;
        hp[i] += eps; hm[i] -= eps;
        fd_check(do_raw[i], loss_of(hp, P), loss_of(hm, P), "T2 do_raw");
    }
    // dW1/dW2/dW3 sampled elements; de_r all.
    const int n_w1 = d * rb, n_w3 = rb * d;
    for (int t = 0; t < 24; t++) {
        int idx = (int)(rng.uniform() * n_w1);
        CellParams<double> Pp = P, Pm = P;
        Pp.W1[idx] += eps; Pm.W1[idx] -= eps;
        fd_check(dw[idx], loss_of(h0, Pp), loss_of(h0, Pm), "T2 dW1");
        Pp = P; Pm = P;
        Pp.W2[idx] += eps; Pm.W2[idx] -= eps;
        fd_check(dw[n_w1 + idx], loss_of(h0, Pp), loss_of(h0, Pm), "T2 dW2");
    }
    for (int t = 0; t < 24; t++) {
        int idx = (int)(rng.uniform() * n_w3);
        CellParams<double> Pp = P, Pm = P;
        Pp.W3[idx] += eps; Pm.W3[idx] -= eps;
        fd_check(dw[2 * n_w1 + idx], loss_of(h0, Pp), loss_of(h0, Pm), "T2 dW3");
    }
    for (int idx = 0; idx < R * d; idx++) {
        CellParams<double> Pp = P, Pm = P;
        Pp.step[idx] += eps; Pm.step[idx] -= eps;
        fd_check(dw[2 * n_w1 + n_w3 + idx], loss_of(h0, Pp), loss_of(h0, Pm), "T2 de");
    }

    // Float port vs double port agreement on the same values.
    {
        CellParams<float> Pf;
        Pf.W1.assign(P.W1.begin(), P.W1.end());
        Pf.W2.assign(P.W2.begin(), P.W2.end());
        Pf.W3.assign(P.W3.begin(), P.W3.end());
        Pf.step.assign(P.step.begin(), P.step.end());
        std::vector<float> h0f(h0.begin(), h0.end());
        std::vector<float> hRf, savef;
        cell_forward(h0f, Pf, R, d, rb, hRf, savef);
        std::vector<float> do_reff(do_ref.begin(), do_ref.end());
        std::vector<float> do_rawf, bwd_savef;
        cell_backward_dh(do_reff, savef, Pf, R, d, rb, do_rawf, bwd_savef);
        double max_rel = 0.0;
        for (int i = 0; i < d; i++) {
            double denom = std::max(1e-12, std::fabs(do_raw[i]));
            max_rel = std::max(max_rel, std::fabs((double)do_rawf[i] - do_raw[i]) / denom);
        }
        CHECK(max_rel < 1e-3, "T2 float vs double BPTT agreement");
    }
}

// ---- T3: full refine->probit->CE chain vs finite differences (double) ----#
struct ChainFixture {
    int d = 128, rb = 32, R = 3, K = 3, k_max = 8;
    std::vector<double> o_raw;   // [k_max][d], zero for k >= K
    std::vector<double> w_mu, w_tau;
    CellParams<double> P;
    std::vector<double> target;  // [K]
};

static double chain_loss(const ChainFixture& F, const std::vector<double>& o_raw,
                         const std::vector<double>& w_mu, const std::vector<double>& w_tau,
                         const CellParams<double>& P) {
    // Refine every k < k_max row (device behavior; k >= K rows start at 0).
    std::vector<double> o_ref((size_t)F.k_max * F.d);
    for (int k = 0; k < F.k_max; k++) {
        std::vector<double> h0(&o_raw[k * F.d], &o_raw[k * F.d] + F.d);
        std::vector<double> hR, save;
        cell_forward(h0, P, F.R, F.d, F.rb, hR, save);
        std::copy(hR.begin(), hR.end(), &o_ref[k * F.d]);
    }
    std::vector<double> logP;
    forward_logP(o_ref, w_mu, w_tau, F.K, F.k_max, F.d, logP);
    std::vector<double> probs, dlogits;
    return ce_loss(logP, F.target, F.K, F.k_max, probs, dlogits);
}

static void test_t3_full_chain_fd() {
    ChainFixture F;
    TestRng rng(4242);
    F.o_raw.assign((size_t)F.k_max * F.d, 0.0);
    for (int k = 0; k < F.K; k++)
        for (int i = 0; i < F.d; i++) F.o_raw[k * F.d + i] = rng.normal() * 0.5;
    F.w_mu = rand_vec<double>(rng, F.d, 0.3);
    F.w_tau = rand_vec<double>(rng, F.d, 0.3);
    F.P.W1 = rand_vec<double>(rng, F.d * F.rb, 0.08);
    F.P.W2 = rand_vec<double>(rng, F.d * F.rb, 0.08);
    F.P.W3 = rand_vec<double>(rng, F.rb * F.d, 0.18);
    F.P.step = rand_vec<double>(rng, F.R * F.d, 0.02);
    F.target.assign(F.K, 0.0);
    double tsum = 0.0;
    for (int k = 0; k < F.K; k++) { F.target[k] = rng.uniform() + 0.05; tsum += F.target[k]; }
    for (int k = 0; k < F.K; k++) F.target[k] /= tsum;

    // Analytic full-chain backward.
    std::vector<double> o_ref((size_t)F.k_max * F.d);
    std::vector<std::vector<double>> fwd_saves(F.k_max), bwd_saves(F.k_max), do_raws(F.k_max);
    for (int k = 0; k < F.k_max; k++) {
        std::vector<double> h0(&F.o_raw[k * F.d], &F.o_raw[k * F.d] + F.d);
        std::vector<double> hR;
        cell_forward(h0, F.P, F.R, F.d, F.rb, hR, fwd_saves[k]);
        std::copy(hR.begin(), hR.end(), &o_ref[k * F.d]);
    }
    std::vector<double> logP;
    forward_logP(o_ref, F.w_mu, F.w_tau, F.K, F.k_max, F.d, logP);
    std::vector<double> probs, dlogits;
    ce_loss(logP, F.target, F.K, F.k_max, probs, dlogits);
    std::vector<double> dmu, draw;
    stage1_backward(o_ref, F.w_mu, F.w_tau, F.K, F.k_max, F.d, dlogits, dmu, draw);
    // do_ref per row, BPTT per row, dw over the batch (B=1, k_max rows).
    std::vector<double> fwd_all, bwd_all;
    for (int k = 0; k < F.k_max; k++) {
        std::vector<double> do_ref_row;
        grad_o_port(dmu, draw, k, F.w_mu, F.w_tau, F.d, do_ref_row);
        cell_backward_dh(do_ref_row, fwd_saves[k], F.P, F.R, F.d, F.rb,
                         do_raws[k], bwd_saves[k]);
        fwd_all.insert(fwd_all.end(), fwd_saves[k].begin(), fwd_saves[k].end());
        bwd_all.insert(bwd_all.end(), bwd_saves[k].begin(), bwd_saves[k].end());
    }
    std::vector<int> pool_ok(1, 1);
    std::vector<double> dw;
    cell_dw(fwd_all, bwd_all, pool_ok, 1, F.k_max, F.R, F.d, F.rb, dw);
    // Incumbent shared-map grads on the REFINED pool.
    std::vector<double> dw_mu(F.d, 0.0), dw_tau(F.d, 0.0);
    for (int k = 0; k < F.K; k++)
        for (int i = 0; i < F.d; i++) {
            dw_mu[i] += dmu[k] * o_ref[k * F.d + i];
            dw_tau[i] += draw[k] * o_ref[k * F.d + i];
        }

    const double eps = 1e-6;
    int fd_count = 0;
    auto fd_check = [&](double analytic, double fp, double fm, const char* what) {
        double fd = (fp - fm) / (2 * eps);
        double denom = std::max(1.0, std::fabs(fd));
        bool ok = std::fabs(analytic - fd) <= 2e-5 * denom;
        if (!ok)
            std::printf("  T3 mismatch %s: analytic=%.10g fd=%.10g\n", what, analytic, fd);
        CHECK(ok, what);
        fd_count++;
    };

    // o_raw[k][i] for k < K (all); k >= K must be exactly zero gradient.
    for (int k = 0; k < F.K; k++) {
        for (int i = 0; i < F.d; i += 7) {
            std::vector<double> op = F.o_raw, om = F.o_raw;
            op[k * F.d + i] += eps; om[k * F.d + i] -= eps;
            fd_check(do_raws[k][i],
                     chain_loss(F, op, F.w_mu, F.w_tau, F.P),
                     chain_loss(F, om, F.w_mu, F.w_tau, F.P), "T3 do_raw");
        }
    }
    for (int k = F.K; k < F.k_max; k++) {
        for (int i = 0; i < F.d; i += 31) {
            CHECK(do_raws[k][i] == 0.0, "T3 masked-K do_raw must be exactly 0");
            std::vector<double> op = F.o_raw, om = F.o_raw;
            op[k * F.d + i] += eps; om[k * F.d + i] -= eps;
            double fp = chain_loss(F, op, F.w_mu, F.w_tau, F.P);
            double fm = chain_loss(F, om, F.w_mu, F.w_tau, F.P);
            CHECK(std::fabs(fp - fm) < 1e-12, "T3 masked-K loss must not depend on k>=K rows");
        }
    }
    // w_mu / w_tau (sampled) via the incumbent map grads.
    for (int i = 0; i < F.d; i += 11) {
        std::vector<double> wp = F.w_mu, wm = F.w_mu;
        wp[i] += eps; wm[i] -= eps;
        fd_check(dw_mu[i], chain_loss(F, F.o_raw, wp, F.w_tau, F.P),
                 chain_loss(F, F.o_raw, wm, F.w_tau, F.P), "T3 dw_mu");
        std::vector<double> tp = F.w_tau, tm = F.w_tau;
        tp[i] += eps; tm[i] -= eps;
        fd_check(dw_tau[i], chain_loss(F, F.o_raw, F.w_mu, tp, F.P),
                 chain_loss(F, F.o_raw, F.w_mu, tm, F.P), "T3 dw_tau");
    }
    // W1/W2/W3 sampled + step (all) via the cell dw tail.
    const int n_w1 = F.d * F.rb, n_w3 = F.rb * F.d;
    for (int t = 0; t < 16; t++) {
        int idx = (int)(rng.uniform() * n_w1);
        CellParams<double> Pp = F.P, Pm = F.P;
        Pp.W1[idx] += eps; Pm.W1[idx] -= eps;
        fd_check(dw[idx], chain_loss(F, F.o_raw, F.w_mu, F.w_tau, Pp),
                 chain_loss(F, F.o_raw, F.w_mu, F.w_tau, Pm), "T3 dW1");
        Pp = F.P; Pm = F.P;
        Pp.W2[idx] += eps; Pm.W2[idx] -= eps;
        fd_check(dw[n_w1 + idx], chain_loss(F, F.o_raw, F.w_mu, F.w_tau, Pp),
                 chain_loss(F, F.o_raw, F.w_mu, F.w_tau, Pm), "T3 dW2");
    }
    for (int t = 0; t < 16; t++) {
        int idx = (int)(rng.uniform() * n_w3);
        CellParams<double> Pp = F.P, Pm = F.P;
        Pp.W3[idx] += eps; Pm.W3[idx] -= eps;
        fd_check(dw[2 * n_w1 + idx], chain_loss(F, F.o_raw, F.w_mu, F.w_tau, Pp),
                 chain_loss(F, F.o_raw, F.w_mu, F.w_tau, Pm), "T3 dW3");
    }
    for (int idx = 0; idx < F.R * F.d; idx += 5) {
        CellParams<double> Pp = F.P, Pm = F.P;
        Pp.step[idx] += eps; Pm.step[idx] -= eps;
        fd_check(dw[2 * n_w1 + n_w3 + idx], chain_loss(F, F.o_raw, F.w_mu, F.w_tau, Pp),
                 chain_loss(F, F.o_raw, F.w_mu, F.w_tau, Pm), "T3 de");
    }
    std::printf("T3 full-chain FD checks: %d\n", fd_count);
}

// ---- T4: masked K cases ----#
static void test_t4_masked_k() {
    const int d = 128, rb = 32, R = 3;
    TestRng rng(99);
    CellParams<double> P;
    P.W1 = rand_vec<double>(rng, d * rb, 0.08);
    P.W2 = rand_vec<double>(rng, d * rb, 0.08);
    P.W3 = rand_vec<double>(rng, rb * d, 0.18);
    P.step = rand_vec<double>(rng, R * d, 0.02);
    std::vector<double> w_mu = rand_vec<double>(rng, d, 0.3);
    std::vector<double> w_tau = rand_vec<double>(rng, d, 0.3);

    // K=1: single option -> softmax over one logit -> p_1 == 1 exactly.
    {
        int K = 1, k_max = 8;
        std::vector<double> o_raw((size_t)k_max * d, 0.0);
        for (int i = 0; i < d; i++) o_raw[i] = rng.normal() * 0.5;
        std::vector<double> o_ref((size_t)k_max * d);
        for (int k = 0; k < k_max; k++) {
            std::vector<double> h0(&o_raw[k * d], &o_raw[k * d] + d), hR, save;
            cell_forward(h0, P, R, d, rb, hR, save);
            std::copy(hR.begin(), hR.end(), &o_ref[k * d]);
        }
        std::vector<double> logP;
        forward_logP(o_ref, w_mu, w_tau, K, k_max, d, logP);
        std::vector<double> target(1, 1.0), probs, dlogits;
        double L = ce_loss(logP, target, K, k_max, probs, dlogits);
        CHECK(std::fabs(probs[0] - 1.0) < 1e-12, "T4 K=1 prob must be 1");
        CHECK(std::fabs(L) < 1e-12, "T4 K=1 loss must be ~0");
        for (int k = 1; k < k_max; k++) CHECK(probs[k] == 0.0, "T4 probs beyond K exactly 0");
        CHECK(std::isfinite(logP[0]), "T4 K=1 logP finite");
    }
    // K=3 < k_max=8: rows sum to 1 over first K; beyond K exactly 0.
    {
        int K = 3, k_max = 8;
        std::vector<double> o_raw((size_t)k_max * d, 0.0);
        for (int k = 0; k < K; k++)
            for (int i = 0; i < d; i++) o_raw[k * d + i] = rng.normal() * 0.5;
        std::vector<double> o_ref((size_t)k_max * d);
        for (int k = 0; k < k_max; k++) {
            std::vector<double> h0(&o_raw[k * d], &o_raw[k * d] + d), hR, save;
            cell_forward(h0, P, R, d, rb, hR, save);
            std::copy(hR.begin(), hR.end(), &o_ref[k * d]);
        }
        std::vector<double> logP;
        forward_logP(o_ref, w_mu, w_tau, K, k_max, d, logP);
        std::vector<double> target = {0.2, 0.3, 0.5}, probs, dlogits;
        ce_loss(logP, target, K, k_max, probs, dlogits);
        double sum = 0.0;
        for (int k = 0; k < K; k++) sum += probs[k];
        CHECK(std::fabs(sum - 1.0) < 1e-12, "T4 row sums to 1 over first K");
        for (int k = K; k < k_max; k++) {
            CHECK(probs[k] == 0.0, "T4 probs beyond K exactly 0");
            CHECK(dlogits[k] == 0.0, "T4 dlogits beyond K exactly 0");
        }
    }
    // pool_ok=0 gating: the refinement is skipped for non-pooled rows (the
    // device kernels return early); the port mirrors the gate and must not
    // produce NaN when the row is skipped.
    {
        std::vector<int> pool_ok = {0, 1};
        std::vector<double> fwd_all, bwd_all;
        // Row 0 skipped (pool_ok=0): no saves; row 1 processed.
        std::vector<double> h0 = rand_vec<double>(rng, d, 0.5), hR, save;
        cell_forward(h0, P, R, d, rb, hR, save);
        fwd_all.insert(fwd_all.end(), save.begin(), save.end());  // row 1 block
        std::vector<double> do_ref = rand_vec<double>(rng, d, 0.1), do_raw, bsave;
        cell_backward_dh(do_ref, save, P, R, d, rb, do_raw, bsave);
        bwd_all.insert(bwd_all.end(), bsave.begin(), bsave.end());
        // dw over B=2, k_max=1 with pool_ok={0,1}: only row 1 contributes.
        // Build a 2-row layout: row 0 block = zeros (never read due to gate).
        const int fwd_stride = 2 * d + 3 * rb, bwd_stride = d + 2 * rb;
        std::vector<double> fwd2((size_t)2 * R * fwd_stride, 0.0);
        std::vector<double> bwd2((size_t)2 * R * bwd_stride, 0.0);
        std::copy(fwd_all.begin(), fwd_all.end(), fwd2.begin() + (size_t)1 * R * fwd_stride);
        std::copy(bwd_all.begin(), bwd_all.end(), bwd2.begin() + (size_t)1 * R * bwd_stride);
        std::vector<double> dw_gated, dw_ungated;
        cell_dw(fwd2, bwd2, pool_ok, 2, 1, R, d, rb, dw_gated);
        std::vector<int> pool_ok_all = {1, 1};
        cell_dw(fwd2, bwd2, pool_ok_all, 2, 1, R, d, rb, dw_ungated);
        // Gated result must equal the single-row contribution (row 0 zeros
        // would contribute 0 anyway, but the gate must skip cleanly).
        bool finite = true;
        for (double v : dw_gated) if (!std::isfinite(v)) finite = false;
        CHECK(finite, "T4 gated dw finite");
        bool same = true;
        for (size_t i = 0; i < dw_gated.size(); i++)
            if (dw_gated[i] != dw_ungated[i]) same = false;
        CHECK(same, "T4 pool_ok=0 row contributes exactly 0 (gate consistent)");
    }
}

// ---- T5: deterministic repeat (float port bit-identity) ----#
static void test_t5_determinism() {
    const int d = 128, rb = 32, R = 3, k_max = 4, B = 2;
    TestRng rng(31337);
    CellParams<float> P;
    P.W1 = rand_vec<float>(rng, d * rb, 0.08);
    P.W2 = rand_vec<float>(rng, d * rb, 0.08);
    P.W3 = rand_vec<float>(rng, rb * d, 0.18);
    P.step = rand_vec<float>(rng, R * d, 0.02);

    auto run_once = [&](std::vector<float>& out_all) {
        out_all.clear();
        std::vector<float> fwd_all, bwd_all, do_raw_all;
        std::vector<int> pool_ok = {1, 1};
        for (int b = 0; b < B; b++) {
            for (int k = 0; k < k_max; k++) {
                std::vector<float> h0 = rand_vec<float>(rng, d, 0.5);
                std::vector<float> hR, save;
                cell_forward(h0, P, R, d, rb, hR, save);
                fwd_all.insert(fwd_all.end(), save.begin(), save.end());
                std::vector<float> do_ref = rand_vec<float>(rng, d, 0.1);
                std::vector<float> do_raw, bsave;
                cell_backward_dh(do_ref, save, P, R, d, rb, do_raw, bsave);
                bwd_all.insert(bwd_all.end(), bsave.begin(), bsave.end());
                do_raw_all.insert(do_raw_all.end(), do_raw.begin(), do_raw.end());
                out_all.insert(out_all.end(), hR.begin(), hR.end());
            }
        }
        std::vector<float> dw;
        cell_dw(fwd_all, bwd_all, pool_ok, B, k_max, R, d, rb, dw);
        out_all.insert(out_all.end(), do_raw_all.begin(), do_raw_all.end());
        out_all.insert(out_all.end(), dw.begin(), dw.end());
    };
    // Two runs with the same seed sequence must be bit-identical.
    TestRng rng_a(31337), rng_b(31337);
    std::vector<float> out_a, out_b;
    // run_once consumes rng; reset by re-seeding inside lambdas is complex,
    // so instead run the same fixed inputs twice.
    std::vector<float> h0 = rand_vec<float>(rng, d, 0.5);
    std::vector<float> do_ref = rand_vec<float>(rng, d, 0.1);
    auto run_fixed = [&](std::vector<float>& out) {
        out.clear();
        std::vector<float> hR, save, do_raw, bsave;
        cell_forward(h0, P, R, d, rb, hR, save);
        cell_backward_dh(do_ref, save, P, R, d, rb, do_raw, bsave);
        std::vector<int> pool_ok = {1};
        std::vector<float> dw;
        cell_dw(save, bsave, pool_ok, 1, 1, R, d, rb, dw);
        out.insert(out.end(), hR.begin(), hR.end());
        out.insert(out.end(), do_raw.begin(), do_raw.end());
        out.insert(out.end(), dw.begin(), dw.end());
    };
    std::vector<float> o1, o2;
    run_fixed(o1);
    run_fixed(o2);
    CHECK(o1 == o2, "T5 deterministic repeat must be bit-identical");
    CHECK(!o1.empty(), "T5 output non-empty");
    (void)rng_a; (void)rng_b; (void)run_once;
}

// ---- T6: finiteness on extreme inputs ----#
static void test_t6_finiteness() {
    const int d = 128, rb = 32, R = 3, K = 3, k_max = 8;
    TestRng rng(5150);
    CellParams<double> P;
    P.W1 = rand_vec<double>(rng, d * rb, 0.08);
    P.W2 = rand_vec<double>(rng, d * rb, 0.08);
    P.W3 = rand_vec<double>(rng, rb * d, 0.18);
    P.step = rand_vec<double>(rng, R * d, 0.02);
    std::vector<double> w_mu = rand_vec<double>(rng, d, 0.3);
    std::vector<double> w_tau = rand_vec<double>(rng, d, 0.3);
    const double scales[] = {1e-6, 1.0, 1e3, 1e6};
    for (double sc : scales) {
        std::vector<double> o_raw((size_t)k_max * d, 0.0);
        for (int k = 0; k < K; k++)
            for (int i = 0; i < d; i++) o_raw[k * d + i] = rng.normal() * sc;
        std::vector<double> o_ref((size_t)k_max * d);
        bool finite = true;
        for (int k = 0; k < k_max; k++) {
            std::vector<double> h0(&o_raw[k * d], &o_raw[k * d] + d), hR, save;
            cell_forward(h0, P, R, d, rb, hR, save);
            for (double v : hR) if (!std::isfinite(v)) finite = false;
            std::copy(hR.begin(), hR.end(), &o_ref[k * d]);
        }
        CHECK(finite, "T6 refined vectors finite at all scales");
        std::vector<double> logP;
        forward_logP(o_ref, w_mu, w_tau, K, k_max, d, logP);
        std::vector<double> target = {0.2, 0.3, 0.5}, probs, dlogits;
        ce_loss(logP, target, K, k_max, probs, dlogits);
        bool probs_finite = true;
        double sum = 0.0;
        for (int k = 0; k < K; k++) {
            if (!std::isfinite(probs[k])) probs_finite = false;
            sum += probs[k];
        }
        CHECK(probs_finite, "T6 probs finite at all scales");
        CHECK(std::fabs(sum - 1.0) < 1e-9, "T6 probs sum to 1 at all scales");
    }
}

// ---- T7: layout / identity / derivation on the real host headers ----#
static ModelConfig make_cfg(int vocab_size, int d, int k_max) {
    ModelConfig cfg;
    cfg.vocab_size = vocab_size;
    cfg.d_model = d;
    cfg.n_heads = 4;
    cfg.n_layers = 4;
    cfg.d_ff = 512;
    cfg.k_max = k_max;
    cfg.max_seq_len = 256;
    cfg.pad_id = 0;
    cfg.sep_id = 1;
    cfg.decide_id = 2;
    cfg.vocab_sha256 = std::string(64, 'a');
    cfg.option_roles.role_image_sha256 = std::string(64, 'b');
    cfg.a1_pool = 1;
    return cfg;
}

static void test_t7_layout_derivation() {
    const int V = 49, d = 128, k_max = 8;
    ModelConfig cfg0 = make_cfg(V, d, k_max);
    cfg0.a1_iterative = 0;
    ModelConfig cfg3 = cfg0;
    cfg3.a1_iterative = 3;

    const auto lay0 = param_init::compute_layout(cfg0);
    const auto lay3 = param_init::compute_layout(cfg3);

    // R=0: incumbent v1 payload, sentinels, no tail.
    {
        const std::string p0 = param_init::layout_identity_payload(lay0);
        CHECK(p0.rfind("m5-host-parameter-layout-v1\n", 0) == 0, "T7 R=0 payload is v1");
        CHECK(p0.find("off_it_W1") == std::string::npos, "T7 R=0 payload has no iterative lines");
        CHECK(lay0.iterative_R == 0 && lay0.off_it_W1 == -1, "T7 R=0 sentinels");
        CHECK(param_init::layout_identity_payload(lay0) == p0, "T7 R=0 payload deterministic");
    }
    // R=3: versioned v2 payload, tail geometry, Arm E envelope.
    {
        const std::string p3 = param_init::layout_identity_payload(lay3);
        CHECK(p3.rfind("m5-host-parameter-layout-v2\n", 0) == 0, "T7 R=3 payload is v2");
        CHECK(p3.find("off_it_W1=") != std::string::npos, "T7 v2 payload binds off_it_W1");
        CHECK(p3.find("it_R=3\n") != std::string::npos, "T7 v2 payload binds it_R=3");
        CHECK(lay3.num_params - lay0.num_params == 3 * d * 32 + 3 * d,
              "T7 Arm E envelope delta == 12,672 at d=128,R=3");
        CHECK(lay3.num_params - lay0.num_params == 12672, "T7 exact envelope 12672");
        CHECK(lay3.off_it_W1 == lay0.num_params, "T7 tail starts at incumbent num_params");
        CHECK(lay3.off_it_W2 == lay3.off_it_W1 + d * 32, "T7 W2 offset");
        CHECK(lay3.off_it_W3 == lay3.off_it_W2 + d * 32, "T7 W3 offset");
        CHECK(lay3.off_it_step == lay3.off_it_W3 + 32 * d, "T7 step offset");
        CHECK(lay3.num_params == lay3.off_it_step + 3 * d, "T7 num_params tail end");
        CHECK(param_init::layout_sha256(lay3) != param_init::layout_sha256(lay0),
              "T7 layout SHA differs between R=0 and R=3");
        // Incumbent offsets identical between the two layouts.
        iterative_readout::verify_iterative_layout_append(lay0, lay3, d, 3);
        CHECK(true, "T7 verify_iterative_layout_append passes on valid pair");
    }
    // Marker/payload consistency regression (lead ruling 2026-12-27): the
    // startup payload-version marker printed by train/infer is derived from
    // param_init::layout_payload_version, so it must equal the actual payload
    // version at BOTH R=0 (v1) and R=3 (v2).
    {
        CHECK(param_init::layout_payload_version(lay0) == "m5-host-parameter-layout-v1",
              "T7 marker helper returns v1 at R=0");
        CHECK(param_init::layout_payload_version(lay3) == "m5-host-parameter-layout-v2",
              "T7 marker helper returns v2 at R=3 (R=3 marker regression)");
        const std::string p0 = param_init::layout_identity_payload(lay0);
        const std::string p3 = param_init::layout_identity_payload(lay3);
        CHECK(p0.rfind(param_init::layout_payload_version(lay0) + "\n", 0) == 0,
              "T7 R=0 payload first line equals the marker version");
        CHECK(p3.rfind(param_init::layout_payload_version(lay3) + "\n", 0) == 0,
              "T7 R=3 payload first line equals the marker version (R=3 regression)");
    }
    // From-scratch fills: incumbent prefix bit-identical between R=0 and R=3.
    std::vector<float> hp0, hp3;
    param_init::fill_host_params(cfg0, lay0, 42, hp0);
    param_init::fill_host_params(cfg3, lay3, 42, hp3);
    {
        CHECK(hp0.size() == (size_t)lay0.num_params, "T7 R=0 fill size");
        CHECK(hp3.size() == (size_t)lay3.num_params, "T7 R=3 fill size");
        bool prefix_same = std::memcmp(hp0.data(), hp3.data(),
                                       (size_t)lay0.num_params * sizeof(float)) == 0;
        CHECK(prefix_same, "T7 incumbent prefix bit-identical between R=0 and R=3 fills");
        bool tail_nonzero = false;
        for (int i = lay3.off_it_W1; i < lay3.num_params; i++)
            if (hp3[i] != 0.0f) tail_nonzero = true;
        CHECK(tail_nonzero, "T7 iterative tail fresh-init non-zero");
    }

    // Derivation roundtrip on a synthetic incumbent checkpoint.
    const auto ctx0 = param_init::checkpoint_context_from_layout(cfg0, lay0);
    const auto ctx3 = param_init::checkpoint_context_from_layout(cfg3, lay3);
    const std::vector<uint8_t> src_bytes = option_roles_detail::encode_checkpoint(
        ctx0, hp0.data(), (size_t)lay0.num_params * sizeof(float));
    const uint64_t derive_seed = 777;
    iterative_readout::DeriveResult res;
    bool derived_ok = true;
    try {
        res = iterative_readout::derive_checkpoint(src_bytes, ctx0, cfg3, derive_seed);
    } catch (const std::exception& e) {
        derived_ok = false;
        std::printf("  T7 derive threw: %s\n", e.what());
    }
    CHECK(derived_ok, "T7 derive succeeds on valid input");
    if (derived_ok) {
        CHECK(res.num_params_src == (uint64_t)lay0.num_params, "T7 derive src num_params");
        CHECK(res.num_params_tgt == (uint64_t)lay3.num_params, "T7 derive tgt num_params");
        CHECK(res.copied_prefix_floats == (uint64_t)lay0.num_params, "T7 copied prefix count");
        CHECK(res.fresh_tail_floats == 12672, "T7 fresh tail count == 12672");
        CHECK(res.source_identity != res.target_identity, "T7 identities differ");
        CHECK(res.source_layout_sha != res.target_layout_sha, "T7 layout SHAs differ");
        CHECK(iterative_readout::derived_decode_status(res.bytes, ctx3),
              "T7 derived decodes under target ctx");
        CHECK(!iterative_readout::derived_decode_status(res.bytes, ctx0),
              "T7 derived FAILS to decode under source ctx (fail closed)");
        CHECK(iterative_readout::derived_decode_status(src_bytes, ctx0),
              "T7 source bytes unchanged (still decode under source ctx)");
        // Prefix bit-exact + tail == dedicated-stream fresh init.
        const auto payload = option_roles_detail::decode_checkpoint(res.bytes, ctx3);
        const float* tp = (const float*)payload.data;
        CHECK(std::memcmp(tp, hp0.data(), (size_t)lay0.num_params * sizeof(float)) == 0,
              "T7 derived prefix bit-exact vs source params");
        std::vector<float> tail_expect(12672);
        {
            Rng rng(derive_seed);
            param_init::draw_iterative_params(rng, tail_expect.data(), d, 3);
        }
        CHECK(std::memcmp(tp + lay3.off_it_W1, tail_expect.data(),
                          12672 * sizeof(float)) == 0,
              "T7 derived tail == draw_iterative_params(Rng(derive_seed)) bit-exact");
        // Cross fail-closed: R=3 checkpoint must not load into an R=0 model
        // context and vice versa (identity + num_params mismatch).
        CHECK(!iterative_readout::derived_decode_status(src_bytes, ctx3),
              "T7 R=0 checkpoint FAILS to decode under R=3 ctx");
    }

    // Fail-closed negatives (each must throw).
    auto expect_throw = [&](const char* what, auto&& fn) {
        bool threw = false;
        try { fn(); } catch (const std::exception&) { threw = true; }
        CHECK(threw, what);
    };
    // wrong mode: target R != 3
    expect_throw("T7 neg: target R=1 rejected", [&] {
        ModelConfig bad = cfg3; bad.a1_iterative = 1;
        iterative_readout::derive_checkpoint(src_bytes, ctx0, bad, derive_seed);
    });
    expect_throw("T7 neg: target R=3 without a1_pool rejected", [&] {
        ModelConfig bad = cfg3; bad.a1_pool = 0;
        iterative_readout::derive_checkpoint(src_bytes, ctx0, bad, derive_seed);
    });
    // wrong geometry: d_model mismatch (source ctx bound to d=128 layout)
    expect_throw("T7 neg: geometry mismatch rejected", [&] {
        ModelConfig bad = make_cfg(V, 256, k_max);
        bad.a1_iterative = 3;
        iterative_readout::derive_checkpoint(src_bytes, ctx0, bad, derive_seed);
    });
    // wrong vocab / role image
    expect_throw("T7 neg: vocab SHA mismatch rejected", [&] {
        ModelConfig bad = cfg3; bad.vocab_sha256 = std::string(64, 'c');
        iterative_readout::derive_checkpoint(src_bytes, ctx0, bad, derive_seed);
    });
    expect_throw("T7 neg: role image mismatch rejected", [&] {
        ModelConfig bad = cfg3; bad.option_roles.role_image_sha256 = std::string(64, 'd');
        iterative_readout::derive_checkpoint(src_bytes, ctx0, bad, derive_seed);
    });
    // wrong layout: source ctx claims the R=3 layout (already-iterative source)
    expect_throw("T7 neg: already-iterative source layout rejected", [&] {
        auto bad_ctx = ctx0;
        bad_ctx.layout_sha256 = param_init::layout_sha256(lay3);
        bad_ctx.num_params = (uint64_t)lay3.num_params;
        iterative_readout::derive_checkpoint(src_bytes, bad_ctx, cfg3, derive_seed);
    });
    // wrong identity version (V1 source)
    expect_throw("T7 neg: V1 source context rejected", [&] {
        auto bad_ctx = ctx0;
        bad_ctx.identity_version = 1;
        iterative_readout::derive_checkpoint(src_bytes, bad_ctx, cfg3, derive_seed);
    });
    // wrong num_params in source ctx
    expect_throw("T7 neg: source num_params mismatch rejected", [&] {
        auto bad_ctx = ctx0;
        bad_ctx.num_params += 4;
        iterative_readout::derive_checkpoint(src_bytes, bad_ctx, cfg3, derive_seed);
    });
    // truncated source bytes
    expect_throw("T7 neg: truncated source checkpoint rejected", [&] {
        std::vector<uint8_t> trunc(src_bytes.begin(), src_bytes.end() - 64);
        iterative_readout::derive_checkpoint(trunc, ctx0, cfg3, derive_seed);
    });
    // corrupted source identity (flip a header byte)
    expect_throw("T7 neg: corrupted source identity rejected", [&] {
        std::vector<uint8_t> corrupt = src_bytes;
        corrupt[20] ^= 0xFF;
        iterative_readout::derive_checkpoint(corrupt, ctx0, cfg3, derive_seed);
    });
    // verify_iterative_layout_append rejects a shifted incumbent offset
    expect_throw("T7 neg: shifted incumbent offset rejected", [&] {
        auto bad = lay3;
        bad.off_head = lay3.off_head + 1;
        iterative_readout::verify_iterative_layout_append(lay0, bad, d, 3);
    });
}

// ---- T8: mode validation negatives ----#
static void test_t8_mode_validation() {
    auto expect_throw = [&](const char* what, int R, int a1_pool) {
        ModelConfig cfg;
        cfg.a1_iterative = R;
        cfg.a1_pool = a1_pool;
        bool threw = false;
        try { validate_a1_iterative_config(cfg); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, what);
    };
    expect_throw("T8 R=-1 rejected", -1, 1);
    expect_throw("T8 R=1 rejected", 1, 1);
    expect_throw("T8 R=2 rejected", 2, 1);
    expect_throw("T8 R=4 rejected", 4, 1);
    expect_throw("T8 R=3 without a1_pool rejected", 3, 0);
    // Valid modes pass.
    for (int R : {0, 3}) {
        for (int pool : {0, 1}) {
            if (R == 3 && pool == 0) continue;
            ModelConfig cfg;
            cfg.a1_iterative = R;
            cfg.a1_pool = pool;
            bool ok = true;
            try { validate_a1_iterative_config(cfg); }
            catch (const std::invalid_argument&) { ok = false; }
            CHECK(ok, "T8 valid mode accepted");
        }
    }
    // compute_layout enforces the same rule (single choke point).
    {
        ModelConfig cfg = make_cfg(49, 128, 8);
        cfg.a1_iterative = 2;
        bool threw = false;
        try { param_init::compute_layout(cfg); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw, "T8 compute_layout rejects R=2");
    }
}

int main() {
    test_t1_known_answer();
    test_t2_cell_fd();
    test_t3_full_chain_fd();
    test_t4_masked_k();
    test_t5_determinism();
    test_t6_finiteness();
    test_t7_layout_derivation();
    test_t8_mode_validation();
    std::printf("ITERATIVE_CPU_TEST %s checks=%d failures=%d\n",
                g_failures == 0 ? "OK" : "FAIL", g_checks, g_failures);
    if (g_failures == 0) std::printf("ITERATIVE_CPU_TEST_OK checks=%d\n", g_checks);
    return g_failures == 0 ? 0 : 1;
}
