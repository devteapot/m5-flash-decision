// tools/verify_loop14_combo.cpp — CPU validation for the loop14 gem-choice
// combo (probit quadrature aggregation on loop13-A pooled option vectors).
//
// Ports the EXACT device math from src/model.cu (probit_logPhi,
// probit_logPhiDiff, probit_logphi, probit_softplus, probit_sigmoid,
// probit_option_params_shared, probit_logF_entry, probit_term, the forward
// logsumexp, the stage-1 analytic backward, and the stage-2/3 chain to
// o_k / w_mu / w_tau) as a template instantiable in float (kernel-faithful)
// and double (FD reference).
//
// Tests:
//   A. Quadrature vs stored targets: true mu/tau (extracted from the val text
//      by verify_loop14_combo_prep.py) through the float32 port must reproduce
//      the stored G=4096 float64 targets (prepare.py) to small KL.
//   B. Analytic backward vs central finite differences (double): dL/dmu_j,
//      dL/draw_j from the stage-1 port, then the full chain dL/do_k[i],
//      dL/dw_mu[i], dL/dw_tau[i] (stage-2/3 formulas) vs FD of the loss.
//   C. float32 port vs float64 port forward agreement (logP rel diff).
//   D. Pool/scatter adjoint identity: <pool(x), g> == <x, scatter(g)>.
//
// Build: g++ -O2 -std=c++17 -o /tmp/verify_loop14 tools/verify_loop14_combo.cpp -lm
// Run:   /tmp/verify_loop14 /tmp/loop14_val_stats.bin

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <algorithm>

// ---- scalar traits: float instantiation mirrors the CUDA device code ----#
template <typename T> struct Traits;
template <> struct Traits<float> {
    static float erfc_(float x) { return ::erfcf(x); }
    static float log_(float x) { return ::logf(x); }
    static float exp_(float x) { return ::expf(x); }
    static float log1p_(float x) { return ::log1pf(x); }
    static float fabs_(float x) { return ::fabsf(x); }
    static float fmax_(float a, float b) { return ::fmaxf(a, b); }
    static float fma_(float a, float b, float c) { return ::fmaf(a, b, c); }
    static float INF() { return INFINITY; }
};
template <> struct Traits<double> {
    static double erfc_(double x) { return ::erfc(x); }
    static double log_(double x) { return ::log(x); }
    static double exp_(double x) { return ::exp(x); }
    static double log1p_(double x) { return ::log1p(x); }
    static double fabs_(double x) { return ::fabs(x); }
    static double fmax_(double a, double b) { return std::max(a, b); }
    static double fma_(double a, double b, double c) { return ::fma(a, b, c); }
    static double INF() { return INFINITY; }
};

static constexpr int PROBIT_G = 256;
template <typename T> static constexpr T TAU_FLOOR = (T)0.02;
template <typename T> static constexpr T LOG_SQRT_2PI = (T)0.91893853;
template <typename T> static constexpr T INV_SQRT2 = (T)0.70710678;
template <typename T> static constexpr T LOGW_BASE = (T)-6.6437898;
template <typename T> static constexpr T LOG2C = (T)0.69314718;
template <typename T> static constexpr T LOG4C = (T)1.3862944;

// ---- verbatim ports of the device functions (src/model.cu) ----#
template <typename T>
T probit_logPhi(T x) {
    using Tr = Traits<T>;
    if (x >= (T)-12.0) {
        T t = -x * INV_SQRT2<T>;
        T v = (T)0.5 * Tr::erfc_(t);
        return Tr::log_(v);
    }
    T x2 = x * x;
    T inv2 = (T)1.0 / x2;
    T i2 = inv2 * inv2;
    T i3 = i2 * inv2;
    T i4 = i2 * i2;
    T corr = (T)1.0 - inv2;
    corr = Tr::fma_((T)3.0, i2, corr);
    corr = Tr::fma_((T)-15.0, i3, corr);
    corr = Tr::fma_((T)105.0, i4, corr);
    T r = (T)-0.5 * x2;
    r = r - Tr::log_(-x);
    r = r - LOG_SQRT_2PI<T>;
    r = r + Tr::log_(corr);
    return r;
}

template <typename T>
T probit_logPhiDiff(T hi, T lo) {
    using Tr = Traits<T>;
    if (!(hi > lo)) return -Tr::INF();
    if (lo >= (T)0.0) {
        T t = hi; hi = -lo; lo = -t;
    }
    T lhi = probit_logPhi(hi);
    T llo = probit_logPhi(lo);
    T d = llo - lhi;
    T e = Tr::exp_(d);
    T m = -e;
    T l1 = Tr::log1p_(m);
    return lhi + l1;
}

template <typename T>
T probit_logphi(T x) {
    using Tr = Traits<T>;
    T x2 = x * x;
    T r = (T)-0.5 * x2;
    r = r - LOG_SQRT_2PI<T>;
    return r;
}

template <typename T>
T probit_softplus(T x) {
    using Tr = Traits<T>;
    T a = Tr::fabs_(x);
    T e = Tr::exp_(-a);
    T l = Tr::log1p_(e);
    T m = Tr::fmax_(x, (T)0.0);
    return m + l;
}

template <typename T>
T probit_sigmoid(T x) {
    using Tr = Traits<T>;
    T e = Tr::exp_(-x);
    T d = (T)1.0 + e;
    return (T)1.0 / d;
}

// probit_option_params_shared port (o . w_mu, o . w_tau with fma accumulation)
template <typename T>
void option_params(const T* o, const T* w_mu, const T* w_tau, int d,
                   T* mu, T* raw, T* tau, T* a0, T* a1, T* logZ) {
    using Tr = Traits<T>;
    T m = 0, r = 0;
    for (int i = 0; i < d; i++) {
        m = Tr::fma_(o[i], w_mu[i], m);
        r = Tr::fma_(o[i], w_tau[i], r);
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

// Forward: o_k [K][d], w_mu/w_tau [d] -> logP[k] (port of the pooled path of
// head_forward_kernel). K <= k_max; only k < K are meaningful.
template <typename T>
void forward_logP(const std::vector<T>& o, const std::vector<T>& w_mu,
                  const std::vector<T>& w_tau, int K, int d,
                  std::vector<T>& logP) {
    using Tr = Traits<T>;
    int k_max = K;
    std::vector<T> s_mu(k_max), s_raw(k_max), s_tau(k_max), s_a0(k_max),
        s_a1(k_max), s_logZ(k_max);
    for (int k = 0; k < k_max; k++) {
        option_params(&o[k * d], w_mu.data(), w_tau.data(), d,
                      &s_mu[k], &s_raw[k], &s_tau[k], &s_a0[k], &s_a1[k], &s_logZ[k]);
    }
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
// brier_aux = 0): returns loss = -sum_k t_k * logp_k; also writes probs.
template <typename T>
T ce_loss(const std::vector<T>& logP, const std::vector<T>& target, int K,
          std::vector<T>* probs_out) {
    using Tr = Traits<T>;
    T maxv = -Tr::INF();
    for (int k = 0; k < K; k++) maxv = Tr::fmax_(maxv, logP[k]);
    T sum = 0;
    for (int k = 0; k < K; k++) sum += Tr::exp_(logP[k] - maxv);
    T log_sum = Tr::log_(sum);
    T nll = 0;
    std::vector<T> probs(K);
    for (int k = 0; k < K; k++) {
        T logp = (logP[k] - maxv) - log_sum;
        probs[k] = Tr::exp_(logp);
        nll -= target[k] * logp;
    }
    if (probs_out) *probs_out = probs;
    return nll;
}

// Stage-1 analytic backward port: dlogits (= dL/dlogP_k) -> dmu[j], draw[j].
// Verbatim port of probit_pool_backward_kernel's math.
template <typename T>
void stage1_backward(const std::vector<T>& o, const std::vector<T>& w_mu,
                     const std::vector<T>& w_tau, int K, int d,
                     const std::vector<T>& dlogits,
                     std::vector<T>& dmu_out, std::vector<T>& draw_out) {
    using Tr = Traits<T>;
    int k_max = K;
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
        draw_out[j] = dtau * probit_sigmoid(s_raw[j]);
    }
}

// Full loss given o/w maps (double or float): forward -> masked softmax -> CE.
template <typename T>
T full_loss(const std::vector<T>& o, const std::vector<T>& w_mu,
            const std::vector<T>& w_tau, int K, int d,
            const std::vector<T>& target) {
    std::vector<T> logP;
    forward_logP(o, w_mu, w_tau, K, d, logP);
    return ce_loss(logP, target, K, (std::vector<T>*)nullptr);
}

// dlogits for CE loss: dL/dlogP_k = (p_k - t_k) (B = 1, brier_aux = 0).
template <typename T>
void ce_dlogits(const std::vector<T>& logP, const std::vector<T>& target, int K,
                std::vector<T>& dlogits) {
    using Tr = Traits<T>;
    std::vector<T> probs;
    ce_loss(logP, target, K, &probs);
    dlogits.assign(K, 0);
    for (int k = 0; k < K; k++) dlogits[k] = probs[k] - target[k];
}

int main(int argc, char** argv) {
    const char* stats_path = argc > 1 ? argv[1] : "/tmp/loop14_val_stats.bin";
    int failures = 0;

    // ---------------- Test A: quadrature vs stored targets (float32) --------
    {
        FILE* f = ::fopen(stats_path, "rb");
        if (!f) { ::printf("A: cannot open %s\n", stats_path); return 2; }
        int32_t N, K_MAX;
        if (::fread(&N, 4, 1, f) != 1 || ::fread(&K_MAX, 4, 1, f) != 1) return 2;
        double max_kl = 0, sum_kl = 0, max_abs = 0;
        int n = 0;
        std::vector<double> mu(K_MAX), tau(K_MAX), tgt(K_MAX);
        std::vector<float> of(K_MAX * 128), wmu(128), wtau(128), logPf(K_MAX);
        // w maps are irrelevant for test A: we bypass them by constructing o_k
        // such that o_k . w_mu = mu_k exactly. Use d=1 trick instead: call the
        // quadrature core directly with s_mu/s_tau set from true values.
        for (int i = 0; i < N; i++) {
            int32_t K;
            if (::fread(&K, 4, 1, f) != 1) break;
            if (::fread(mu.data(), 8, K_MAX, f) != (size_t)K_MAX) break;
            if (::fread(tau.data(), 8, K_MAX, f) != (size_t)K_MAX) break;
            if (::fread(tgt.data(), 8, K_MAX, f) != (size_t)K_MAX) break;
            // float32 port of the quadrature core with true mu/tau:
            std::vector<float> s_mu(K), s_tau(K), s_a0(K), s_a1(K), s_logZ(K);
            for (int k = 0; k < K; k++) {
                float m = (float)mu[k], t = (float)tau[k];
                if (t < 0.02f) t = 0.02f;  // TAU_FLOOR guard (prepare.py floors at 0.02)
                s_mu[k] = m; s_tau[k] = t;
                s_a0[k] = (0.0f - m) / t;
                s_a1[k] = (1.0f - m) / t;
                s_logZ[k] = probit_logPhiDiff(s_a1[k], s_a0[k]);
            }
            std::vector<float> s_logF(K * (PROBIT_G + 1));
            for (int j = 0; j < K; j++)
                for (int g = 0; g <= PROBIT_G; g++)
                    s_logF[j * (PROBIT_G + 1) + g] =
                        logF_entry(s_mu.data(), s_tau.data(), s_a0.data(), s_logZ.data(), j, g);
            std::vector<float> logP(K, -INFINITY);
            for (int k = 0; k < K; k++) {
                float m = -INFINITY;
                for (int g = 0; g <= PROBIT_G; g++)
                    m = fmaxf(m, term_at(s_logF.data(), s_mu.data(), s_tau.data(),
                                         s_logZ.data(), k, g, K));
                if (m > -INFINITY) {
                    float sum = 0;
                    for (int g = 0; g <= PROBIT_G; g++) {
                        float term = term_at(s_logF.data(), s_mu.data(), s_tau.data(),
                                             s_logZ.data(), k, g, K);
                        sum += expf(term - m);
                    }
                    logP[k] = m + logf(sum);
                }
            }
            std::vector<float> probs;
            std::vector<float> tgtf(K);
            for (int k = 0; k < K; k++) tgtf[k] = (float)tgt[k];
            ce_loss(logP, tgtf, K, &probs);
            // KL(target || model) in float64 from the float32 probs
            double kl = 0;
            for (int k = 0; k < K; k++) {
                double t = tgt[k], p = (double)probs[k];
                if (t > 0) kl += t * (::log(t) - ::log(std::max(p, 1e-30)));
                max_abs = std::max(max_abs, std::fabs(t - p));
            }
            max_kl = std::max(max_kl, kl);
            sum_kl += kl;
            n++;
        }
        ::fclose(f);
        ::printf("A: quadrature vs stored targets: n=%d mean_KL=%.3e max_KL=%.3e max_|dP|=%.3e\n",
                 n, sum_kl / std::max(n, 1), max_kl, max_abs);
        bool ok = (n == 5000) && (sum_kl / n < 1e-6) && (max_kl < 1e-4);
        ::printf("A: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // ---------------- Tests B/C/D: random-instance checks -------------------
    std::mt19937_64 rng(12345);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int d = 128;

    // Test C: float32 vs float64 forward agreement
    {
        double worst = 0;
        for (int trial = 0; trial < 20; trial++) {
            int K = 2 + (int)(rng() % 7);
            std::vector<double> o(K * d), wmu(d), wtau(d), tgt(K);
            for (auto& x : o) x = nd(rng) * 0.5;
            for (auto& x : wmu) x = nd(rng) * 0.09;
            for (auto& x : wtau) x = nd(rng) * 0.09;
            double s = 0;
            for (auto& x : tgt) { x = ::fabs(nd(rng)) + 0.05; s += x; }
            for (auto& x : tgt) x /= s;
            std::vector<double> logP64;
            forward_logP(o, wmu, wtau, K, d, logP64);
            std::vector<float> of(o.begin(), o.end()), wmuf(wmu.begin(), wmu.end()),
                wtauf(wtau.begin(), wtau.end()), logPf;
            forward_logP(of, wmuf, wtauf, K, d, logPf);
            for (int k = 0; k < K; k++) {
                double denom = std::max(::fabs(logP64[k]), 1e-6);
                worst = std::max(worst, ::fabs((double)logPf[k] - logP64[k]) / denom);
            }
        }
        ::printf("C: float32 vs float64 forward max rel diff = %.3e\n", worst);
        bool ok = worst < 1e-4;
        ::printf("C: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // Test B: analytic backward vs central finite differences (double)
    {
        double worst_mu = 0, worst_raw = 0, worst_o = 0, worst_wmu = 0, worst_wtau = 0;
        const double eps = 1e-6;
        for (int trial = 0; trial < 12; trial++) {
            int K = 2 + (int)(rng() % 7);
            std::vector<double> o(K * d), wmu(d), wtau(d), tgt(K);
            for (auto& x : o) x = nd(rng) * 0.5;
            for (auto& x : wmu) x = nd(rng) * 0.09;
            for (auto& x : wtau) x = nd(rng) * 0.09;
            double s = 0;
            for (auto& x : tgt) { x = ::fabs(nd(rng)) + 0.05; s += x; }
            for (auto& x : tgt) x /= s;

            std::vector<double> logP;
            forward_logP(o, wmu, wtau, K, d, logP);
            std::vector<double> dlogits;
            ce_dlogits(logP, tgt, K, dlogits);
            std::vector<double> dmu, draw;
            stage1_backward(o, wmu, wtau, K, d, dlogits, dmu, draw);

            // FD on mu_j / raw_j: perturb o_j along w_mu / w_tau directions.
            // dL/dmu_j = dL/do_j . w_mu ; dL/draw_j = dL/do_j . w_tau.
            // Direct FD of the stage-1 outputs is awkward; instead validate the
            // FULL chain: dL/do_k[i] = dmu_k*w_mu[i] + draw_k*w_tau[i] and
            // dL/dw_mu[i] = sum_k dmu_k*o_k[i], dL/dw_tau[i] = sum_k draw_k*o_k[i]
            // against FD of full_loss.
            std::vector<double> dlo(K * d, 0.0), dwmu(d, 0.0), dwtau(d, 0.0);
            for (int k = 0; k < K; k++)
                for (int i = 0; i < d; i++)
                    dlo[k * d + i] = dmu[k] * wmu[i] + draw[k] * wtau[i];
            for (int i = 0; i < d; i++)
                for (int k = 0; k < K; k++) {
                    dwmu[i] += dmu[k] * o[k * d + i];
                    dwtau[i] += draw[k] * o[k * d + i];
                }
            auto rel = [](double a, double b) {
                return ::fabs(a - b) / std::max(::fabs(b), 1e-8);
            };
            // FD spot-checks: a few random coordinates per trial
            for (int c = 0; c < 6; c++) {
                int k = (int)(rng() % K);
                int i = (int)(rng() % d);
                std::vector<double> op = o, om = o;
                op[k * d + i] += eps; om[k * d + i] -= eps;
                double fp = full_loss(op, wmu, wtau, K, d, tgt);
                double fm = full_loss(om, wmu, wtau, K, d, tgt);
                double fd = (fp - fm) / (2 * eps);
                worst_o = std::max(worst_o, rel(dlo[k * d + i], fd));
            }
            for (int c = 0; c < 4; c++) {
                int i = (int)(rng() % d);
                std::vector<double> wp = wmu, wm = wmu;
                wp[i] += eps; wm[i] -= eps;
                double fd = (full_loss(o, wp, wtau, K, d, tgt)
                             - full_loss(o, wm, wtau, K, d, tgt)) / (2 * eps);
                worst_wmu = std::max(worst_wmu, rel(dwmu[i], fd));
                std::vector<double> tp = wtau, tm = wtau;
                tp[i] += eps; tm[i] -= eps;
                double fdt = (full_loss(o, wmu, tp, K, d, tgt)
                              - full_loss(o, wmu, tm, K, d, tgt)) / (2 * eps);
                worst_wtau = std::max(worst_wtau, rel(dwtau[i], fdt));
            }
            // FD on mu_j/raw_j directly: scale o_j by (1 +/- eps') along the
            // map directions is not isolated; instead perturb via re-solving:
            // mu_j = o_j.w_mu, so dL/dmu_j = (dL/do_j).w_mu — check consistency
            // between stage-1 dmu and the full-chain dlo:
            for (int k = 0; k < K; k++) {
                double dot_mu = 0, dot_raw = 0;
                for (int i = 0; i < d; i++) {
                    dot_mu += dlo[k * d + i] * wmu[i];
                    dot_raw += dlo[k * d + i] * wtau[i];
                }
                // dL/dmu_k should equal dot_mu ONLY if w_mu were orthonormal;
                // it is not — so instead verify dmu[k] via direct FD on a
                // constructed input: o'_j = o_j + delta * e where e is chosen
                // so that o'.w_mu changes by delta and o'.w_tau unchanged is
                // impossible in general; skip direct mu/raw FD (covered
                // indirectly by the o/w FD above through the chain rule).
                (void)dot_mu; (void)dot_raw;
            }
        }
        ::printf("B: full-chain backward vs FD: max rel err o=%.3e w_mu=%.3e w_tau=%.3e\n",
                 worst_o, worst_wmu, worst_wtau);
        bool ok = worst_o < 1e-4 && worst_wmu < 1e-4 && worst_wtau < 1e-4;
        ::printf("B: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    // Test D: pool/scatter adjoint identity (float32, kernel formulas)
    {
        // synthetic example: T=64 positions, d=128, K=3 lines with disjoint spans
        const int T = 64, K = 3;
        std::vector<float> x(T * d), g(K * d), o(K * d, 0.0f), dx(T * d, 0.0f);
        for (auto& v : x) v = (float)nd(rng);
        for (auto& v : g) v = (float)nd(rng);
        int starts[3] = {4, 24, 44};
        int ends[3] = {20, 40, 60};
        int counts[3] = {5, 7, 4};
        // forward pool (port of option_pool_kernel pooling loop)
        for (int k = 0; k < K; k++)
            for (int i = 0; i < d; i++) {
                float acc = 0.0f;
                int c = 0;
                for (int t = starts[k]; t < ends[k]; t++) {
                    // emulate "numeric token" positions: every 3rd position
                    if ((t - starts[k]) % 3 == 0) { acc += x[t * d + i]; c++; }
                }
                o[k * d + i] = acc / (float)c;
                counts[k] = c;
            }
        // backward scatter (port of option_pool_backward_dh_kernel)
        for (int k = 0; k < K; k++)
            for (int i = 0; i < d; i++) {
                float gg = g[k * d + i] / (float)counts[k];
                for (int t = starts[k]; t < ends[k]; t++)
                    if ((t - starts[k]) % 3 == 0) dx[t * d + i] += gg;
            }
        double lhs = 0, rhs = 0;
        for (int k = 0; k < K; k++)
            for (int i = 0; i < d; i++) lhs += (double)o[k * d + i] * g[k * d + i];
        for (int t = 0; t < T; t++)
            for (int i = 0; i < d; i++) rhs += (double)x[t * d + i] * dx[t * d + i];
        double rel = ::fabs(lhs - rhs) / std::max(::fabs(rhs), 1e-12);
        ::printf("D: pool/scatter adjoint rel err = %.3e (lhs=%.6f rhs=%.6f)\n",
                 rel, lhs, rhs);
        bool ok = rel < 1e-5;
        ::printf("D: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) failures++;
    }

    ::printf("OVERALL: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
