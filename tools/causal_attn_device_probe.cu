// causal_attn_device_probe.cu — test-only device future-invariance probe for
// the Workstream A LM-only causal attention mask (seat pod-nl1-causal-fix;
// lead remediation plan private/lead-nl1-remediation-v1/PLAN.md; hold ruling
// private/lead-nl1-objective-audit-v1/HOLD-RULING.md; base
// 0932206eb8e0ae6aa24674b9c5761d0e634cadc5).
//
// The public model interface (train_lm_batch / eval_lm_nll) returns only
// batch-aggregate loss, which CANNOT isolate per-position values: any valid
// token perturbation legitimately changes some label or some later hidden
// state, so an aggregate-NLL comparison cannot prove per-position causality.
// Per the remediation plan ("add a narrow test-only probe path rather than
// weakening the test to aggregate NLL"), this probe launches the PRODUCTION
// cross-position kernels from src/model.cu directly, via extern cross-TU
// declarations (the tools/ssm_scan_parallel_test.cu pattern) — no kernel is
// reimplemented in the device build:
//
//   forward:  attn_scores_kernel (the ONE shared mask point, with the new
//             causal argument) -> softmax_forward_kernel -> attn_out_kernel
//   backward: attn_dprobs_kernel -> softmax_backward_kernel -> attn_dv_kernel
//             / attn_dk_kernel / attn_dq_kernel (score recompute uses the same
//             attn_scores_kernel, so the backward mask is the same definition)
//
// Two build modes:
//   - DEVICE build (nvcc; the causal_attn_device_probe CMake target links
//     model_impl): runs the production kernels on the GPU and proves, with
//     causal=1 (LM mode), that perturbing q/k/v at any t>pos leaves out[pos]
//     BIT-IDENTICAL (forward) and leaves the loss-at-pos gradients at t<=pos
//     bit-identical with EXACTLY ZERO gradients at t>pos (backward), for full
//     (window=-1) and sliding (window=128 and window=3) masks, padding rows,
//     and len<2 rows. The causal=0 control (incumbent decision behavior) MUST
//     show differences/nonzero future gradients (the proof has teeth — the
//     current unfixed code fails it). Prints CAUSAL_ATTN_DEVICE_PROBE_OK.
//     Run on GPU at integration (lead PROBE GO); compile-checked with nvcc
//     sm75/sm89 at fix time.
//   - HOST-SIM build (g++/clang++ -DCAUSAL_PROBE_HOST_SIM, no CUDA): runs the
//     SAME case logic against host simulations of the exact kernel
//     per-element arithmetic, using the ONE shared mask definition
//     src/causal_mask.h. Prints CAUSAL_ATTN_PROBE_HOST_SIM_OK. This mode is
//     NOT device execution; it validates the probe's case logic on the host
//     before the integration GPU run.
//
// Build (device, from repo root, via CMake):
//   cmake -B build && cmake --build build --target causal_attn_device_probe
// Build (host-sim):
//   g++ -x c++ -std=c++17 -O1 -Wall -Wextra -Werror -DCAUSAL_PROBE_HOST_SIM
//       -I. tools/causal_attn_device_probe.cu -o /tmp/causal_probe_hostsim

#if !defined(CAUSAL_PROBE_HOST_SIM)
#include <cuda_runtime.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/causal_mask.h"

#if !defined(CAUSAL_PROBE_HOST_SIM)
// ---------------------------------------------------------------------------
// Production kernel declarations (definitions live in src/model.cu; linked
// via model_impl). Signatures must match src/model.cu EXACTLY.
// ---------------------------------------------------------------------------
__global__ void attn_scores_kernel(const float* q, const float* k,
                                   float* scores, const int32_t* lens,
                                   int B, int T, int H, int dh,
                                   int window, int causal);
__global__ void softmax_forward_kernel(const float* scores, float* probs,
                                       const int32_t* lens, int B, int T, int H);
__global__ void attn_out_kernel(const float* probs, const float* v, float* out,
                                int B, int T, int H, int dh);
__global__ void attn_dprobs_kernel(const float* d_attn_out, const float* v,
                                   float* d_probs, int B, int T, int H, int dh);
__global__ void softmax_backward_kernel(const float* probs,
                                        const float* d_probs, float* d_scores,
                                        int B, int T, int H);
__global__ void attn_dv_kernel(const float* probs, const float* d_attn_out,
                               float* d_v, int B, int T, int H, int dh);
__global__ void attn_dk_kernel(const float* d_scores, const float* q,
                               float* d_k, int B, int T, int H, int dh,
                               float scale);
__global__ void attn_dq_kernel(const float* d_scores, const float* k,
                               float* d_q, int B, int T, int H, int dh,
                               float scale);
#endif

namespace {

long long g_checks = 0;

[[noreturn]] void fail(const std::string& msg) {
    std::fprintf(stderr, "CAUSAL_ATTN_PROBE_FAIL: %s\n", msg.c_str());
    std::exit(1);
}

void check(bool ok, const std::string& msg) {
    g_checks++;
    if (!ok) fail(msg);
}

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

// One probe case's host-side buffers. Layouts mirror src/model.cu:
// q/k/v/out/d_* are [B*T, d] with d = H*dh at ((b*T+t)*d + h*dh + i);
// scores/probs/d_probs/d_scores are [B*H, T, T] at (bh*T+t1)*T+t2.
struct Case {
    int B, T, H, dh, d;
    std::vector<int32_t> lens;
    std::vector<float> q, k, v;

    Case(int b, int t, int h, int dh_, std::vector<int32_t> lens_)
        : B(b), T(t), H(h), dh(dh_), d(h * dh_), lens(std::move(lens_)),
          q((size_t)b * t * d), k((size_t)b * t * d), v((size_t)b * t * d) {}

    size_t tok(int b, int t) const { return ((size_t)b * T + t) * d; }
    // Used by the host-sim mode simulations (device mode launches the
    // production kernels, which index scores internally).
    [[maybe_unused]] size_t score(int bh, int t1, int t2) const {
        return ((size_t)bh * T + t1) * T + t2;
    }
};

void fill_random(Case& c, uint64_t seed) {
    Rng rng(seed);
    for (auto* arr : {&c.q, &c.k, &c.v}) {
        for (auto& e : *arr) e = rng.uniform(-2.0f, 2.0f);
    }
}

void perturb_future(Case& c, int pos) {
    for (int b = 0; b < c.B; b++) {
        for (int t = pos + 1; t < c.T; t++) {
            for (int e = 0; e < c.d; e++) {
                const float delta =
                    0.5f + 0.25f * (float)((t * 31 + e * 7 + b * 3) % 7);
                c.q[c.tok(b, t) + e] += delta;
                c.k[c.tok(b, t) + e] += delta * 1.25f;
                c.v[c.tok(b, t) + e] += delta * 0.75f;
            }
        }
    }
}

bool bit_eq(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

// ---------------------------------------------------------------------------
// Mode abstraction: run the production forward / backward attention chain on
// the case buffers. Device mode launches the production kernels; host-sim
// mode runs host simulations of the exact per-element arithmetic with the
// shared mask. Both fill `out` ([B*T*d]) and optionally `probs` ([B*H*T*T]).
// ---------------------------------------------------------------------------
void probe_forward(const Case& c, int window, int causal,
                   std::vector<float>& out, std::vector<float>* probs_out);

void probe_backward(const Case& c, int window, int causal, int b_loss, int pos,
                    const std::vector<float>& w, std::vector<float>& d_v,
                    std::vector<float>& d_k, std::vector<float>& d_q);

// ---------------------------------------------------------------------------
// Case logic (shared by both modes).
// ---------------------------------------------------------------------------
void run_cases() {
    const int T = 17, H = 2, dh = 4;
    const int windows[] = {-1, 128, 3};
    const int lens_cases[][2] = {{17, 17}, {17, 11}, {1, 0}};

    for (auto& lc : lens_cases) {
        for (int w : windows) {
            Case base(2, T, H, dh, {lc[0], lc[1]});
            fill_random(base, 0xCA5A1E + (uint64_t)w * 7 + (uint64_t)lc[0]);

            std::vector<float> out0, probs0;
            probe_forward(base, w, 1, out0, &probs0);

            // Padding rows exactly zero (both modes).
            for (int causal = 0; causal <= 1; causal++) {
                std::vector<float> outc;
                probe_forward(base, w, causal, outc, nullptr);
                for (int b = 0; b < base.B; b++) {
                    for (int t = base.lens[b]; t < T; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(outc[base.tok(b, t) + e] == 0.0f,
                                  "padding row not zero");
                        }
                    }
                }
            }

            // Forward future-perturbation invariance (causal=1): perturbing
            // ALL t>pos leaves out[t<=pos] bit-identical, every valid row.
            for (int pos = 0; pos < T; pos++) {
                Case pert = base;
                perturb_future(pert, pos);
                std::vector<float> out1;
                probe_forward(pert, w, 1, out1, nullptr);
                for (int b = 0; b < base.B; b++) {
                    for (int t = 0; t <= pos && t < base.lens[b]; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(bit_eq(out1[base.tok(b, t) + e],
                                         out0[base.tok(b, t) + e]),
                                  "forward invariance violated at pos=" +
                                      std::to_string(pos) + " window=" +
                                      std::to_string(w));
                        }
                    }
                }
            }

            // Teeth: with causal=0 (incumbent) the same proof MUST detect a
            // change for the full-attention all-valid case.
            if (w == -1 && lc[0] == T) {
                std::vector<float> outc0;
                probe_forward(base, w, 0, outc0, nullptr);
                bool detected = false;
                for (int pos = 0; pos + 2 < T && !detected; pos++) {
                    Case pert = base;
                    perturb_future(pert, pos);
                    std::vector<float> out1;
                    probe_forward(pert, w, 0, out1, nullptr);
                    for (int e = 0; e < base.d && !detected; e++) {
                        if (!bit_eq(out1[base.tok(0, pos) + e],
                                    outc0[base.tok(0, pos) + e])) {
                            detected = true;
                        }
                    }
                }
                check(detected, "control has no teeth (causal=0 forward)");
            }

            // Backward (train configuration): loss term at (0, pos).
            Rng rng(0xBACC + (uint64_t)w);
            std::vector<float> wts(base.d);
            for (auto& e : wts) e = rng.uniform(-1.0f, 1.0f);
            for (int pos = 0; pos < base.lens[0] && pos < T; pos++) {
                std::vector<float> d_v0, d_k0, d_q0;
                probe_backward(base, w, 1, 0, pos, wts, d_v0, d_k0, d_q0);
                // Future gradients exactly zero (causal=1).
                for (int b = 0; b < base.B; b++) {
                    for (int t = pos + 1; t < T; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(d_v0[base.tok(b, t) + e] == 0.0f &&
                                      d_k0[base.tok(b, t) + e] == 0.0f &&
                                      d_q0[base.tok(b, t) + e] == 0.0f,
                                  "backward future gradient nonzero");
                        }
                    }
                }
                // Future perturbation leaves t<=pos gradients bit-identical.
                Case pert = base;
                perturb_future(pert, pos);
                std::vector<float> d_v1, d_k1, d_q1;
                probe_backward(pert, w, 1, 0, pos, wts, d_v1, d_k1, d_q1);
                for (int b = 0; b < base.B; b++) {
                    for (int t = 0; t <= pos; t++) {
                        for (int e = 0; e < base.d; e++) {
                            check(bit_eq(d_v1[base.tok(b, t) + e],
                                         d_v0[base.tok(b, t) + e]) &&
                                      bit_eq(d_k1[base.tok(b, t) + e],
                                             d_k0[base.tok(b, t) + e]) &&
                                      bit_eq(d_q1[base.tok(b, t) + e],
                                             d_q0[base.tok(b, t) + e]),
                                  "backward invariance violated");
                        }
                    }
                }
            }

            // Teeth (backward): causal=0 must show nonzero future gradients.
            if (w == -1 && lc[0] == T) {
                std::vector<float> d_v0, d_k0, d_q0;
                probe_backward(base, w, 0, 0, 0, wts, d_v0, d_k0, d_q0);
                bool nonzero_future = false;
                for (int t = 1; t < T && !nonzero_future; t++) {
                    for (int e = 0; e < base.d && !nonzero_future; e++) {
                        if (d_v0[base.tok(0, t) + e] != 0.0f ||
                            d_k0[base.tok(0, t) + e] != 0.0f ||
                            d_q0[base.tok(0, t) + e] != 0.0f) {
                            nonzero_future = true;
                        }
                    }
                }
                check(nonzero_future, "control has no teeth (causal=0 backward)");
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// DEVICE mode: launch the production kernels.
// ---------------------------------------------------------------------------
#if !defined(CAUSAL_PROBE_HOST_SIM)

namespace {

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL: %s: %s\n", what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

struct DevBuf {
    void* p = nullptr;
    explicit DevBuf(size_t bytes) { check_cuda(cudaMalloc(&p, bytes), "malloc"); }
    ~DevBuf() { cudaFree(p); }
    template <typename T>
    T* as() { return reinterpret_cast<T*>(p); }
};

void upload(const DevBuf& dst, const std::vector<float>& src) {
    check_cuda(cudaMemcpy(dst.p, src.data(), src.size() * sizeof(float),
                          cudaMemcpyHostToDevice),
               "upload f32");
}
void upload_i32(const DevBuf& dst, const std::vector<int32_t>& src) {
    check_cuda(cudaMemcpy(dst.p, src.data(), src.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice),
               "upload i32");
}
void download(std::vector<float>& dst, const DevBuf& src) {
    check_cuda(cudaMemcpy(dst.data(), src.p, dst.size() * sizeof(float),
                          cudaMemcpyDeviceToHost),
               "download f32");
}

}  // namespace

namespace {

void probe_forward(const Case& c, int window, int causal,
                   std::vector<float>& out, std::vector<float>* probs_out) {
    const size_t n_tok = c.q.size();
    const size_t n_score = (size_t)c.B * c.H * c.T * c.T;
    DevBuf d_q(n_tok * 4), d_k(n_tok * 4), d_v(n_tok * 4), d_lens(c.lens.size() * 4);
    DevBuf d_scores(n_score * 4), d_probs(n_score * 4), d_out(n_tok * 4);
    upload(d_q, c.q);
    upload(d_k, c.k);
    upload(d_v, c.v);
    upload_i32(d_lens, c.lens);

    dim3 block_scores(16, 16);
    dim3 grid_scores((c.T + 15) / 16, (c.T + 15) / 16, c.B * c.H);
    attn_scores_kernel<<<grid_scores, block_scores,
                         (size_t)2 * 16 * (c.dh + 1) * sizeof(float)>>>(
        d_q.as<float>(), d_k.as<float>(), d_scores.as<float>(),
        d_lens.as<int32_t>(), c.B, c.T, c.H, c.dh, window, causal);
    dim3 grid_softmax(c.T, c.B * c.H);
    softmax_forward_kernel<<<grid_softmax, 1>>>(
        d_scores.as<float>(), d_probs.as<float>(), d_lens.as<int32_t>(),
        c.B, c.T, c.H);
    dim3 grid_attnout((c.dh + 63) / 64, c.T, c.B * c.H);
    attn_out_kernel<<<grid_attnout, 64>>>(
        d_probs.as<float>(), d_v.as<float>(), d_out.as<float>(),
        c.B, c.T, c.H, c.dh);
    check_cuda(cudaDeviceSynchronize(), "forward sync");

    out.assign(n_tok, 0.0f);
    download(out, d_out);
    if (probs_out) {
        probs_out->assign(n_score, 0.0f);
        download(*probs_out, d_probs);
    }
}

void probe_backward(const Case& c, int window, int causal, int b_loss, int pos,
                    const std::vector<float>& w, std::vector<float>& d_v,
                    std::vector<float>& d_k, std::vector<float>& d_q) {
    const size_t n_tok = c.q.size();
    const size_t n_score = (size_t)c.B * c.H * c.T * c.T;
    DevBuf dev_q(n_tok * 4), dev_k(n_tok * 4), dev_v(n_tok * 4),
        dev_lens(c.lens.size() * 4);
    DevBuf dev_scores(n_score * 4), dev_probs(n_score * 4), dev_out(n_tok * 4);
    DevBuf dev_dprobs(n_score * 4), dev_dscores(n_score * 4);
    DevBuf dev_dv(n_tok * 4), dev_dk(n_tok * 4), dev_dq(n_tok * 4);
    upload(dev_q, c.q);
    upload(dev_k, c.k);
    upload(dev_v, c.v);
    upload_i32(dev_lens, c.lens);

    // Forward chain (production kernels) to get probs.
    dim3 block_scores(16, 16);
    dim3 grid_scores((c.T + 15) / 16, (c.T + 15) / 16, c.B * c.H);
    attn_scores_kernel<<<grid_scores, block_scores,
                         (size_t)2 * 16 * (c.dh + 1) * sizeof(float)>>>(
        dev_q.as<float>(), dev_k.as<float>(), dev_scores.as<float>(),
        dev_lens.as<int32_t>(), c.B, c.T, c.H, c.dh, window, causal);
    dim3 grid_softmax(c.T, c.B * c.H);
    softmax_forward_kernel<<<grid_softmax, 1>>>(
        dev_scores.as<float>(), dev_probs.as<float>(), dev_lens.as<int32_t>(),
        c.B, c.T, c.H);

    // d_out: nonzero only at (b_loss, pos).
    std::vector<float> h_dout(n_tok, 0.0f);
    for (int i = 0; i < c.d; i++) h_dout[c.tok(b_loss, pos) + i] = w[i];
    upload(dev_out, h_dout);

    // Backward chain (production kernels, production launch configs).
    attn_dprobs_kernel<<<grid_scores, block_scores,
                         (size_t)2 * 16 * (c.dh + 1) * sizeof(float)>>>(
        dev_out.as<float>(), dev_v.as<float>(), dev_dprobs.as<float>(),
        c.B, c.T, c.H, c.dh);
    softmax_backward_kernel<<<grid_softmax, 1>>>(
        dev_probs.as<float>(), dev_dprobs.as<float>(), dev_dscores.as<float>(),
        c.B, c.T, c.H);
    const int n_elements = (int)n_tok;
    const float scale = 1.0f / std::sqrt((float)c.dh);
    attn_dv_kernel<<<(n_elements + 255) / 256, 256>>>(
        dev_probs.as<float>(), dev_out.as<float>(), dev_dv.as<float>(),
        c.B, c.T, c.H, c.dh);
    attn_dk_kernel<<<(n_elements + 255) / 256, 256>>>(
        dev_dscores.as<float>(), dev_q.as<float>(), dev_dk.as<float>(),
        c.B, c.T, c.H, c.dh, scale);
    attn_dq_kernel<<<(n_elements + 255) / 256, 256>>>(
        dev_dscores.as<float>(), dev_k.as<float>(), dev_dq.as<float>(),
        c.B, c.T, c.H, c.dh, scale);
    check_cuda(cudaDeviceSynchronize(), "backward sync");

    d_v.assign(n_tok, 0.0f);
    d_k.assign(n_tok, 0.0f);
    d_q.assign(n_tok, 0.0f);
    download(d_v, dev_dv);
    download(d_k, dev_dk);
    download(d_q, dev_dq);
}

}  // namespace

#else  // CAUSAL_PROBE_HOST_SIM

// ---------------------------------------------------------------------------
// HOST-SIM mode: host simulations of the exact kernel per-element arithmetic
// with the ONE shared mask (src/causal_mask.h). NOT device execution.
// ---------------------------------------------------------------------------

namespace {

void sim_scores(const Case& c, int window, int causal,
                std::vector<float>& scores) {
    scores.assign((size_t)c.B * c.H * c.T * c.T, 0.0f);
    const float scale = 1.0f / sqrtf((float)c.dh);
    for (int b = 0; b < c.B; b++) {
        const int len = c.lens[b];
        for (int h = 0; h < c.H; h++) {
            const int bh = b * c.H + h;
            for (int t1 = 0; t1 < c.T; t1++) {
                for (int t2 = 0; t2 < c.T; t2++) {
                    float* o = &scores[c.score(bh, t1, t2)];
                    if (!m5_causal::attn_pair_visible(t1, t2, len, window,
                                                      causal)) {
                        *o = -INFINITY;
                        continue;
                    }
                    float sum = 0.0f;
                    for (int i = 0; i < c.dh; i++) {
                        sum += c.q[c.tok(b, t1) + h * c.dh + i] *
                               c.k[c.tok(b, t2) + h * c.dh + i];
                    }
                    *o = sum * scale;
                }
            }
        }
    }
}

void sim_softmax(const Case& c, const std::vector<float>& scores,
                 std::vector<float>& probs) {
    probs.assign((size_t)c.B * c.H * c.T * c.T, 0.0f);
    for (int b = 0; b < c.B; b++) {
        const int len = c.lens[b];
        for (int h = 0; h < c.H; h++) {
            const int bh = b * c.H + h;
            for (int t1 = 0; t1 < c.T; t1++) {
                float* p = &probs[c.score(bh, t1, 0)];
                const float* sc = &scores[c.score(bh, t1, 0)];
                if (t1 >= len) {
                    for (int t2 = 0; t2 < c.T; t2++) p[t2] = 0.0f;
                    continue;
                }
                float maxv = -INFINITY;
                for (int t2 = 0; t2 < c.T; t2++) maxv = fmaxf(maxv, sc[t2]);
                float sum = 0.0f;
                for (int t2 = 0; t2 < c.T; t2++) {
                    p[t2] = expf(sc[t2] - maxv);
                    sum += p[t2];
                }
                const float inv = 1.0f / sum;
                for (int t2 = 0; t2 < c.T; t2++) p[t2] *= inv;
            }
        }
    }
}

void sim_out(const Case& c, const std::vector<float>& probs,
             std::vector<float>& out) {
    out.assign((size_t)c.B * c.T * c.d, 0.0f);
    for (int b = 0; b < c.B; b++) {
        for (int h = 0; h < c.H; h++) {
            const int bh = b * c.H + h;
            for (int t1 = 0; t1 < c.T; t1++) {
                const float* p = &probs[c.score(bh, t1, 0)];
                for (int i = 0; i < c.dh; i++) {
                    float sum = 0.0f;
                    for (int t2 = 0; t2 < c.T; t2++) {
                        sum += p[t2] * c.v[c.tok(b, t2) + h * c.dh + i];
                    }
                    out[c.tok(b, t1) + h * c.dh + i] = sum;
                }
            }
        }
    }
}

}  // namespace

namespace {

void probe_forward(const Case& c, int window, int causal,
                   std::vector<float>& out, std::vector<float>* probs_out) {
    std::vector<float> scores, probs;
    sim_scores(c, window, causal, scores);
    sim_softmax(c, scores, probs);
    sim_out(c, probs, out);
    if (probs_out) *probs_out = probs;
}

void probe_backward(const Case& c, int window, int causal, int b_loss, int pos,
                    const std::vector<float>& w, std::vector<float>& d_v,
                    std::vector<float>& d_k, std::vector<float>& d_q) {
    std::vector<float> out, probs;
    probe_forward(c, window, causal, out, &probs);
    const size_t n_tok = c.q.size();
    const size_t n_score = (size_t)c.B * c.H * c.T * c.T;
    std::vector<float> d_out(n_tok, 0.0f);
    for (int i = 0; i < c.d; i++) d_out[c.tok(b_loss, pos) + i] = w[i];

    // attn_dprobs_kernel sim.
    std::vector<float> d_probs(n_score, 0.0f);
    for (int b = 0; b < c.B; b++) {
        for (int h = 0; h < c.H; h++) {
            const int bh = b * c.H + h;
            for (int t1 = 0; t1 < c.T; t1++) {
                for (int t2 = 0; t2 < c.T; t2++) {
                    float acc = 0.0f;
                    for (int i = 0; i < c.dh; i++) {
                        acc += d_out[c.tok(b, t1) + h * c.dh + i] *
                               c.v[c.tok(b, t2) + h * c.dh + i];
                    }
                    d_probs[c.score(bh, t1, t2)] = acc;
                }
            }
        }
    }
    // softmax_backward_kernel sim.
    std::vector<float> d_scores(n_score, 0.0f);
    for (int b = 0; b < c.B; b++) {
        for (int h = 0; h < c.H; h++) {
            const int bh = b * c.H + h;
            for (int t1 = 0; t1 < c.T; t1++) {
                const float* p = &probs[c.score(bh, t1, 0)];
                const float* dp = &d_probs[c.score(bh, t1, 0)];
                float* ds = &d_scores[c.score(bh, t1, 0)];
                float dot = 0.0f;
                for (int t2 = 0; t2 < c.T; t2++) dot += dp[t2] * p[t2];
                for (int t2 = 0; t2 < c.T; t2++) ds[t2] = p[t2] * (dp[t2] - dot);
            }
        }
    }
    // attn_dv / attn_dk / attn_dq sims.
    const float scale = 1.0f / std::sqrt((float)c.dh);
    d_v.assign(n_tok, 0.0f);
    d_k.assign(n_tok, 0.0f);
    d_q.assign(n_tok, 0.0f);
    for (int b = 0; b < c.B; b++) {
        for (int t = 0; t < c.T; t++) {
            for (int i = 0; i < c.d; i++) {
                const int h = i / c.dh;
                const int bh = b * c.H + h;
                float accv = 0.0f, accK = 0.0f, accQ = 0.0f;
                for (int t1 = 0; t1 < c.T; t1++) {
                    accv += probs[c.score(bh, t1, t)] * d_out[c.tok(b, t1) + i];
                    accK += d_scores[c.score(bh, t1, t)] * c.q[c.tok(b, t1) + i];
                }
                for (int t2 = 0; t2 < c.T; t2++) {
                    accQ += d_scores[c.score(bh, t, t2)] * c.k[c.tok(b, t2) + i];
                }
                d_v[c.tok(b, t) + i] = accv;
                d_k[c.tok(b, t) + i] = accK * scale;
                d_q[c.tok(b, t) + i] = accQ * scale;
            }
        }
    }
}

}  // namespace

#endif  // CAUSAL_PROBE_HOST_SIM

int main() {
#if defined(CAUSAL_PROBE_HOST_SIM)
    std::printf("causal_attn_device_probe: HOST-SIM mode (not device execution)\n");
#else
    std::printf("causal_attn_device_probe: DEVICE mode (production kernels)\n");
#endif
    run_cases();
#if defined(CAUSAL_PROBE_HOST_SIM)
    std::printf("CAUSAL_ATTN_PROBE_HOST_SIM_OK checks=%lld\n", g_checks);
#else
    std::printf("CAUSAL_ATTN_DEVICE_PROBE_OK checks=%lld\n", g_checks);
#endif
    return 0;
}
