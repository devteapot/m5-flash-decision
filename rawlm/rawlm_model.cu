#include "rawlm_model.h"

#include <cuda_runtime.h>
#ifndef RAWLM_HAS_CUBLAS
#define RAWLM_HAS_CUBLAS 0
#endif
#if RAWLM_HAS_CUBLAS
#include <cublas_v2.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace rawlm {
namespace {

#define CUDA_CHECK(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) \
        throw Error(std::string("CUDA error: ") + cudaGetErrorString(status)); \
} while (0)

#if RAWLM_HAS_CUBLAS
#define CUBLAS_CHECK(call) do { \
    const cublasStatus_t status = (call); \
    if (status != CUBLAS_STATUS_SUCCESS) \
        throw Error("cuBLAS error " + std::to_string(int(status))); \
} while (0)
#endif

inline int blocks(int n) { return (n + 255) / 256; }

inline int as_int(size_t value) {
    if (value > size_t(std::numeric_limits<int>::max()))
        throw Error("kernel dimension exceeds int range");
    return int(value);
}

__global__ void embed_forward_kernel(const uint16_t* tokens, const int32_t* lens,
                                     const float* emb, float* out,
                                     int B, int T, int D) {
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = blockIdx.y;
    if (pos >= B * T || i >= D) return;
    const int b = pos / T, t = pos % T;
    out[pos * D + i] = t < lens[b] ? emb[size_t(tokens[pos]) * D + i] : 0.0f;
}

__global__ void rmsnorm_forward_kernel(const float* x, const float* w, float* y,
                                       float* inv, const int32_t* lens,
                                       int B, int T, int D) {
    const int row = blockIdx.x;
    const int b = row / T, t = row % T;
    extern __shared__ float row_cache[];
    __shared__ float reduction[256];
    const int tid = threadIdx.x;
    if (t >= lens[b]) {
        for (int i = tid; i < D; i += 256) y[row * D + i] = 0.0f;
        if (tid == 0) inv[row] = 0.0f;
        return;
    }
    float ss = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float value = x[row * D + i];
        row_cache[i] = value;
        ss += value * value;
    }
    reduction[tid] = ss;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) reduction[tid] += reduction[tid + s];
        __syncthreads();
    }
    const float rstd = rsqrtf(reduction[0] / float(D) + 1e-6f);
    if (tid == 0) inv[row] = rstd;
    for (int i = tid; i < D; i += 256)
        y[row * D + i] = row_cache[i] * rstd * w[i];
}

__global__ void rmsnorm_backward_dx_kernel(const float* x, const float* w,
                                           const float* dy, const float* inv,
                                           float* dx, const int32_t* lens,
                                           int B, int T, int D) {
    const int row = blockIdx.x;
    const int b = row / T, t = row % T;
    const int tid = threadIdx.x;
    if (t >= lens[b]) {
        for (int i = tid; i < D; i += 256) dx[row * D + i] = 0.0f;
        return;
    }
    __shared__ float reduction[256];
    float dot = 0.0f;
    for (int i = tid; i < D; i += 256)
        dot += dy[row * D + i] * w[i] * x[row * D + i];
    reduction[tid] = dot;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) reduction[tid] += reduction[tid + s];
        __syncthreads();
    }
    const float rstd = inv[row];
    const float coeff = rstd * rstd * rstd / float(D) * reduction[0];
    for (int i = tid; i < D; i += 256)
        dx[row * D + i] = rstd * dy[row * D + i] * w[i] -
                          coeff * x[row * D + i];
}

__global__ void rmsnorm_backward_dw_kernel(const float* x, const float* dy,
                                           const float* inv, float* dw,
                                           int rows, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    float acc = 0.0f;
    for (int row = 0; row < rows; ++row) {
        const float rstd = inv[row];
        if (rstd != 0.0f)
            acc += dy[row * D + i] * x[row * D + i] * rstd;
    }
    dw[i] += acc;
}

__global__ void rope_kernel(float* q, float* k, int B, int T, int H, int dh,
                            float sign) {
    const int half = dh / 2;
    const int total = B * T * H * half;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int pair = idx % half;
    int tmp = idx / half;
    const int h = tmp % H;
    tmp /= H;
    const int t = tmp % T;
    const int b = tmp / T;
    const float theta = powf(10000.0f, -2.0f * float(pair) / float(dh));
    const float angle = sign * float(t) * theta;
    const float c = cosf(angle), s = sinf(angle);
    const int D = H * dh;
    const int base = ((b * T + t) * H + h) * dh + 2 * pair;
    const float q0 = q[base], q1 = q[base + 1];
    q[base] = q0 * c - q1 * s;
    q[base + 1] = q0 * s + q1 * c;
    const float k0 = k[base], k1 = k[base + 1];
    k[base] = k0 * c - k1 * s;
    k[base + 1] = k0 * s + k1 * c;
    (void)D;
}

__global__ void attn_scores_kernel(const float* q, const float* k, float* scores,
                                   const int32_t* lens, int B, int T, int H, int dh) {
    const int total = B * H * T * T;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t2 = idx % T;
    int tmp = idx / T;
    const int t1 = tmp % T;
    tmp /= T;
    const int h = tmp % H;
    const int b = tmp / H;
    if (t1 >= lens[b] || t2 > t1 || t2 >= lens[b]) {
        scores[idx] = -INFINITY;
        return;
    }
    const int D = H * dh;
    float sum = 0.0f;
    for (int i = 0; i < dh; ++i)
        sum += q[(b * T + t1) * D + h * dh + i] *
               k[(b * T + t2) * D + h * dh + i];
    scores[idx] = sum / sqrtf(float(dh));
}

__global__ void softmax_forward_kernel(const float* scores, float* probs,
                                       const int32_t* lens, int B, int T, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H * T) return;
    const int t = idx % T;
    int tmp = idx / T;
    const int h = tmp % H;
    const int b = tmp / H;
    const int base = ((b * H + h) * T + t) * T;
    if (t >= lens[b]) {
        for (int u = 0; u < T; ++u) probs[base + u] = 0.0f;
        return;
    }
    float maximum = -INFINITY;
    for (int u = 0; u <= t; ++u) maximum = fmaxf(maximum, scores[base + u]);
    float denominator = 0.0f;
    for (int u = 0; u <= t; ++u) {
        const float value = expf(scores[base + u] - maximum);
        probs[base + u] = value;
        denominator += value;
    }
    for (int u = 0; u <= t; ++u) probs[base + u] /= denominator;
    for (int u = t + 1; u < T; ++u) probs[base + u] = 0.0f;
}

__global__ void attn_out_kernel(const float* probs, const float* v, float* out,
                                const int32_t* lens, int B, int T, int H, int dh) {
    const int D = H * dh;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    const int i = idx % D;
    const int pos = idx / D;
    const int t = pos % T, b = pos / T;
    const int h = i / dh;
    if (t >= lens[b]) {
        out[idx] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int u = 0; u <= t; ++u)
        sum += probs[((b * H + h) * T + t) * T + u] *
               v[(b * T + u) * D + i];
    out[idx] = sum;
}

__global__ void attn_dprobs_kernel(const float* dcontext, const float* v,
                                   float* dprobs, const int32_t* lens,
                                   int B, int T, int H, int dh) {
    const int total = B * H * T * T;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t2 = idx % T;
    int tmp = idx / T;
    const int t1 = tmp % T;
    tmp /= T;
    const int h = tmp % H;
    const int b = tmp / H;
    if (t1 >= lens[b] || t2 > t1 || t2 >= lens[b]) {
        dprobs[idx] = 0.0f;
        return;
    }
    const int D = H * dh;
    float sum = 0.0f;
    for (int i = 0; i < dh; ++i)
        sum += dcontext[(b * T + t1) * D + h * dh + i] *
               v[(b * T + t2) * D + h * dh + i];
    dprobs[idx] = sum;
}

__global__ void softmax_backward_kernel(const float* probs, const float* dprobs,
                                        float* dscores, const int32_t* lens,
                                        int B, int T, int H) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * H * T) return;
    const int t = idx % T;
    int tmp = idx / T;
    const int h = tmp % H;
    const int b = tmp / H;
    const int base = ((b * H + h) * T + t) * T;
    if (t >= lens[b]) {
        for (int u = 0; u < T; ++u) dscores[base + u] = 0.0f;
        return;
    }
    float dot = 0.0f;
    for (int u = 0; u <= t; ++u) dot += dprobs[base + u] * probs[base + u];
    for (int u = 0; u <= t; ++u)
        dscores[base + u] = probs[base + u] * (dprobs[base + u] - dot);
    for (int u = t + 1; u < T; ++u) dscores[base + u] = 0.0f;
}

__global__ void attn_dv_kernel(const float* probs, const float* dcontext,
                               float* dv, const int32_t* lens,
                               int B, int T, int H, int dh) {
    const int D = H * dh;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    const int i = idx % D;
    const int pos = idx / D;
    const int t = pos % T, b = pos / T;
    const int h = i / dh;
    if (t >= lens[b]) {
        dv[idx] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int t1 = t; t1 < lens[b]; ++t1)
        sum += probs[((b * H + h) * T + t1) * T + t] *
               dcontext[(b * T + t1) * D + i];
    dv[idx] = sum;
}

__global__ void attn_dk_kernel(const float* dscores, const float* q, float* dk,
                               const int32_t* lens, int B, int T, int H, int dh,
                               float scale) {
    const int D = H * dh;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    const int i = idx % D;
    const int pos = idx / D;
    const int t = pos % T, b = pos / T;
    const int h = i / dh;
    if (t >= lens[b]) {
        dk[idx] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int t1 = t; t1 < lens[b]; ++t1)
        sum += dscores[((b * H + h) * T + t1) * T + t] *
               q[(b * T + t1) * D + i];
    dk[idx] = sum * scale;
}

__global__ void attn_dq_kernel(const float* dscores, const float* k, float* dq,
                               const int32_t* lens, int B, int T, int H, int dh,
                               float scale) {
    const int D = H * dh;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    const int i = idx % D;
    const int pos = idx / D;
    const int t = pos % T, b = pos / T;
    const int h = i / dh;
    if (t >= lens[b]) {
        dq[idx] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (int u = 0; u <= t; ++u)
        sum += dscores[((b * H + h) * T + t) * T + u] *
               k[(b * T + u) * D + i];
    dq[idx] = sum * scale;
}

__global__ void swiglu_forward_kernel(const float* gate, const float* up,
                                      float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void swiglu_backward_kernel(const float* dhidden, const float* gate,
                                       const float* up, float* dgate, float* dup,
                                       int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    const float sig = 1.0f / (1.0f + expf(-g));
    const float silu = g * sig;
    dgate[i] = dhidden[i] * up[i] * (sig + g * sig * (1.0f - sig));
    dup[i] = dhidden[i] * silu;
}

__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void add_inplace_kernel(float* a, const float* b, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void embed_backward_kernel(const uint16_t* tokens, const int32_t* lens,
                                      const float* dx, float* demb,
                                      int B, int T, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= B * T * D) return;
    const int pos = idx / D;
    const int b = pos / T, t = pos % T;
    if (t < lens[b]) {
        const int i = idx % D;
        atomicAdd(&demb[size_t(tokens[pos]) * D + i], dx[idx]);
    }
}

__global__ void adamw_kernel(float* params, const float* grads, float* m, float* v,
                             int n, float lr, float beta1, float beta2,
                             float eps, float wd, float bc1, float bc2) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = grads[i];
    m[i] = beta1 * m[i] + (1.0f - beta1) * g;
    v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
    const float mh = m[i] / bc1;
    const float vh = v[i] / bc2;
    params[i] -= lr * (mh / (sqrtf(vh) + eps) + wd * params[i]);
}

__global__ void loss_kernel(const float* logits, const uint16_t* tokens,
                            const int32_t* lens, float* losses, float* dlogits,
                            int B, int T, int V, float inv_total, bool write_grad) {
    const int row = blockIdx.x;
    const int b = row / T, t = row % T;
    const int tid = threadIdx.x;
    if (t + 1 >= lens[b]) {
        if (tid == 0) losses[row] = 0.0f;
        return;
    }
    const size_t base = size_t(row) * V;
    __shared__ float reduction[256];
    float local_max = -INFINITY;
    for (int v = tid; v < V; v += 256)
        local_max = fmaxf(local_max, logits[base + v]);
    reduction[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) reduction[tid] = fmaxf(reduction[tid], reduction[tid + s]);
        __syncthreads();
    }
    const float maximum = reduction[0];
    __syncthreads();
    float local_sum = 0.0f;
    for (int v = tid; v < V; v += 256)
        local_sum += expf(logits[base + v] - maximum);
    reduction[tid] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) reduction[tid] += reduction[tid + s];
        __syncthreads();
    }
    const float log_z = maximum + logf(reduction[0]);
    const int target = tokens[row + 1];
    if (tid == 0) losses[row] = log_z - logits[base + target];
    if (write_grad) {
        for (int v = tid; v < V; v += 256) {
            const float p = expf(logits[base + v] - log_z);
            dlogits[base + v] = (p - (v == target ? 1.0f : 0.0f)) * inv_total;
        }
    }
}

// Portable fallback for machines without cuBLAS.  The normal Colab build uses
// the FP32 cuBLAS path below; this kernel keeps the same row-major semantics.
__global__ void gemm_fallback_kernel(const float* A, const float* B, float* C,
                                     int m, int k, int n, bool ta, bool tb,
                                     float beta) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * n) return;
    const int row = idx / n, col = idx % n;
    float sum = 0.0f;
    for (int z = 0; z < k; ++z) {
        const float a = ta ? A[size_t(z) * m + row] : A[size_t(row) * k + z];
        const float b = tb ? B[size_t(col) * k + z] : B[size_t(z) * n + col];
        sum += a * b;
    }
    C[idx] = beta == 0.0f ? sum : sum + beta * C[idx];
}

}  // namespace

struct CudaModel::Impl {
    struct Layer {
        const float* input = nullptr;
        float *norm1 = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
        float *probs = nullptr, *context = nullptr, *projected = nullptr;
        float *residual1 = nullptr, *norm2 = nullptr, *gate = nullptr, *up = nullptr;
        float *hidden = nullptr, *ff_out = nullptr, *output = nullptr;
        float *inv1 = nullptr, *inv2 = nullptr;
    };

    Config cfg;
    Layout layout;
    int max_b, max_t, B = 0, T = 0;
    std::vector<void*> allocations;
    std::vector<Layer> layers;
    std::vector<int32_t> host_lengths;
#if RAWLM_HAS_CUBLAS
    cublasHandle_t handle = nullptr;
#endif

    float *params = nullptr, *grads = nullptr, *m = nullptr, *v = nullptr;
    uint16_t* tokens = nullptr;
    int32_t* lens = nullptr;
    float *embed = nullptr, *final_norm = nullptr, *final_inv = nullptr;
    float *logits = nullptr, *dlogits = nullptr, *losses = nullptr;
    float *g_current = nullptr, *g_residual = nullptr, *g_ffout = nullptr;
    float *g_hidden = nullptr, *g_gate = nullptr, *g_up = nullptr;
    float *g_ln = nullptr, *g_rmsnorm = nullptr, *g_projected = nullptr;
    float *g_xin = nullptr, *g_context = nullptr, *g_q = nullptr, *g_k = nullptr;
    float *g_v = nullptr, *g_lnfinal = nullptr, *g_probs = nullptr, *g_scores = nullptr;

    Impl(const Config& c, const Layout& l, int mb, int mt)
        : cfg(c), layout(l), max_b(mb), max_t(mt), layers(size_t(c.n_layers)),
          host_lengths(size_t(mb), 0) {
        if (mb <= 0 || mt <= 0 || mt > c.max_seq_len) throw Error("invalid model capacity");
#if RAWLM_HAS_CUBLAS
        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
#endif
        const size_t BT = checked_mul(size_t(mb), size_t(mt));
        const size_t D = size_t(c.d_model), F = size_t(c.d_ff), V = size_t(c.vocab_size);
        const size_t P = layout.num_params;
        alloc(params, P); alloc(grads, P); alloc(m, P); alloc(v, P);
        alloc(tokens, BT); alloc(lens, size_t(mb));
        alloc(embed, BT * D); alloc(final_norm, BT * D); alloc(final_inv, BT);
        alloc(logits, BT * V); alloc(dlogits, BT * V); alloc(losses, BT);
        const size_t A = BT * D, FF = BT * F;
        // One causal score/probability matrix per (batch, head): B*H*T*T.
        const size_t PP = attention_elements(mb, mt, c.n_heads);
        for (auto& layer : layers) {
            alloc(layer.norm1, A); alloc(layer.q, A); alloc(layer.k, A); alloc(layer.v, A);
            alloc(layer.probs, PP); alloc(layer.context, A); alloc(layer.projected, A);
            alloc(layer.residual1, A); alloc(layer.norm2, A); alloc(layer.gate, FF);
            alloc(layer.up, FF); alloc(layer.hidden, FF); alloc(layer.ff_out, A);
            alloc(layer.output, A); alloc(layer.inv1, BT); alloc(layer.inv2, BT);
        }
        for (size_t l = 0; l < layers.size(); ++l)
            layers[l].input = l == 0 ? embed : layers[l - 1].output;
        alloc(g_current, A); alloc(g_residual, A); alloc(g_ffout, A);
        alloc(g_hidden, FF); alloc(g_gate, FF); alloc(g_up, FF);
        alloc(g_ln, A); alloc(g_rmsnorm, A); alloc(g_projected, A); alloc(g_xin, A);
        alloc(g_context, A); alloc(g_q, A); alloc(g_k, A); alloc(g_v, A);
        alloc(g_lnfinal, A); alloc(g_probs, PP); alloc(g_scores, PP);
        CUDA_CHECK(cudaMemset(grads, 0, P * sizeof(float)));
        CUDA_CHECK(cudaMemset(m, 0, P * sizeof(float)));
        CUDA_CHECK(cudaMemset(v, 0, P * sizeof(float)));
    }

    ~Impl() {
        for (void* p : allocations) cudaFree(p);
#if RAWLM_HAS_CUBLAS
        if (handle) cublasDestroy(handle);
#endif
    }

    template <typename T>
    void alloc(T*& ptr, size_t count) {
        if (count == 0 || count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw Error("invalid allocation");
        void* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        ptr = static_cast<T*>(p);
        allocations.push_back(p);
    }

    void gemm(const float* A, const float* B, float* C,
              int m, int k, int n, bool ta, bool tb, float beta = 0.0f) {
#if RAWLM_HAS_CUBLAS
        const float alpha = 1.0f;
        // Row-major C[m,n] = op(A)[m,k] op(B)[k,n], expressed as the
        // transpose in cuBLAS' column-major convention.
        CUBLAS_CHECK(cublasSgemm(handle,
                                 tb ? CUBLAS_OP_T : CUBLAS_OP_N,
                                 ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                                 n, m, k, &alpha,
                                 B, tb ? k : n,
                                 A, ta ? m : k,
                                 &beta, C, n));
#else
        const int total = as_int(checked_mul(size_t(m), size_t(n)));
        gemm_fallback_kernel<<<blocks(total), 256>>>(A, B, C, m, k, n, ta, tb, beta);
        CUDA_CHECK(cudaGetLastError());
#endif
    }

    void set_batch(const Batch& batch) {
        validate_batch(cfg, batch);
        if (batch.batch > max_b || batch.seq_len > max_t)
            throw Error("batch exceeds model capacity");
        B = batch.batch; T = batch.seq_len;
        host_lengths = batch.lengths;
        CUDA_CHECK(cudaMemcpy(tokens, batch.tokens.data(),
                              batch.tokens.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(lens, batch.lengths.data(),
                              batch.lengths.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void forward() {
        if (B <= 0 || T <= 0) throw Error("no batch set");
        const int D = cfg.d_model, H = cfg.n_heads, dh = D / H, F = cfg.d_ff;
        const int V = cfg.vocab_size, BT = B * T;
        dim3 embed_grid(blocks(BT), D);
        embed_forward_kernel<<<embed_grid, 256>>>(tokens, lens, params + layout.off_tok_emb,
                                                  embed, B, T, D);
        for (int l = 0; l < cfg.n_layers; ++l) {
            Layer& c = layers[l];
            rmsnorm_forward_kernel<<<BT, 256, D * sizeof(float)>>>(
                c.input, params + layout.off_ln1[l], c.norm1, c.inv1, lens, B, T, D);
            gemm(c.norm1, params + layout.off_q[l], c.q, BT, D, D, false, false);
            gemm(c.norm1, params + layout.off_k[l], c.k, BT, D, D, false, false);
            gemm(c.norm1, params + layout.off_v[l], c.v, BT, D, D, false, false);
            const int rope_n = B * T * H * (dh / 2);
            rope_kernel<<<blocks(rope_n), 256>>>(c.q, c.k, B, T, H, dh, 1.0f);
            const int attn_n = B * H * T * T;
            attn_scores_kernel<<<blocks(attn_n), 256>>>(c.q, c.k, c.probs, lens,
                                                        B, T, H, dh);
            // c.probs is used as score storage first, then replaced by probs.
            softmax_forward_kernel<<<blocks(B * H * T), 256>>>(c.probs, c.probs,
                                                                lens, B, T, H);
            attn_out_kernel<<<blocks(BT * D), 256>>>(c.probs, c.v, c.context,
                                                      lens, B, T, H, dh);
            gemm(c.context, params + layout.off_out[l], c.projected,
                 BT, D, D, false, false);
            add_kernel<<<blocks(BT * D), 256>>>(c.input, c.projected, c.residual1, BT * D);
            rmsnorm_forward_kernel<<<BT, 256, D * sizeof(float)>>>(
                c.residual1, params + layout.off_ln2[l], c.norm2, c.inv2, lens, B, T, D);
            gemm(c.norm2, params + layout.off_gate[l], c.gate, BT, D, F, false, false);
            gemm(c.norm2, params + layout.off_up[l], c.up, BT, D, F, false, false);
            swiglu_forward_kernel<<<blocks(BT * F), 256>>>(c.gate, c.up, c.hidden, BT * F);
            gemm(c.hidden, params + layout.off_down[l], c.ff_out, BT, F, D, false, false);
            add_kernel<<<blocks(BT * D), 256>>>(c.residual1, c.ff_out, c.output, BT * D);
        }
        const float* final_input = layers.back().output;
        rmsnorm_forward_kernel<<<BT, 256, D * sizeof(float)>>>(
            final_input, params + layout.off_ln_final, final_norm, final_inv,
            lens, B, T, D);
        gemm(final_norm, params + layout.off_head, logits, BT, D, V, false, false);
        CUDA_CHECK(cudaGetLastError());
    }

    LossResult loss(bool write_grad) {
        const int V = cfg.vocab_size, BT = B * T;
        uint64_t total = 0, padding = 0;
        for (int b = 0; b < B; ++b) {
            if (host_lengths[b] >= 2) total += uint64_t(host_lengths[b] - 1);
            padding += uint64_t(T - host_lengths[b]);
        }
        if (total == 0) throw Error("no predicted positions");
        CUDA_CHECK(cudaMemset(dlogits, 0, size_t(BT) * V * sizeof(float)));
        loss_kernel<<<BT, 256>>>(logits, tokens, lens, losses, dlogits,
                                 B, T, V, 1.0f / float(total), write_grad);
        CUDA_CHECK(cudaGetLastError());
        std::vector<float> host_losses(size_t(BT), 0.0f);
        CUDA_CHECK(cudaMemcpy(host_losses.data(), losses, size_t(BT) * sizeof(float),
                              cudaMemcpyDeviceToHost));
        LossResult result;
        result.predicted_positions = total;
        result.row_final_ignored = uint64_t(B);
        result.padding_ignored = padding;
        for (float value : host_losses) result.cross_entropy_sum += double(value);
        result.val_lm_nll = result.cross_entropy_sum / double(total);
        return result;
    }

    void backward() {
        const int D = cfg.d_model, H = cfg.n_heads, dh = D / H, F = cfg.d_ff;
        const int V = cfg.vocab_size, BT = B * T;
        const size_t P = layout.num_params;
        CUDA_CHECK(cudaMemset(grads, 0, P * sizeof(float)));
        // Vocabulary head and final RMSNorm.
        gemm(final_norm, dlogits, grads + layout.off_head, D, BT, V, true, false, 1.0f);
        gemm(dlogits, params + layout.off_head, g_lnfinal, BT, V, D, false, true);
        rmsnorm_backward_dx_kernel<<<BT, 256>>>(layers.back().output,
            params + layout.off_ln_final, g_lnfinal, final_inv, g_current, lens, B, T, D);
        rmsnorm_backward_dw_kernel<<<blocks(D), 256>>>(layers.back().output,
            g_lnfinal, final_inv, grads + layout.off_ln_final, BT, D);

        const float scale = 1.0f / sqrtf(float(dh));
        const float* current_grad = g_current;
        for (int l = cfg.n_layers - 1; l >= 0; --l) {
            Layer& c = layers[l];
            CUDA_CHECK(cudaMemcpy(g_residual, current_grad, size_t(BT) * D * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(g_ffout, current_grad, size_t(BT) * D * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            // Down projection and SwiGLU.
            gemm(c.hidden, g_ffout, grads + layout.off_down[l], F, BT, D, true, false, 1.0f);
            gemm(g_ffout, params + layout.off_down[l], g_hidden, BT, D, F, false, true);
            swiglu_backward_kernel<<<blocks(BT * F), 256>>>(g_hidden, c.gate, c.up,
                                                             g_gate, g_up, BT * F);
            gemm(c.norm2, g_gate, grads + layout.off_gate[l], D, BT, F, true, false, 1.0f);
            gemm(c.norm2, g_up, grads + layout.off_up[l], D, BT, F, true, false, 1.0f);
            gemm(g_gate, params + layout.off_gate[l], g_ln, BT, F, D, false, true);
            gemm(g_up, params + layout.off_up[l], g_ln, BT, F, D, false, true, 1.0f);
            rmsnorm_backward_dx_kernel<<<BT, 256>>>(c.residual1,
                params + layout.off_ln2[l], g_ln, c.inv2, g_rmsnorm, lens, B, T, D);
            rmsnorm_backward_dw_kernel<<<blocks(D), 256>>>(c.residual1,
                g_ln, c.inv2, grads + layout.off_ln2[l], BT, D);
            add_inplace_kernel<<<blocks(BT * D), 256>>>(g_residual, g_rmsnorm, BT * D);

            // Attention output projection and the residual path.
            CUDA_CHECK(cudaMemcpy(g_projected, g_residual, size_t(BT) * D * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(g_xin, g_residual, size_t(BT) * D * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
            gemm(c.context, g_projected, grads + layout.off_out[l], D, BT, D, true, false, 1.0f);
            gemm(g_projected, params + layout.off_out[l], g_context, BT, D, D, false, true);
            const int attn_n = B * H * T * T;
            attn_dprobs_kernel<<<blocks(attn_n), 256>>>(g_context, c.v, g_probs,
                                                         lens, B, T, H, dh);
            attn_dv_kernel<<<blocks(BT * D), 256>>>(c.probs, g_context, g_v,
                                                     lens, B, T, H, dh);
            softmax_backward_kernel<<<blocks(B * H * T), 256>>>(c.probs, g_probs,
                                                                 g_scores, lens, B, T, H);
            attn_dk_kernel<<<blocks(BT * D), 256>>>(g_scores, c.q, g_k,
                                                     lens, B, T, H, dh, scale);
            attn_dq_kernel<<<blocks(BT * D), 256>>>(g_scores, c.k, g_q,
                                                     lens, B, T, H, dh, scale);
            const int rope_n = B * T * H * (dh / 2);
            rope_kernel<<<blocks(rope_n), 256>>>(g_q, g_k, B, T, H, dh, -1.0f);
            gemm(c.norm1, g_q, grads + layout.off_q[l], D, BT, D, true, false, 1.0f);
            gemm(c.norm1, g_k, grads + layout.off_k[l], D, BT, D, true, false, 1.0f);
            gemm(c.norm1, g_v, grads + layout.off_v[l], D, BT, D, true, false, 1.0f);
            gemm(g_q, params + layout.off_q[l], g_ln, BT, D, D, false, true);
            gemm(g_k, params + layout.off_k[l], g_ln, BT, D, D, false, true, 1.0f);
            gemm(g_v, params + layout.off_v[l], g_ln, BT, D, D, false, true, 1.0f);
            rmsnorm_backward_dx_kernel<<<BT, 256>>>(c.input,
                params + layout.off_ln1[l], g_ln, c.inv1, g_rmsnorm, lens, B, T, D);
            rmsnorm_backward_dw_kernel<<<blocks(D), 256>>>(c.input,
                g_ln, c.inv1, grads + layout.off_ln1[l], BT, D);
            add_inplace_kernel<<<blocks(BT * D), 256>>>(g_xin, g_rmsnorm, BT * D);
            current_grad = g_xin;
        }
        embed_backward_kernel<<<blocks(BT * D), 256>>>(tokens, lens, current_grad,
                                                        grads + layout.off_tok_emb, B, T, D);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void adamw(float lr, int step) {
        if (step <= 0) throw Error("optimizer step must be positive");
        const float beta1 = 0.9f, beta2 = 0.95f;
        const float bc1 = 1.0f - std::pow(beta1, float(step));
        const float bc2 = 1.0f - std::pow(beta2, float(step));
        const int n = as_int(layout.num_params);
        adamw_kernel<<<blocks(n), 256>>>(params, grads, m, v, n, lr,
                                         beta1, beta2, 1e-8f, 0.01f, bc1, bc2);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    }
};

CudaModel::CudaModel(const Config& cfg, int max_batch, int max_seq_len)
    : cfg_(cfg), layout_(compute_layout(cfg)), max_batch_(max_batch),
      max_seq_len_(max_seq_len) {
    impl_ = new Impl(cfg_, layout_, max_batch_, max_seq_len_);
}

CudaModel::~CudaModel() { delete impl_; }

void CudaModel::init(const std::vector<float>& host_params) {
    if (host_params.size() != layout_.num_params) throw Error("parameter count mismatch");
    CUDA_CHECK(cudaMemcpy(impl_->params, host_params.data(),
                          host_params.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(impl_->grads, 0, layout_.num_params * sizeof(float)));
    CUDA_CHECK(cudaMemset(impl_->m, 0, layout_.num_params * sizeof(float)));
    CUDA_CHECK(cudaMemset(impl_->v, 0, layout_.num_params * sizeof(float)));
}

void CudaModel::set_batch(const Batch& batch) {
    impl_->set_batch(batch);
    batch_ = batch.batch;
    seq_len_ = batch.seq_len;
}

void CudaModel::forward() { impl_->forward(); }
LossResult CudaModel::loss(bool write_grad) { return impl_->loss(write_grad); }
void CudaModel::backward() { impl_->backward(); }
void CudaModel::adamw_step(float lr, int step) { impl_->adamw(lr, step); }

std::vector<float> CudaModel::params() const {
    std::vector<float> out(layout_.num_params);
    CUDA_CHECK(cudaMemcpy(out.data(), impl_->params, out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return out;
}

std::vector<float> CudaModel::grads() const {
    std::vector<float> out(layout_.num_params);
    CUDA_CHECK(cudaMemcpy(out.data(), impl_->grads, out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return out;
}

std::vector<float> CudaModel::logits() const {
    std::vector<float> out(checked_mul(checked_mul(size_t(batch_), size_t(seq_len_)),
                                       size_t(cfg_.vocab_size)));
    CUDA_CHECK(cudaMemcpy(out.data(), impl_->logits, out.size() * sizeof(float),
                          cudaMemcpyDeviceToHost));
    return out;
}

}  // namespace rawlm
