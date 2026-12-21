// model.cu — Jev-style decision model (spec docs/implementation-spec.md section 2).
// Implements the MODEL_INTERFACE_JEV_V2 interface (docs/interface-changes.md IC-1).
//
// Architecture (bidirectional encoder, one forward pass -> K-option distribution):
//   - token embedding [vocab, d] (uint16 token ids); NO learned position embedding
//   - RoPE (base 10000) applied to q/k per head, standard pair formulation
//   - pre-RMSNorm + SwiGLU MLP, no biases anywhere
//   - BIDIRECTIONAL attention: no causal mask; padding masked via lens[]
//   - alternating attention: layer l uses FULL attention iff l % 3 == 2 (the
//     3rd, 6th, 9th, ... layer, 1-indexed); all other layers use sliding-window
//     attention with |t1 - t2| <= SLIDING_WINDOW (128)
//   - final RMSNorm, then readout head: hidden state at the [DECIDE] position
//     -> linear [d, k_max] -> logits beyond the example's K masked out ->
//     softmax over K. Loss = mean soft-target CE + brier_aux * mean Brier.
//
// loop5-c EXPERIMENT (grouped-query attention): Q keeps config.n_heads heads;
// K/V use GQA_KV_HEADS=2 heads (head dim dh unchanged). Q head h attends with
// KV head g = h / (H/H_kv) — contiguous groups of H/H_kv=2 Q heads share one
// KV head. W_k/W_v become [d, H_kv*dh] (was [d, d]); k/v activation buffers
// are [B*T, H_kv*dh]. RoPE is launched separately for q (H heads) and k
// (H_kv heads). Backward d_k/d_v sum over the Q heads in each KV group
// (fixed order, single writer per element — determinism preserved).
// Param count: 1005952 vs baseline 1071488 (-6.1%, the standard GQA trade).
//
// DETERMINISM (spec section 2/4): every accumulation in every kernel is a
// fixed-order reduction — NO atomicAdd anywhere. Parameter gradients are
// accumulated with single-writer-per-element kernels (+= by the owning
// thread); RMSNorm weight gradients use a two-stage reduction (per-block
// partials + fixed-order cross-block reduce); the embedding backward is a
// fixed-order scatter (thread per (token, dim) looping positions in order);
// per-example loss/metric values go to per-example device slots and are
// summed on the host in fixed order. Repeated runs with the same seed and
// step count are bit-identical (verify with --max-steps).
//
// Optimizer (unchanged constants from gridworld, spec section 2): Muon on the
// 2D projection matrices (q/k/v/out, gate/up/down) with muon_lr 0.0025,
// momentum 0.95, decoupled wd 0.5, 5 Newton-Schulz quintic steps; AdamW
// (lr from step(lr), betas 0.9/0.95, eps 1e-8, wd 0.1) on the token embedding,
// all RMSNorm weights, and the readout head.
//
// Kernel math was validated against an independent float64 reference plus a
// kernel-faithful float32 simulation (finite-difference gradient checks,
// determinism, padding invariance) before this translation.

#include "model.h"

#ifndef MODEL_INTERFACE_JEV_V2
#error "src/model.cu implements the Jev v2 model interface (MODEL_INTERFACE_JEV_V2). Apply the v2 src/model.h specified in docs/interface-changes.md (IC-1) before building."
#endif

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                     cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

// ---------------------------------------------------------------------------
// Architecture constants (spec section 2)
// ---------------------------------------------------------------------------

static constexpr int SLIDING_WINDOW = 128;   // local attention: |t1-t2| <= 128
static constexpr float ROPE_BASE = 10000.0f;
static constexpr int GQA_KV_HEADS = 2;       // loop5-c: KV heads (Q keeps n_heads)
static constexpr int TILE = 16;              // matmul tile
static constexpr int RM_BLOCK = 256;         // rmsnorm block (power of two)
static constexpr int DW_ROWS_PER_BLOCK = 8;  // rmsnorm dw stage-1 rows/block

// Per-layer attention window: -1 = full bidirectional attention.
// Every 3rd layer (0-indexed l % 3 == 2, i.e. the 3rd/6th/9th... layer) is
// full; all others are sliding-window. One-line change if a different phase
// is wanted.
static int layer_window(int l) {
    return (l % 3 == 2) ? -1 : SLIDING_WINDOW;
}

// ---------------------------------------------------------------------------
// CUDA kernels — forward pass
// ---------------------------------------------------------------------------

// Embedding: out[idx,d] = tok_emb[token[idx],d] for valid positions, else 0.
// tokens are uint16; padding (t >= lens[b]) is zeroed regardless of token id.
__global__ void embed_forward_kernel(const uint16_t* tokens, const int32_t* lens,
                                     const float* tok_emb, float* out,
                                     int B, int T, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B*T
    int i = blockIdx.y;                               // over d
    if (idx >= B * T || i >= d) return;
    int b = idx / T;
    int t = idx % T;
    if (t >= lens[b]) {
        out[idx * d + i] = 0.0f;
        return;
    }
    int tok = (int)tokens[idx];
    out[idx * d + i] = tok_emb[tok * d + i];
}

// RMSNorm forward: y[r,i] = x[r,i] / rms(x[r,:]) * w[i].
// One block per row, RM_BLOCK threads, fixed-order tree reduction for ss.
__global__ void rmsnorm_forward_kernel(const float* x, const float* w, float* y,
                                       int rows, int d) {
    int r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ float smem[];  // d floats: row cache
    float* row = &smem[0];
    const float* xr = &x[r * d];
    float* yr = &y[r * d];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        row[i] = xr[i];
        ss += xr[i] * xr[i];
    }
    __shared__ float ss_shared[RM_BLOCK];
    ss_shared[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ss_shared[threadIdx.x] += ss_shared[threadIdx.x + s];
        __syncthreads();
    }
    float rstd = rsqrtf(ss_shared[0] / d + 1e-6f);
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        yr[i] = row[i] * rstd * w[i];
    }
}

// Matmul: C[m,n] = A[m,k] @ B[k,n]. Tiled, fixed accumulation order.
__global__ void matmul_kernel(const float* A, const float* B, float* C,
                              int m, int k, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;
    for (int t = 0; t < (k + TILE - 1) / TILE; t++) {
        int a_col = t * TILE + threadIdx.x;
        int b_row = t * TILE + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? A[row * k + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? B[b_row * n + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE; i++) {
            sum += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) C[row * n + col] = sum;
}

// RoPE: in-place rotary embedding on ONE buffer (flat [B*T*H*dh], H heads of
// dim dh). sign = +1 forward, -1 inverse (backward). Thread idx over
// B*T*H*(dh/2); each thread rotates one (2j, 2j+1) pair at one (b, t, h) —
// disjoint pairs, no cross-thread interference. dh must be even (checked in
// init). loop5-c GQA: launched separately for q (H_q heads) and k (H_kv
// heads), since the two buffers have different head counts.
__global__ void rope_kernel(float* x, int B, int T, int H, int dh,
                            float sign) {
    int half = dh / 2;
    int total = B * T * H * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int pair = idx % half;
    int tmp = idx / half;
    int h = tmp % H;
    tmp /= H;
    int t = tmp % T;
    int b = tmp / T;
    int j = pair;
    float theta = powf(ROPE_BASE, -2.0f * (float)j / (float)dh);
    float angle = sign * ((float)t * theta);
    float c = cosf(angle);
    float s = sinf(angle);
    int base = ((b * T + t) * H + h) * dh + 2 * j;
    float x0 = x[base], x1 = x[base + 1];
    x[base] = x0 * c - x1 * s;
    x[base + 1] = x0 * s + x1 * c;
}

// Attention scores (loop5-c GQA): scores[bh,t1,t2] = q_h · k_{g(h)} * (1/sqrt(dh))
// if the position pair is valid, else -inf. bh indexes B*H Q-heads; Q head h
// uses KV head g = h / (H/H_kv). q rows have stride H*dh, k rows H_kv*dh.
// BIDIRECTIONAL: valid = t1 < len && t2 < len &&
// (window < 0 || |t1-t2| <= window). window = -1 for full-attention layers.
__global__ void attn_scores_kernel(const float* q, const float* k, float* scores,
                                   const int32_t* lens, int B, int T, int H, int H_kv,
                                   int dh, int window) {
    int t2 = blockIdx.x * blockDim.x + threadIdx.x;
    int t1 = blockIdx.y * blockDim.y + threadIdx.y;
    int bh = blockIdx.z;  // b * H + h (H = Q heads)
    if (t1 >= T || t2 >= T) return;
    int b = bh / H;
    int h = bh % H;
    int g = h / (H / H_kv);
    int dq = H * dh;
    int dk = H_kv * dh;
    int len = lens[b];
    float* s = &scores[bh * T * T];
    if (t1 >= len || t2 >= len || (window >= 0 && abs(t1 - t2) > window)) {
        s[t1 * T + t2] = -INFINITY;
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < dh; i++) {
        sum += q[(b * T + t1) * dq + h * dh + i] * k[(b * T + t2) * dk + g * dh + i];
    }
    float scale = 1.0f / sqrtf((float)dh);
    s[t1 * T + t2] = sum * scale;
}

// Row softmax over scores[bh, t1, :]. One thread per (t1, bh) row.
// Rows with t1 >= len are all zero. Invalid entries are -inf and contribute
// exp(-inf) = 0, so max/sum run over ALL t2 in fixed order with no mask
// logic. Every valid row contains at least itself (finite score), so sum >= 1.
__global__ void softmax_forward_kernel(const float* scores, float* probs,
                                       const int32_t* lens, int B, int T, int H) {
    int t1 = blockIdx.x;
    int bh = blockIdx.y;
    if (t1 >= T || bh >= B * H) return;
    int b = bh / H;
    int len = lens[b];
    const float* s = &scores[bh * T * T + t1 * T];
    float* p = &probs[bh * T * T + t1 * T];
    if (t1 >= len) {
        for (int t2 = 0; t2 < T; t2++) p[t2] = 0.0f;
        return;
    }
    float maxv = -INFINITY;
    for (int t2 = 0; t2 < T; t2++) maxv = fmaxf(maxv, s[t2]);
    float sum = 0.0f;
    for (int t2 = 0; t2 < T; t2++) {
        p[t2] = expf(s[t2] - maxv);
        sum += p[t2];
    }
    float inv = 1.0f / sum;
    for (int t2 = 0; t2 < T; t2++) p[t2] *= inv;
}

// Attention output (loop5-c GQA): out[b,t1,h,i] = sum_{t2=0}^{T-1}
// probs[bh,t1,t2] * v[b,t2,g(h),i]. out rows have stride H*dh (Q heads), v
// rows H_kv*dh. probs are exactly 0 at masked/padding positions, so no mask
// logic is needed here; padding rows sum to exactly 0.
__global__ void attn_out_kernel(const float* probs, const float* v, float* out,
                                int B, int T, int H, int H_kv, int dh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // over dh
    int t1 = blockIdx.y;                            // over T
    int bh = blockIdx.z;                            // over B*H (Q heads)
    if (i >= dh || t1 >= T || bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int g = h / (H / H_kv);
    int dq = H * dh;
    int dk = H_kv * dh;
    const float* p = &probs[bh * T * T + t1 * T];
    float sum = 0.0f;
    for (int t2 = 0; t2 < T; t2++) {
        sum += p[t2] * v[(b * T + t2) * dk + g * dh + i];
    }
    out[(b * T + t1) * dq + h * dh + i] = sum;
}

// SiLU: y[i] = x[i] * sigmoid(x[i])
__global__ void silu_forward_kernel(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = x[i] / (1.0f + expf(-x[i]));
}

// Element-wise multiply: y[i] = a[i] * b[i]
__global__ void mul_kernel(const float* a, const float* b, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = a[i] * b[i];
}

// Element-wise add: y[i] = a[i] + b[i]
__global__ void add_kernel(const float* a, const float* b, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = a[i] + b[i];
}

// Readout head forward. One block per example b (128 threads).
//   phase 1 (thread 0): find the [DECIDE] position p in [0, len); if absent
//           (e.g. truncated sequence) fall back to len-1 and set found=0.
//   phase 2: logits[b,k] = sum_i h[i] * W_head[i,k] for all k < k_max,
//            h = lnfinal[b, p, :] (cached in shared memory).
//   phase 3 (thread 0): masked softmax over k < K (logits for k >= K are
//            ignored and probs written as exactly 0); in train mode also
//            per-example nll/brier and dlogits = d(loss)/d(logits) scaled by
//            1/B, including the brier_aux term:
//              CE:    (p_k - t_k) / B
//              Brier: brier_aux * 2 p_k ((p_k - t_k) - sum_j p_j (p_j - t_j)) / B
__global__ void head_forward_kernel(const float* lnfinal, const uint16_t* tokens,
                                    const int32_t* lens, const int32_t* ks,
                                    int decide_id, const float* W_head,
                                    const float* targets, float brier_aux,
                                    float* logits, float* probs,
                                    int32_t* decide_pos, int32_t* found,
                                    float* dlogits, float* ex_nll, float* ex_brier,
                                    int B, int T, int d, int k_max, int train_mode) {
    int b = blockIdx.x;
    if (b >= B) return;
    extern __shared__ float smem[];  // h[d]
    float* h = &smem[0];
    __shared__ int s_pos;
    __shared__ int s_found;
    int len = lens[b];
    if (threadIdx.x == 0) {
        int p = -1;
        for (int t = 0; t < len; t++) {
            if ((int)tokens[b * T + t] == decide_id) { p = t; break; }
        }
        int f = 1;
        if (p < 0) { p = len - 1; f = 0; }
        s_pos = p;
        s_found = f;
    }
    __syncthreads();
    int p = s_pos;
    if (threadIdx.x == 0) {
        decide_pos[b] = p;
        found[b] = s_found;
    }
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        h[i] = lnfinal[(b * T + p) * d + i];
    }
    __syncthreads();
    for (int k = threadIdx.x; k < k_max; k += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < d; i++) acc += h[i] * W_head[i * k_max + k];
        logits[b * k_max + k] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int K = ks[b];
        float maxv = -INFINITY;
        for (int k = 0; k < K; k++) maxv = fmaxf(maxv, logits[b * k_max + k]);
        float sum = 0.0f;
        for (int k = 0; k < K; k++) sum += expf(logits[b * k_max + k] - maxv);
        float log_sum = logf(sum);
        float nll = 0.0f, brier = 0.0f, dot = 0.0f;
        for (int k = 0; k < k_max; k++) {
            float logp = 0.0f, p_k = 0.0f;
            if (k < K) {
                logp = (logits[b * k_max + k] - maxv) - log_sum;
                p_k = expf(logp);
            }
            probs[b * k_max + k] = p_k;
            if (train_mode && k < K) {
                float t_k = targets[b * k_max + k];
                nll -= t_k * logp;
                float diff = p_k - t_k;
                brier += diff * diff;
                dot += p_k * diff;
            }
        }
        if (train_mode) {
            ex_nll[b] = nll;
            ex_brier[b] = brier;
            float invB = 1.0f / (float)B;
            for (int k = 0; k < k_max; k++) {
                float g = 0.0f;
                if (k < K) {
                    float t_k = targets[b * k_max + k];
                    float p_k = probs[b * k_max + k];
                    g = (p_k - t_k) * invB;
                    if (brier_aux > 0.0f) {
                        g += brier_aux * 2.0f * p_k * ((p_k - t_k) - dot) * invB;
                    }
                }
                dlogits[b * k_max + k] = g;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// CUDA kernels — backward pass (all deterministic: single writer per output
// element, fixed-order accumulation; NO atomicAdd anywhere)
// ---------------------------------------------------------------------------

// Head backward, weight gradient: dW[i,k] += sum_b dlogits[b,k] * h_b[i],
// h_b = lnfinal[b, decide_pos[b], :]. Thread per (i,k); fixed order over b.
__global__ void head_backward_dw_kernel(const float* lnfinal, const int32_t* decide_pos,
                                        const float* dlogits, float* dW,
                                        int B, int T, int d, int k_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over d * k_max
    if (idx >= d * k_max) return;
    int i = idx / k_max;
    int k = idx % k_max;
    float acc = 0.0f;
    for (int b = 0; b < B; b++) {
        int p = decide_pos[b];
        acc += dlogits[b * k_max + k] * lnfinal[(b * T + p) * d + i];
    }
    dW[i * k_max + k] += acc;
}

// Head backward, input gradient: scatter g_b[i] = sum_k dlogits[b,k] * W[i,k]
// into d_lnfinal at (b, decide_pos[b]). Thread per (b,i); decide_pos is unique
// per b so every element has exactly one writer. d_lnfinal must be zeroed first.
__global__ void head_backward_dh_kernel(const float* W_head, const int32_t* decide_pos,
                                        const float* dlogits, float* d_lnfinal,
                                        int B, int T, int d, int k_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B * d
    if (idx >= B * d) return;
    int b = idx / d;
    int i = idx % d;
    int p = decide_pos[b];
    float acc = 0.0f;
    for (int k = 0; k < k_max; k++) {
        acc += dlogits[b * k_max + k] * W_head[i * k_max + k];
    }
    d_lnfinal[(b * T + p) * d + i] = acc;
}

// RMSNorm backward, input gradient only (weight gradient is the two-stage
// reduction below). One block per row; fixed-order tree reductions for ss
// and dot. dx[r,i] = rstd*dy[r,i]*w[i] - (rstd^3/d)*dot*x[r,i],
// dot = sum_j dy[r,j]*w[j]*x[r,j].
__global__ void rmsnorm_backward_dx_kernel(const float* x, const float* w,
                                           const float* dy, float* dx,
                                           int rows, int d) {
    int r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ float smem[];  // xr[d] + dyr[d]
    float* xr = &smem[0];
    float* dyr = &smem[d];
    __shared__ float ss_shared[RM_BLOCK];
    __shared__ float dot_shared[RM_BLOCK];
    const float* x_row = &x[r * d];
    const float* dy_row = &dy[r * d];
    float* dx_row = &dx[r * d];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        xr[i] = x_row[i];
        dyr[i] = dy_row[i];
        ss += xr[i] * xr[i];
    }
    ss_shared[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) ss_shared[threadIdx.x] += ss_shared[threadIdx.x + s];
        __syncthreads();
    }
    float rstd = rsqrtf(ss_shared[0] / d + 1e-6f);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        dot += dyr[i] * w[i] * xr[i];
    }
    dot_shared[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) dot_shared[threadIdx.x] += dot_shared[threadIdx.x + s];
        __syncthreads();
    }
    float coeff = rstd * rstd * rstd / d * dot_shared[0];
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        dx_row[i] = rstd * dyr[i] * w[i] - coeff * xr[i];
    }
}

// RMSNorm weight gradient, stage 1 of 2 (deterministic replacement for the
// old atomicAdd): one block per chunk of DW_ROWS_PER_BLOCK rows; each block
// accumulates partials[c, i] = sum over its rows of dy[r,i]*x[r,i]*rstd_r
// (per-row rstd via fixed-order tree reduction; per-column accumulation is
// single-threaded per element). Stage 2 reduces over chunks in fixed order.
__global__ void rmsnorm_dw_partials_kernel(const float* x, const float* dy,
                                           float* partials, int rows, int d) {
    int c = blockIdx.x;
    int r0 = c * DW_ROWS_PER_BLOCK;
    if (r0 >= rows) return;
    int r1 = min(r0 + DW_ROWS_PER_BLOCK, rows);
    extern __shared__ float smem[];  // acc[d]
    float* acc = &smem[0];
    __shared__ float ss_shared[RM_BLOCK];
    for (int i = threadIdx.x; i < d; i += blockDim.x) acc[i] = 0.0f;
    __syncthreads();
    for (int r = r0; r < r1; r++) {
        const float* xr = &x[r * d];
        const float* dyr = &dy[r * d];
        float ss = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) ss += xr[i] * xr[i];
        ss_shared[threadIdx.x] = ss;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) ss_shared[threadIdx.x] += ss_shared[threadIdx.x + s];
            __syncthreads();
        }
        float rstd = rsqrtf(ss_shared[0] / d + 1e-6f);
        __syncthreads();  // all threads done reading ss_shared before next row
        for (int i = threadIdx.x; i < d; i += blockDim.x) {
            acc[i] += dyr[i] * xr[i] * rstd;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        partials[c * d + i] = acc[i];
    }
}

// RMSNorm weight gradient, stage 2 of 2: single block, fixed order over
// chunks. dw[i] += sum_c partials[c, i].
__global__ void rmsnorm_dw_reduce_kernel(const float* partials, float* dw,
                                         int chunks, int d) {
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < chunks; c++) acc += partials[c * d + i];
        dw[i] += acc;
    }
}

// Matmul backward A: dA[m,k] = dC[m,n] @ B[k,n]^T. Tiled, fixed order.
__global__ void matmul_backward_a_kernel(const float* dC, const float* B, float* dA,
                                         int m, int k, int n) {
    __shared__ float dCs[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;  // over m
    int col = blockIdx.x * TILE + threadIdx.x;  // over k
    float sum = 0.0f;
    for (int t = 0; t < (n + TILE - 1) / TILE; t++) {
        int dc_col = t * TILE + threadIdx.x;
        dCs[threadIdx.y][threadIdx.x] = (row < m && dc_col < n) ? dC[row * n + dc_col] : 0.0f;
        int b_row = blockIdx.x * TILE + threadIdx.y;  // k index
        int b_col = t * TILE + threadIdx.x;           // n index
        Bs[threadIdx.y][threadIdx.x] = (b_row < k && b_col < n) ? B[b_row * n + b_col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE; i++) {
            sum += dCs[threadIdx.y][i] * Bs[threadIdx.x][i];
        }
        __syncthreads();
    }
    if (row < m && col < k) dA[row * k + col] = sum;
}

// Matmul backward B (accumulating): dB[k,n] += A[m,k]^T @ dC[m,n].
// Tiled, fixed order; single writer per element so += is deterministic and
// supports gradient accumulation across train_batch calls between zero_grad.
__global__ void matmul_backward_b_accum_kernel(const float* A, const float* dC,
                                               float* dB, int m, int k, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float dCs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;  // over k
    int col = blockIdx.x * TILE + threadIdx.x;  // over n
    float sum = 0.0f;
    for (int t = 0; t < (m + TILE - 1) / TILE; t++) {
        int a_row = t * TILE + threadIdx.y;
        int dc_row = t * TILE + threadIdx.y;
        int a_col = blockIdx.y * TILE + threadIdx.x;  // k index
        As[threadIdx.y][threadIdx.x] = (a_row < m && a_col < k) ? A[a_row * k + a_col] : 0.0f;
        dCs[threadIdx.y][threadIdx.x] = (dc_row < m && col < n) ? dC[dc_row * n + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE; i++) {
            sum += As[i][threadIdx.y] * dCs[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < k && col < n) dB[row * n + col] += sum;
}

// SiLU backward: dx[i] = dy[i] * silu'(x[i])
__global__ void silu_backward_kernel(const float* x, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 1.0f / (1.0f + expf(-x[i]));
    dx[i] = dy[i] * s * (1.0f + x[i] * (1.0f - s));
}

// Attention backward, d_probs (loop5-c GQA): d_probs[bh,t1,t2] = sum_i
// d_attn_out[b,t1,h,i] * v[b,t2,g(h),i]. Thread per (bh,t1,t2); fixed order
// over i. No mask needed: entries at invalid pairs are multiplied by probs=0
// downstream.
__global__ void attn_dprobs_kernel(const float* d_attn_out, const float* v,
                                   float* d_probs, int B, int T, int H, int H_kv,
                                   int dh) {
    int total = B * H * T * T;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t2 = idx % T;
    int t1 = (idx / T) % T;
    int bh = idx / (T * T);
    int b = bh / H;
    int h = bh % H;
    int g = h / (H / H_kv);
    int dq = H * dh;
    int dk = H_kv * dh;
    float acc = 0.0f;
    for (int i = 0; i < dh; i++) {
        acc += d_attn_out[(b * T + t1) * dq + h * dh + i] *
               v[(b * T + t2) * dk + g * dh + i];
    }
    d_probs[idx] = acc;
}

// Softmax backward: d_scores = probs * (d_probs - sum_t2 d_probs*probs).
// One thread per (t1, bh) row, fixed order over t2. No mask needed: probs
// are exactly 0 at invalid positions, so those d_scores come out 0.
__global__ void softmax_backward_kernel(const float* probs, const float* d_probs,
                                        float* d_scores, int B, int T, int H) {
    int t1 = blockIdx.x;
    int bh = blockIdx.y;
    if (t1 >= T || bh >= B * H) return;
    const float* p = &probs[bh * T * T + t1 * T];
    const float* dp = &d_probs[bh * T * T + t1 * T];
    float* ds = &d_scores[bh * T * T + t1 * T];
    float dot = 0.0f;
    for (int t2 = 0; t2 < T; t2++) dot += dp[t2] * p[t2];
    for (int t2 = 0; t2 < T; t2++) ds[t2] = p[t2] * (dp[t2] - dot);
}

// Attention backward, d_v (loop5-c GQA): thread per flat element
// (pos = b*T+t2, i2) of the [B*T, H_kv*dh] d_v buffer. Each KV head g is
// shared by group = H/H_kv Q heads, so d_v[b,t2,g,i] sums over t1 AND over
// the Q heads h in g's group:
//   d_v[...] = sum_{h in group(g)} sum_{t1} probs[bh_h,t1,t2] * d_attn_out[b,t1,h,i]
// Fixed order (h ascending, then t1 ascending); single writer per element.
// probs=0 at invalid pairs.
__global__ void attn_dv_kernel(const float* probs, const float* d_attn_out,
                               float* d_v, int B, int T, int H, int H_kv, int dh) {
    int dq = H * dh;
    int dk = H_kv * dh;
    int group = H / H_kv;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B*T*dk
    if (idx >= B * T * dk) return;
    int pos = idx / dk;
    int i2 = idx % dk;
    int b = pos / T;
    int t2 = pos % T;
    int g = i2 / dh;
    int i = i2 % dh;
    float acc = 0.0f;
    for (int hh = 0; hh < group; hh++) {
        int h = g * group + hh;
        int bh = b * H + h;
        for (int t1 = 0; t1 < T; t1++) {
            acc += probs[bh * T * T + t1 * T + t2] *
                   d_attn_out[(b * T + t1) * dq + h * dh + i];
        }
    }
    d_v[idx] = acc;
}

// Attention backward, d_k (loop5-c GQA): thread per flat element of the
// [B*T, H_kv*dh] d_k buffer:
//   d_k[b,t2,g,i] = sum_{h in group(g)} sum_{t1} d_scores[bh_h,t1,t2] * q[b,t1,h,i]
// (times scale). Fixed order; single writer per element.
__global__ void attn_dk_kernel(const float* d_scores, const float* q,
                               float* d_k, int B, int T, int H, int H_kv, int dh,
                               float scale) {
    int dq = H * dh;
    int dk = H_kv * dh;
    int group = H / H_kv;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B*T*dk
    if (idx >= B * T * dk) return;
    int pos = idx / dk;
    int i2 = idx % dk;
    int b = pos / T;
    int t2 = pos % T;
    int g = i2 / dh;
    int i = i2 % dh;
    float acc = 0.0f;
    for (int hh = 0; hh < group; hh++) {
        int h = g * group + hh;
        int bh = b * H + h;
        for (int t1 = 0; t1 < T; t1++) {
            acc += d_scores[bh * T * T + t1 * T + t2] *
                   q[(b * T + t1) * dq + h * dh + i];
        }
    }
    d_k[idx] = acc * scale;
}

// Attention backward, d_q (loop5-c GQA): thread per flat element
// (pos = b*T+t1, i) of the [B*T, H*dh] d_q buffer:
//   d_q[b,t1,h,i] = sum_{t2} d_scores[bh,t1,t2] * k[b,t2,g(h),i] * scale.
// Fixed order over t2; single writer per element.
__global__ void attn_dq_kernel(const float* d_scores, const float* k,
                               float* d_q, int B, int T, int H, int H_kv, int dh,
                               float scale) {
    int dq = H * dh;
    int dk = H_kv * dh;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B*T*dq
    if (idx >= B * T * dq) return;
    int pos = idx / dq;
    int i = idx % dq;
    int b = pos / T;
    int t1 = pos % T;
    int h = i / dh;
    int ii = i % dh;
    int g = h / (H / H_kv);
    int bh = b * H + h;
    float acc = 0.0f;
    for (int t2 = 0; t2 < T; t2++) {
        acc += d_scores[bh * T * T + t1 * T + t2] *
               k[(b * T + t2) * dk + g * dh + ii];
    }
    d_q[idx] = acc * scale;
}

// Embedding backward (deterministic replacement for the old atomicAdd
// scatter): thread per (token, dim-stride); loops over all positions in
// fixed order, skipping padding and non-matching tokens, then accumulates
// once into d_tok_emb[tok, i]. Single writer per element.
// Cost is O(V * B*T * d); fine for the template-scale vocabularies this
// task uses (word-level tokenizer, vocab well under 65536).
__global__ void embed_backward_kernel(const uint16_t* tokens, const int32_t* lens,
                                      const float* dx, float* d_tok_emb,
                                      int B, int T, int d, int V) {
    int tok = blockIdx.x;
    if (tok >= V) return;
    int bt = B * T;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0.0f;
        for (int pos = 0; pos < bt; pos++) {
            int b = pos / T;
            int t = pos % T;
            if (t >= lens[b]) continue;
            if ((int)tokens[pos] == tok) acc += dx[pos * d + i];
        }
        d_tok_emb[tok * d + i] += acc;
    }
}

// ---------------------------------------------------------------------------
// Optimizer kernels (Muon + AdamW hybrid; constants unchanged from gridworld)
// ---------------------------------------------------------------------------

// AdamW optimizer step.
__global__ void adamw_kernel(float* params, const float* grads, float* m, float* v,
                              int n, float lr, float beta1, float beta2,
                              float eps, float wd, float bc1, float bc2) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grads[i];
    m[i] = beta1 * m[i] + (1.0f - beta1) * g;
    v[i] = beta2 * v[i] + (1.0f - beta2) * g * g;
    float m_hat = m[i] / bc1;
    float v_hat = v[i] / bc2;
    params[i] -= lr * (m_hat / (sqrtf(v_hat) + eps) + wd * params[i]);
}

// Zero a float buffer.
__global__ void zero_kernel(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

// Scale a float buffer in-place: x[i] *= scale
__global__ void scale_kernel(float* x, int n, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

// Muon momentum buffer update: B[i] = momentum * B[i] + G[i]
__global__ void muon_momentum_kernel(float* B, const float* G, int n, float momentum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    B[i] = momentum * B[i] + G[i];
}

// Sum of squares of a buffer (single-block fixed-order reduction).
__global__ void ns_sumsq_kernel(const float* x, float* out, int n) {
    __shared__ float s[256];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += x[i] * x[i];
    s[threadIdx.x] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = s[0];
}

// X = B / (||B||_F + 1e-7), written into W with the smaller side first.
__global__ void muon_normalize_kernel(const float* B, float* W, const float* norm_sq,
                                      int R, int C, bool transposed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = R * C;
    if (idx >= n) return;
    float denom = sqrtf(norm_sq[0]) + 1e-7f;
    if (transposed) {
        int u = idx / R, v = idx % R;
        W[idx] = B[v * C + u] / denom;
    } else {
        W[idx] = B[idx] / denom;
    }
}

// A[r,r] = W[r,c] @ W[r,c]^T
__global__ void ns_gram_kernel(const float* W, float* A, int r, int c) {
    __shared__ float SA[TILE][TILE];
    __shared__ float SB[TILE][TILE];
    int i = blockIdx.y * TILE + threadIdx.y;
    int j = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;
    for (int t = 0; t < (c + TILE - 1) / TILE; t++) {
        int kk = t * TILE + threadIdx.x;
        SA[threadIdx.y][threadIdx.x] = (i < r && kk < c) ? W[i * c + kk] : 0.0f;
        int kk2 = t * TILE + threadIdx.y;
        SB[threadIdx.x][threadIdx.y] = (j < r && kk2 < c) ? W[j * c + kk2] : 0.0f;
        __syncthreads();
        for (int m = 0; m < TILE; m++) {
            sum += SA[threadIdx.y][m] * SB[threadIdx.x][m];
        }
        __syncthreads();
    }
    if (i < r && j < r) A[i * r + j] = sum;
}

// Bm[i] = b * A[i] + c * A2[i]
__global__ void ns_combine_kernel(const float* A, const float* A2, float* Bm,
                                  int n, float b, float c) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Bm[i] = b * A[i] + c * A2[i];
}

// Wnext[i] = a * W[i] + T[i]
__global__ void ns_update_kernel(const float* W, const float* T, float* Wnext,
                                 int n, float a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    Wnext[i] = a * W[i] + T[i];
}

// P[R,C] -= lr_factor * X (X held in W with the smaller side first).
__global__ void muon_apply_kernel(float* P, const float* W, int R, int C,
                                  bool transposed, float lr_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int n = R * C;
    if (idx >= n) return;
    float x;
    if (transposed) {
        int i = idx / C, j = idx % C;
        x = W[j * R + i];
    } else {
        x = W[idx];
    }
    P[idx] -= lr_factor * x;
}

// ---------------------------------------------------------------------------
// CUDA Model implementation (v2 interface)
// ---------------------------------------------------------------------------

class CudaModel : public Model {
public:
    // Device buffers: params / grads / optimizer state
    float* d_params_ = nullptr;
    float* d_grads_ = nullptr;
    float* d_m_ = nullptr;   // AdamW first moment / Muon momentum (disjoint segments)
    float* d_v_ = nullptr;   // AdamW second moment (AdamW segments only)
    int adam_step_ = 0;

    // Muon / Newton-Schulz scratch buffers
    float* d_ns_w1_ = nullptr;
    float* d_ns_w2_ = nullptr;
    float* d_ns_t_ = nullptr;
    float* d_ns_a_ = nullptr;
    float* d_ns_a2_ = nullptr;
    float* d_ns_b_ = nullptr;
    float* d_ns_norm_ = nullptr;

    // Parameter offsets (computed in init; layout documented there)
    int off_tok_emb_ = 0;
    std::vector<int> off_ln1_, off_q_, off_k_, off_v_, off_out_;
    std::vector<int> off_ln2_, off_gate_, off_up_, off_down_;
    int off_ln_final_ = 0, off_head_ = 0;

    // Capacity (buffers are sized for max_B_ x max_T_; grown on demand)
    int max_B_ = 0, max_T_ = 0, max_bt_ = 0;
    // loop5-c GQA dims (set in init): KV head count and K/V row width
    int H_kv_ = 0, k_dim_ = 0;

    // Forward activations (single buffers, reused per layer)
    float *d_x_ = nullptr, *d_ln1_ = nullptr, *d_q_ = nullptr, *d_k_ = nullptr,
          *d_v_act_ = nullptr, *d_scores_ = nullptr, *d_probs_ = nullptr,
          *d_attn_out_ = nullptr, *d_proj_ = nullptr, *d_xmid_ = nullptr,
          *d_ln2_ = nullptr, *d_gate_pre_ = nullptr, *d_gate_act_ = nullptr,
          *d_up_out_ = nullptr, *d_mlp_h_ = nullptr, *d_mlp_out_ = nullptr,
          *d_lnfinal_ = nullptr;
    // Backward activations
    float *d_g_lnfinal_ = nullptr, *d_g_x_ = nullptr, *d_g_mlp_h_ = nullptr,
          *d_g_gate_act_ = nullptr, *d_g_up_out_ = nullptr, *d_g_gate_pre_ = nullptr,
          *d_g_ln2_ = nullptr, *d_g_ln2_b_ = nullptr, *d_g_xmid_ln_ = nullptr,
          *d_g_xmid_ = nullptr, *d_g_attn_out_ = nullptr, *d_g_probs_ = nullptr,
          *d_g_scores_ = nullptr, *d_g_q_ = nullptr, *d_g_k_ = nullptr,
          *d_g_v_ = nullptr, *d_g_ln1_ = nullptr, *d_g_ln1_b_ = nullptr,
          *d_g_xin_ln_ = nullptr;
    // Saved per-layer activations for backward (train mode only)
    std::vector<float*> d_saved_xin_, d_saved_ln1_, d_saved_q_, d_saved_k_,
        d_saved_v_, d_saved_attn_out_, d_saved_xmid_, d_saved_ln2_,
        d_saved_gate_pre_, d_saved_up_out_;
    float* d_x_final_ = nullptr;  // x before final RMSNorm
    // RMSNorm dw two-stage reduction scratch
    float* d_dw_partials_ = nullptr;
    // Head outputs / per-example values
    float *d_logits_ = nullptr, *d_probs_head_ = nullptr, *d_dlogits_ = nullptr,
          *d_ex_nll_ = nullptr, *d_ex_brier_ = nullptr;
    int32_t* d_decide_pos_ = nullptr;
    int32_t* d_found_ = nullptr;
    // Inputs (device copies)
    uint16_t* d_tokens_ = nullptr;
    int32_t *d_lens_ = nullptr, *d_ks_ = nullptr;
    float* d_targets_ = nullptr;

    bool warned_missing_decide_ = false;

    std::string device_name() const override { return "cuda:0"; }

    float peak_memory_mb() const override {
        size_t free_bytes = 0, total_bytes = 0;
        cudaMemGetInfo(&free_bytes, &total_bytes);
        return (total_bytes - free_bytes) / (1024.0f * 1024.0f);
    }

    ~CudaModel() override { free_all(); }

    void free_all() {
        auto free_buf = [](float*& p) { if (p) { cudaFree(p); p = nullptr; } };
        free_buf(d_params_); free_buf(d_grads_); free_buf(d_m_); free_buf(d_v_);
        free_buf(d_ns_w1_); free_buf(d_ns_w2_); free_buf(d_ns_t_);
        free_buf(d_ns_a_); free_buf(d_ns_a2_); free_buf(d_ns_b_); free_buf(d_ns_norm_);
        free_buf(d_x_); free_buf(d_ln1_); free_buf(d_q_); free_buf(d_k_);
        free_buf(d_v_act_); free_buf(d_scores_); free_buf(d_probs_); free_buf(d_attn_out_);
        free_buf(d_proj_); free_buf(d_xmid_); free_buf(d_ln2_); free_buf(d_gate_pre_);
        free_buf(d_gate_act_); free_buf(d_up_out_); free_buf(d_mlp_h_);
        free_buf(d_mlp_out_); free_buf(d_lnfinal_);
        free_buf(d_g_lnfinal_); free_buf(d_g_x_); free_buf(d_g_mlp_h_);
        free_buf(d_g_gate_act_); free_buf(d_g_up_out_); free_buf(d_g_gate_pre_);
        free_buf(d_g_ln2_); free_buf(d_g_ln2_b_); free_buf(d_g_xmid_ln_);
        free_buf(d_g_xmid_); free_buf(d_g_attn_out_); free_buf(d_g_probs_);
        free_buf(d_g_scores_); free_buf(d_g_q_); free_buf(d_g_k_); free_buf(d_g_v_);
        free_buf(d_g_ln1_); free_buf(d_g_ln1_b_); free_buf(d_g_xin_ln_);
        free_buf(d_x_final_); free_buf(d_dw_partials_);
        free_buf(d_logits_); free_buf(d_probs_head_); free_buf(d_dlogits_);
        free_buf(d_ex_nll_); free_buf(d_ex_brier_); free_buf(d_targets_);
        for (auto& v : {&d_saved_xin_, &d_saved_ln1_, &d_saved_q_, &d_saved_k_,
                        &d_saved_v_, &d_saved_attn_out_, &d_saved_xmid_,
                        &d_saved_ln2_, &d_saved_gate_pre_, &d_saved_up_out_}) {
            for (auto p : *v) cudaFree(p);
            v->clear();
        }
        if (d_decide_pos_) { cudaFree(d_decide_pos_); d_decide_pos_ = nullptr; }
        if (d_found_) { cudaFree(d_found_); d_found_ = nullptr; }
        if (d_tokens_) { cudaFree(d_tokens_); d_tokens_ = nullptr; }
        if (d_lens_) { cudaFree(d_lens_); d_lens_ = nullptr; }
        if (d_ks_) { cudaFree(d_ks_); d_ks_ = nullptr; }
    }

    void allocate_buffer(float*& buf, size_t n) {
        if (buf) cudaFree(buf);
        CUDA_CHECK(cudaMalloc(&buf, n * sizeof(float)));
    }

    [[noreturn]] void fail(const std::string& msg) {
        std::fprintf(stderr, "model init error: %s\n", msg.c_str());
        std::exit(1);
    }

    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        int d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
        int T = cfg.max_seq_len, L = cfg.n_layers, H = cfg.n_heads;
        int k_max = cfg.k_max;
        if (V < 1) fail("vocab_size must be >= 1");
        if (d < 1 || ff < 1 || L < 1 || H < 1 || T < 1) fail("dims must be >= 1");
        if (d % H != 0) fail("d_model must be divisible by n_heads");
        int dh = d / H;
        if (dh % 2 != 0) fail("head dim (d_model/n_heads) must be even for RoPE");
        // loop5-c GQA: K/V use GQA_KV_HEADS heads; Q keeps all H heads.
        if (H % GQA_KV_HEADS != 0)
            fail("n_heads must be divisible by GQA_KV_HEADS (loop5-c GQA)");
        H_kv_ = GQA_KV_HEADS;
        k_dim_ = H_kv_ * dh;  // K/V row width (Q rows stay d = H*dh)
        if (d > 4096) fail("d_model > 4096 exceeds shared-memory kernel limits");
        if (k_max < 1) fail("k_max must be >= 1");
        if (cfg.decide_id < 0 || cfg.decide_id >= V)
            fail("decide_id out of range [0, vocab_size)");
        if (T > 65535) fail("max_seq_len > 65535 exceeds grid limits");

        // Parameter layout (num_params computed here, per v2 model.h note;
        // ModelConfig::num_params() still describes the old v1 architecture):
        //   tok_emb [V, d]
        //   per layer l: ln1 [d], q/out [d, d], k/v [d, k_dim] (loop5-c GQA:
        //                k_dim = H_kv*dh < d), ln2 [d],
        //                gate/up [d, ff], down [ff, d]
        //   ln_final [d]
        //   head [d, k_max]
        int off = 0;
        off_tok_emb_ = off; off += V * d;
        off_ln1_.resize(L); off_q_.resize(L); off_k_.resize(L); off_v_.resize(L);
        off_out_.resize(L); off_ln2_.resize(L); off_gate_.resize(L);
        off_up_.resize(L); off_down_.resize(L);
        for (int l = 0; l < L; l++) {
            off_ln1_[l] = off; off += d;
            off_q_[l] = off; off += d * d;
            off_k_[l] = off; off += d * k_dim_;   // loop5-c GQA
            off_v_[l] = off; off += d * k_dim_;   // loop5-c GQA
            off_out_[l] = off; off += d * d;
            off_ln2_[l] = off; off += d;
            off_gate_[l] = off; off += d * ff;
            off_up_[l] = off; off += d * ff;
            off_down_[l] = off; off += ff * d;
        }
        off_ln_final_ = off; off += d;
        off_head_ = off; off += d * k_max;
        num_params = off;

        // Host-side initialization, fixed RNG draw order (deterministic).
        std::vector<float> host_params(num_params);
        Rng rng(seed);
        float emb_std = 0.02f;
        float proj_std = 1.0f / std::sqrt((float)d);
        for (int i = 0; i < V * d; i++)
            host_params[off_tok_emb_ + i] = rng.next_normal() * emb_std;
        for (int l = 0; l < L; l++) {
            for (int i = 0; i < d; i++) host_params[off_ln1_[l] + i] = 1.0f;
            for (int i = 0; i < d * d; i++) {
                host_params[off_q_[l] + i] = rng.next_normal() * proj_std;
                host_params[off_out_[l] + i] = rng.next_normal() * proj_std;
            }
            for (int i = 0; i < d * k_dim_; i++) {  // loop5-c GQA: smaller K/V
                host_params[off_k_[l] + i] = rng.next_normal() * proj_std;
                host_params[off_v_[l] + i] = rng.next_normal() * proj_std;
            }
            for (int i = 0; i < d; i++) host_params[off_ln2_[l] + i] = 1.0f;
            for (int i = 0; i < d * ff; i++) {
                host_params[off_gate_[l] + i] = rng.next_normal() * proj_std;
                host_params[off_up_[l] + i] = rng.next_normal() * proj_std;
            }
            for (int i = 0; i < ff * d; i++)
                host_params[off_down_[l] + i] = rng.next_normal() * proj_std;
        }
        for (int i = 0; i < d; i++) host_params[off_ln_final_ + i] = 1.0f;
        for (int i = 0; i < d * k_max; i++)
            host_params[off_head_ + i] = rng.next_normal() * proj_std;

        allocate_buffer(d_params_, num_params);
        allocate_buffer(d_grads_, num_params);
        allocate_buffer(d_m_, num_params);
        allocate_buffer(d_v_, num_params);
        CUDA_CHECK(cudaMemcpy(d_params_, host_params.data(),
                              num_params * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_grads_, 0, num_params * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_m_, 0, num_params * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v_, 0, num_params * sizeof(float)));

        // Initial capacity: batch 32 x max_seq_len (grows on demand).
        max_B_ = 32;
        max_T_ = T;
        max_bt_ = max_B_ * max_T_;
        if (max_B_ * H > 65535) fail("batch * n_heads exceeds gridDim.z limit");
        allocate_buffers();
    }

    // (Re)allocate all activation/scratch buffers for the current capacity.
    void allocate_buffers() {
        int d = config.d_model, ff = config.d_ff, H = config.n_heads;
        int L = config.n_layers, k_max = config.k_max;
        int k_dim = k_dim_;  // loop5-c GQA: K/V row width
        int bt = max_bt_, B = max_B_, T = max_T_;
        size_t scores_elems = (size_t)B * H * T * T;

        allocate_buffer(d_x_, (size_t)bt * d);
        allocate_buffer(d_ln1_, (size_t)bt * d);
        allocate_buffer(d_q_, (size_t)bt * d);
        allocate_buffer(d_k_, (size_t)bt * k_dim);       // loop5-c GQA
        allocate_buffer(d_v_act_, (size_t)bt * k_dim);   // loop5-c GQA
        allocate_buffer(d_scores_, scores_elems);
        allocate_buffer(d_probs_, scores_elems);
        allocate_buffer(d_attn_out_, (size_t)bt * d);
        allocate_buffer(d_proj_, (size_t)bt * d);
        allocate_buffer(d_xmid_, (size_t)bt * d);
        allocate_buffer(d_ln2_, (size_t)bt * d);
        allocate_buffer(d_gate_pre_, (size_t)bt * ff);
        allocate_buffer(d_gate_act_, (size_t)bt * ff);
        allocate_buffer(d_up_out_, (size_t)bt * ff);
        allocate_buffer(d_mlp_h_, (size_t)bt * ff);
        allocate_buffer(d_mlp_out_, (size_t)bt * d);
        allocate_buffer(d_lnfinal_, (size_t)bt * d);

        allocate_buffer(d_g_lnfinal_, (size_t)bt * d);
        allocate_buffer(d_g_x_, (size_t)bt * d);
        allocate_buffer(d_g_mlp_h_, (size_t)bt * ff);
        allocate_buffer(d_g_gate_act_, (size_t)bt * ff);
        allocate_buffer(d_g_up_out_, (size_t)bt * ff);
        allocate_buffer(d_g_gate_pre_, (size_t)bt * ff);
        allocate_buffer(d_g_ln2_, (size_t)bt * d);
        allocate_buffer(d_g_ln2_b_, (size_t)bt * d);
        allocate_buffer(d_g_xmid_ln_, (size_t)bt * d);
        allocate_buffer(d_g_xmid_, (size_t)bt * d);
        allocate_buffer(d_g_attn_out_, (size_t)bt * d);
        allocate_buffer(d_g_probs_, scores_elems);
        allocate_buffer(d_g_scores_, scores_elems);
        allocate_buffer(d_g_q_, (size_t)bt * d);
        allocate_buffer(d_g_k_, (size_t)bt * k_dim);     // loop5-c GQA
        allocate_buffer(d_g_v_, (size_t)bt * k_dim);     // loop5-c GQA
        allocate_buffer(d_g_ln1_, (size_t)bt * d);
        allocate_buffer(d_g_ln1_b_, (size_t)bt * d);
        allocate_buffer(d_g_xin_ln_, (size_t)bt * d);
        allocate_buffer(d_x_final_, (size_t)bt * d);

        int chunks = (bt + DW_ROWS_PER_BLOCK - 1) / DW_ROWS_PER_BLOCK;
        allocate_buffer(d_dw_partials_, (size_t)chunks * d);

        allocate_buffer(d_logits_, (size_t)B * k_max);
        allocate_buffer(d_probs_head_, (size_t)B * k_max);
        allocate_buffer(d_dlogits_, (size_t)B * k_max);
        allocate_buffer(d_ex_nll_, B);
        allocate_buffer(d_ex_brier_, B);
        allocate_buffer(d_targets_, (size_t)B * k_max);
        if (d_decide_pos_) cudaFree(d_decide_pos_);
        if (d_found_) cudaFree(d_found_);
        CUDA_CHECK(cudaMalloc(&d_decide_pos_, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_found_, B * sizeof(int32_t)));
        if (d_tokens_) cudaFree(d_tokens_);
        if (d_lens_) cudaFree(d_lens_);
        if (d_ks_) cudaFree(d_ks_);
        CUDA_CHECK(cudaMalloc(&d_tokens_, (size_t)bt * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&d_lens_, B * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ks_, B * sizeof(int32_t)));

        // Per-layer saved activations (train mode)
        for (auto& v : {&d_saved_xin_, &d_saved_ln1_, &d_saved_q_, &d_saved_k_,
                        &d_saved_v_, &d_saved_attn_out_, &d_saved_xmid_,
                        &d_saved_ln2_, &d_saved_gate_pre_, &d_saved_up_out_}) {
            for (auto p : *v) cudaFree(p);
            v->assign(L, nullptr);
        }
        for (int l = 0; l < L; l++) {
            CUDA_CHECK(cudaMalloc(&d_saved_xin_[l], (size_t)bt * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_saved_ln1_[l], (size_t)bt * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_saved_q_[l], (size_t)bt * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_saved_k_[l], (size_t)bt * k_dim * sizeof(float)));  // GQA
            CUDA_CHECK(cudaMalloc(&d_saved_v_[l], (size_t)bt * k_dim * sizeof(float)));  // GQA
            CUDA_CHECK(cudaMalloc(&d_saved_attn_out_[l], (size_t)bt * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_saved_xmid_[l], (size_t)bt * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_saved_ln2_[l], (size_t)bt * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_saved_gate_pre_[l], (size_t)bt * ff * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_saved_up_out_[l], (size_t)bt * ff * sizeof(float)));
        }

        // Muon / Newton-Schulz scratch, sized for the largest 2D matrix
        // (q/k/v/out: d x d, gate/up: d x ff, down: ff x d). NS works on
        // (r, c) with r <= c, so r*r buffers need max_r^2 floats.
        int max_rc = std::max(d * d, std::max(d * ff, ff * d));
        int max_r = std::max(d, std::min(d, ff));
        allocate_buffer(d_ns_w1_, max_rc);
        allocate_buffer(d_ns_w2_, max_rc);
        allocate_buffer(d_ns_t_, max_rc);
        allocate_buffer(d_ns_a_, max_r * max_r);
        allocate_buffer(d_ns_a2_, max_r * max_r);
        allocate_buffer(d_ns_b_, max_r * max_r);
        allocate_buffer(d_ns_norm_, 1);
    }

    void ensure_capacity(int B, int T) {
        if (B <= max_B_ && T <= max_T_) return;
        max_B_ = std::max(max_B_, B);
        max_T_ = std::max(max_T_, T);
        max_bt_ = max_B_ * max_T_;
        if (max_B_ * config.n_heads > 65535) {
            std::fprintf(stderr, "model error: batch * n_heads exceeds gridDim.z limit\n");
            std::exit(1);
        }
        if (max_T_ > 65535) {
            std::fprintf(stderr, "model error: seq_len > 65535 exceeds grid limits\n");
            std::exit(1);
        }
        allocate_buffers();
    }

    void zero_grad() override {
        CUDA_CHECK(cudaMemset(d_grads_, 0, num_params * sizeof(float)));
    }

    // Host-side input validation (cheap: O(B*T) for the token scan).
    void validate_inputs(const uint16_t* tokens, const int32_t* lens,
                         const int32_t* ks, int B, int T) {
        int V = config.vocab_size, k_max = config.k_max;
        for (int b = 0; b < B; b++) {
            if (lens[b] < 1 || lens[b] > T) {
                std::fprintf(stderr, "model error: lens[%d]=%d out of range [1, %d]\n",
                             b, lens[b], T);
                std::exit(1);
            }
            if (ks[b] < 1 || ks[b] > k_max) {
                std::fprintf(stderr, "model error: ks[%d]=%d out of range [1, %d]\n",
                             b, ks[b], k_max);
                std::exit(1);
            }
        }
        int bt = B * T;
        for (int i = 0; i < bt; i++) {
            if ((int)tokens[i] >= V) {
                std::fprintf(stderr, "model error: token id %d at flat index %d "
                             ">= vocab_size %d\n", (int)tokens[i], i, V);
                std::exit(1);
            }
        }
    }

    void warn_missing_decide(const int32_t* h_found, int B) {
        int missing = 0;
        for (int b = 0; b < B; b++) if (h_found[b] == 0) missing++;
        if (missing > 0 && !warned_missing_decide_) {
            warned_missing_decide_ = true;
            std::fprintf(stderr,
                         "model warning: [DECIDE] token (id %d) not found in %d/%d "
                         "sequences; readout fell back to the last valid position "
                         "(sequences may be truncated)\n",
                         config.decide_id, missing, B);
        }
    }

    // -------------------------------------------------------------------------
    // Forward pass (device). Mirrors the validated reference launch sequence.
    // train_mode=1 also saves per-layer activations and computes loss grads.
    // -------------------------------------------------------------------------
    void forward(const uint16_t* tokens, const int32_t* lens, const int32_t* ks,
                 const float* targets, int B, int T, bool train_mode) {
        int d = config.d_model, H = config.n_heads, dh = config.d_head();
        int H_kv = H_kv_, k_dim = k_dim_;  // loop5-c GQA
        int L = config.n_layers, ff = config.d_ff, k_max = config.k_max;
        int bt = B * T;
        ensure_capacity(B, T);

        // Copy inputs to device
        CUDA_CHECK(cudaMemcpyAsync(d_tokens_, tokens, (size_t)bt * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_lens_, lens, B * sizeof(int32_t),
                                   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_ks_, ks, B * sizeof(int32_t),
                                   cudaMemcpyHostToDevice));
        if (train_mode) {
            CUDA_CHECK(cudaMemcpyAsync(d_targets_, targets,
                                       (size_t)B * k_max * sizeof(float),
                                       cudaMemcpyHostToDevice));
        }

        dim3 block256(256);
        dim3 block_matmul(TILE, TILE);

        // Embedding -> d_x_
        dim3 grid_embed((bt + 255) / 256, d);
        embed_forward_kernel<<<grid_embed, block256>>>(d_tokens_, d_lens_,
            d_params_ + off_tok_emb_, d_x_, B, T, d);

        dim3 grid_rmsnorm(bt);
        size_t smem_rmsnorm = (size_t)d * sizeof(float);

        for (int l = 0; l < L; l++) {
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_xin_[l], d_x_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            // RMSNorm 1
            rmsnorm_forward_kernel<<<grid_rmsnorm, block256, smem_rmsnorm>>>(
                d_x_, d_params_ + off_ln1_[l], d_ln1_, bt, d);
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_ln1_[l], d_ln1_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            // Q, K, V projections (loop5-c GQA: K/V project to k_dim cols)
            dim3 grid_matmul((d + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
            dim3 grid_matmul_kv((k_dim + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
            matmul_kernel<<<grid_matmul, block_matmul>>>(d_ln1_, d_params_ + off_q_[l],
                                                          d_q_, bt, d, d);
            matmul_kernel<<<grid_matmul_kv, block_matmul>>>(d_ln1_, d_params_ + off_k_[l],
                                                          d_k_, bt, d, k_dim);
            matmul_kernel<<<grid_matmul_kv, block_matmul>>>(d_ln1_, d_params_ + off_v_[l],
                                                          d_v_act_, bt, d, k_dim);
            // RoPE on q (H Q-heads) and k (H_kv KV-heads) — separate launches
            int rope_q_total = bt * d / 2;
            int rope_k_total = bt * k_dim / 2;
            rope_kernel<<<(rope_q_total + 255) / 256, block256>>>(d_q_, B, T, H,
                                                                   dh, 1.0f);
            rope_kernel<<<(rope_k_total + 255) / 256, block256>>>(d_k_, B, T, H_kv,
                                                                   dh, 1.0f);
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_q_[l], d_q_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_saved_k_[l], d_k_,
                                           (size_t)bt * k_dim * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_saved_v_[l], d_v_act_,
                                           (size_t)bt * k_dim * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            // Attention scores (bidirectional + per-layer window), softmax, out
            int window = layer_window(l);
            dim3 block_scores(16, 16);
            dim3 grid_scores((T + 15) / 16, (T + 15) / 16, B * H);
            attn_scores_kernel<<<grid_scores, block_scores>>>(d_q_, d_k_, d_scores_,
                                                              d_lens_, B, T, H, H_kv, dh,
                                                              window);
            dim3 grid_softmax(T, B * H);
            softmax_forward_kernel<<<grid_softmax, 1>>>(d_scores_, d_probs_, d_lens_,
                                                        B, T, H);
            dim3 grid_attnout((dh + 63) / 64, T, B * H);
            attn_out_kernel<<<grid_attnout, 64>>>(d_probs_, d_v_act_, d_attn_out_,
                                                  B, T, H, H_kv, dh);
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_attn_out_[l], d_attn_out_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            // Output projection + residual
            matmul_kernel<<<grid_matmul, block_matmul>>>(d_attn_out_,
                                                          d_params_ + off_out_[l],
                                                          d_proj_, bt, d, d);
            int n_elements = bt * d;
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_x_, d_proj_, d_xmid_,
                                                          n_elements);
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_xmid_[l], d_xmid_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            // RMSNorm 2
            rmsnorm_forward_kernel<<<grid_rmsnorm, block256, smem_rmsnorm>>>(
                d_xmid_, d_params_ + off_ln2_[l], d_ln2_, bt, d);
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_ln2_[l], d_ln2_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            // SwiGLU MLP
            dim3 grid_matmul_ff((ff + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
            matmul_kernel<<<grid_matmul_ff, block_matmul>>>(d_ln2_,
                                                             d_params_ + off_gate_[l],
                                                             d_gate_pre_, bt, d, ff);
            matmul_kernel<<<grid_matmul_ff, block_matmul>>>(d_ln2_,
                                                             d_params_ + off_up_[l],
                                                             d_up_out_, bt, d, ff);
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_gate_pre_[l], d_gate_pre_,
                                           (size_t)bt * ff * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_saved_up_out_[l], d_up_out_,
                                           (size_t)bt * ff * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            int n_ff = bt * ff;
            silu_forward_kernel<<<(n_ff + 255) / 256, 256>>>(d_gate_pre_, d_gate_act_,
                                                             n_ff);
            mul_kernel<<<(n_ff + 255) / 256, 256>>>(d_gate_act_, d_up_out_, d_mlp_h_,
                                                    n_ff);
            matmul_kernel<<<grid_matmul, block_matmul>>>(d_mlp_h_,
                                                          d_params_ + off_down_[l],
                                                          d_mlp_out_, bt, ff, d);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_xmid_, d_mlp_out_, d_x_,
                                                          n_elements);
        }

        // Final RMSNorm
        rmsnorm_forward_kernel<<<grid_rmsnorm, block256, smem_rmsnorm>>>(
            d_x_, d_params_ + off_ln_final_, d_lnfinal_, bt, d);
        if (train_mode) {
            CUDA_CHECK(cudaMemcpyAsync(d_x_final_, d_x_,
                                       (size_t)bt * d * sizeof(float),
                                       cudaMemcpyDeviceToDevice));
        }

        // Readout head at the [DECIDE] position
        head_forward_kernel<<<B, 128, smem_rmsnorm>>>(
            d_lnfinal_, d_tokens_, d_lens_, d_ks_, config.decide_id,
            d_params_ + off_head_, d_targets_, config.brier_aux,
            d_logits_, d_probs_head_, d_decide_pos_, d_found_,
            d_dlogits_, d_ex_nll_, d_ex_brier_, B, T, d, k_max,
            train_mode ? 1 : 0);
    }

    // -------------------------------------------------------------------------
    // Backward pass (device). All reductions deterministic (no atomicAdd).
    // -------------------------------------------------------------------------
    void backward(int B, int T) {
        int d = config.d_model, H = config.n_heads, dh = config.d_head();
        int H_kv = H_kv_, k_dim = k_dim_;  // loop5-c GQA
        int L = config.n_layers, ff = config.d_ff, k_max = config.k_max;
        int V = config.vocab_size;
        int bt = B * T;
        int n_elements = bt * d;
        int n_ff = bt * ff;

        dim3 block256(256);
        dim3 block_matmul(TILE, TILE);
        dim3 grid_rmsnorm(bt);
        size_t smem_rmsnorm_bwd = (size_t)2 * d * sizeof(float);
        size_t smem_dw = (size_t)d * sizeof(float);
        int chunks = (bt + DW_ROWS_PER_BLOCK - 1) / DW_ROWS_PER_BLOCK;
        float attn_scale = 1.0f / std::sqrt((float)dh);

        // --- Head backward ---
        CUDA_CHECK(cudaMemsetAsync(d_g_lnfinal_, 0, (size_t)bt * d * sizeof(float)));
        head_backward_dh_kernel<<<(B * d + 255) / 256, block256>>>(
            d_params_ + off_head_, d_decide_pos_, d_dlogits_, d_g_lnfinal_,
            B, T, d, k_max);
        head_backward_dw_kernel<<<(d * k_max + 255) / 256, block256>>>(
            d_lnfinal_, d_decide_pos_, d_dlogits_, d_grads_ + off_head_,
            B, T, d, k_max);

        // --- Final RMSNorm backward ---
        rmsnorm_backward_dx_kernel<<<grid_rmsnorm, block256, smem_rmsnorm_bwd>>>(
            d_x_final_, d_params_ + off_ln_final_, d_g_lnfinal_, d_g_x_, bt, d);
        rmsnorm_dw_partials_kernel<<<chunks, block256, smem_dw>>>(
            d_x_final_, d_g_lnfinal_, d_dw_partials_, bt, d);
        rmsnorm_dw_reduce_kernel<<<1, block256>>>(d_dw_partials_,
                                                  d_grads_ + off_ln_final_, chunks, d);

        // --- Backward through layers ---
        for (int l = L - 1; l >= 0; l--) {
            // MLP backward (recompute gate_act / mlp_h from saved gate_pre/up_out)
            silu_forward_kernel<<<(n_ff + 255) / 256, 256>>>(d_saved_gate_pre_[l],
                                                             d_gate_act_, n_ff);
            mul_kernel<<<(n_ff + 255) / 256, 256>>>(d_gate_act_, d_saved_up_out_[l],
                                                    d_mlp_h_, n_ff);
            // d_mlp_h = d_g_x_ @ Wdown^T   (mba: m=bt, k=ff, n=d)
            dim3 grid_mba_ff((ff + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
            matmul_backward_a_kernel<<<grid_mba_ff, block_matmul>>>(
                d_g_x_, d_params_ + off_down_[l], d_g_mlp_h_, bt, ff, d);
            // d_Wdown += mlp_h^T @ d_g_x_   (mbb: m=bt, k=ff, n=d)
            dim3 grid_mbb_down((d + TILE - 1) / TILE, (ff + TILE - 1) / TILE);
            matmul_backward_b_accum_kernel<<<grid_mbb_down, block_matmul>>>(
                d_mlp_h_, d_g_x_, d_grads_ + off_down_[l], bt, ff, d);
            // d_gate_act = d_mlp_h * up_out ; d_up_out = d_mlp_h * gate_act
            mul_kernel<<<(n_ff + 255) / 256, 256>>>(d_g_mlp_h_, d_saved_up_out_[l],
                                                    d_g_gate_act_, n_ff);
            mul_kernel<<<(n_ff + 255) / 256, 256>>>(d_g_mlp_h_, d_gate_act_,
                                                    d_g_up_out_, n_ff);
            // d_gate_pre = d_gate_act * silu'(gate_pre)
            silu_backward_kernel<<<(n_ff + 255) / 256, 256>>>(d_saved_gate_pre_[l],
                                                               d_g_gate_act_,
                                                               d_g_gate_pre_, n_ff);
            // d_ln2 = d_gate_pre @ Wgate^T + d_up_out @ Wup^T  (mba: m=bt,k=d,n=ff)
            dim3 grid_mba_d((d + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
            matmul_backward_a_kernel<<<grid_mba_d, block_matmul>>>(
                d_g_gate_pre_, d_params_ + off_gate_[l], d_g_ln2_, bt, d, ff);
            matmul_backward_a_kernel<<<grid_mba_d, block_matmul>>>(
                d_g_up_out_, d_params_ + off_up_[l], d_g_ln2_b_, bt, d, ff);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln2_, d_g_ln2_b_,
                                                          d_g_ln2_, n_elements);
            // d_Wgate/d_Wup += ln2^T @ d_gate_pre / d_up_out  (mbb: m=bt,k=d,n=ff)
            dim3 grid_mbb_ff((ff + TILE - 1) / TILE, (d + TILE - 1) / TILE);
            matmul_backward_b_accum_kernel<<<grid_mbb_ff, block_matmul>>>(
                d_saved_ln2_[l], d_g_gate_pre_, d_grads_ + off_gate_[l], bt, d, ff);
            matmul_backward_b_accum_kernel<<<grid_mbb_ff, block_matmul>>>(
                d_saved_ln2_[l], d_g_up_out_, d_grads_ + off_up_[l], bt, d, ff);
            // RMSNorm 2 backward
            rmsnorm_backward_dx_kernel<<<grid_rmsnorm, block256, smem_rmsnorm_bwd>>>(
                d_saved_xmid_[l], d_params_ + off_ln2_[l], d_g_ln2_,
                d_g_xmid_ln_, bt, d);
            rmsnorm_dw_partials_kernel<<<chunks, block256, smem_dw>>>(
                d_saved_xmid_[l], d_g_ln2_, d_dw_partials_, bt, d);
            rmsnorm_dw_reduce_kernel<<<1, block256>>>(d_dw_partials_,
                                                      d_grads_ + off_ln2_[l], chunks, d);
            // d_xmid = d_g_x_ (residual) + d_xmid_from_ln
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_x_, d_g_xmid_ln_,
                                                          d_g_xmid_, n_elements);

            // --- Attention backward ---
            // d_attn_out = d_xmid @ Wout^T ; d_Wout += attn_out^T @ d_xmid
            matmul_backward_a_kernel<<<grid_mba_d, block_matmul>>>(
                d_g_xmid_, d_params_ + off_out_[l], d_g_attn_out_, bt, d, d);
            dim3 grid_mbb_dd((d + TILE - 1) / TILE, (d + TILE - 1) / TILE);
            matmul_backward_b_accum_kernel<<<grid_mbb_dd, block_matmul>>>(
                d_saved_attn_out_[l], d_g_xmid_, d_grads_ + off_out_[l], bt, d, d);
            // Recompute this layer's probs (same kernels/inputs as forward ->
            // bit-identical), then attention backward
            int window = layer_window(l);
            dim3 block_scores(16, 16);
            dim3 grid_scores((T + 15) / 16, (T + 15) / 16, B * H);
            attn_scores_kernel<<<grid_scores, block_scores>>>(
                d_saved_q_[l], d_saved_k_[l], d_scores_, d_lens_, B, T, H, H_kv, dh,
                window);
            dim3 grid_softmax(T, B * H);
            softmax_forward_kernel<<<grid_softmax, 1>>>(d_scores_, d_probs_, d_lens_,
                                                        B, T, H);
            int scores_elems = B * H * T * T;
            attn_dprobs_kernel<<<(scores_elems + 255) / 256, block256>>>(
                d_g_attn_out_, d_saved_v_[l], d_g_probs_, B, T, H, H_kv, dh);
            softmax_backward_kernel<<<grid_softmax, 1>>>(d_probs_, d_g_probs_,
                                                         d_g_scores_, B, T, H);
            int kv_elements = bt * k_dim;  // loop5-c GQA: d_k/d_v are [bt, k_dim]
            attn_dv_kernel<<<(kv_elements + 255) / 256, block256>>>(
                d_probs_, d_g_attn_out_, d_g_v_, B, T, H, H_kv, dh);
            attn_dk_kernel<<<(kv_elements + 255) / 256, block256>>>(
                d_g_scores_, d_saved_q_[l], d_g_k_, B, T, H, H_kv, dh, attn_scale);
            attn_dq_kernel<<<(n_elements + 255) / 256, block256>>>(
                d_g_scores_, d_saved_k_[l], d_g_q_, B, T, H, H_kv, dh, attn_scale);
            // RoPE backward (inverse rotation): d_q has H heads, d_k has H_kv
            int rope_q_total = bt * d / 2;
            int rope_k_total = bt * k_dim / 2;
            rope_kernel<<<(rope_q_total + 255) / 256, block256>>>(d_g_q_, B, T, H,
                                                                   dh, -1.0f);
            rope_kernel<<<(rope_k_total + 255) / 256, block256>>>(d_g_k_, B, T, H_kv,
                                                                   dh, -1.0f);
            // d_ln1 = d_q @ Wq^T + d_k @ Wk^T + d_v @ Wv^T
            // (loop5-c GQA: d_k/d_v are [bt, k_dim] and W_k/W_v are [d, k_dim],
            // so those backward-A matmuls reduce over n = k_dim; dA stays
            // [bt, d] so grid_mba_d is unchanged)
            matmul_backward_a_kernel<<<grid_mba_d, block_matmul>>>(
                d_g_q_, d_params_ + off_q_[l], d_g_ln1_, bt, d, d);
            matmul_backward_a_kernel<<<grid_mba_d, block_matmul>>>(
                d_g_k_, d_params_ + off_k_[l], d_g_ln1_b_, bt, d, k_dim);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln1_, d_g_ln1_b_,
                                                          d_g_ln1_, n_elements);
            matmul_backward_a_kernel<<<grid_mba_d, block_matmul>>>(
                d_g_v_, d_params_ + off_v_[l], d_g_ln1_b_, bt, d, k_dim);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln1_, d_g_ln1_b_,
                                                          d_g_ln1_, n_elements);
            // d_Wq/d_Wk/d_Wv += ln1^T @ d_q/d_k/d_v
            // (loop5-c GQA: d_Wk/d_Wv are [d, k_dim] -> grid over n = k_dim)
            dim3 grid_mbb_kv((k_dim + TILE - 1) / TILE, (d + TILE - 1) / TILE);
            matmul_backward_b_accum_kernel<<<grid_mbb_dd, block_matmul>>>(
                d_saved_ln1_[l], d_g_q_, d_grads_ + off_q_[l], bt, d, d);
            matmul_backward_b_accum_kernel<<<grid_mbb_kv, block_matmul>>>(
                d_saved_ln1_[l], d_g_k_, d_grads_ + off_k_[l], bt, d, k_dim);
            matmul_backward_b_accum_kernel<<<grid_mbb_kv, block_matmul>>>(
                d_saved_ln1_[l], d_g_v_, d_grads_ + off_v_[l], bt, d, k_dim);
            // RMSNorm 1 backward
            rmsnorm_backward_dx_kernel<<<grid_rmsnorm, block256, smem_rmsnorm_bwd>>>(
                d_saved_xin_[l], d_params_ + off_ln1_[l], d_g_ln1_,
                d_g_xin_ln_, bt, d);
            rmsnorm_dw_partials_kernel<<<chunks, block256, smem_dw>>>(
                d_saved_xin_[l], d_g_ln1_, d_dw_partials_, bt, d);
            rmsnorm_dw_reduce_kernel<<<1, block256>>>(d_dw_partials_,
                                                      d_grads_ + off_ln1_[l], chunks, d);
            // d_g_x_ = d_g_xmid_ (residual) + d_xin_from_ln
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_xmid_, d_g_xin_ln_,
                                                          d_g_x_, n_elements);
        }

        // --- Embedding backward (deterministic fixed-order scatter) ---
        embed_backward_kernel<<<V, block256>>>(d_tokens_, d_lens_, d_g_x_,
                                               d_grads_ + off_tok_emb_, B, T, d, V);
    }

    // -------------------------------------------------------------------------
    // v2 interface
    // -------------------------------------------------------------------------

    BatchResult train_batch(const uint16_t* tokens, const int32_t* lens,
                            const int32_t* ks, const float* targets,
                            int batch, int seq_len) override {
        int B = batch, T = seq_len;
        validate_inputs(tokens, lens, ks, B, T);
        forward(tokens, lens, ks, targets, B, T, true);
        backward(B, T);

        // Per-example values -> host, summed in fixed order (deterministic).
        std::vector<float> h_nll(B), h_brier(B);
        std::vector<int32_t> h_found(B);
        CUDA_CHECK(cudaMemcpyAsync(h_nll.data(), d_ex_nll_, B * sizeof(float),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(h_brier.data(), d_ex_brier_, B * sizeof(float),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(h_found.data(), d_found_, B * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        warn_missing_decide(h_found.data(), B);

        double sum_nll = 0.0, sum_brier = 0.0;
        for (int b = 0; b < B; b++) {
            sum_nll += (double)h_nll[b];
            sum_brier += (double)h_brier[b];
        }
        BatchResult r;
        r.nll = (float)(sum_nll / (double)B);
        r.brier = (float)(sum_brier / (double)B);
        r.num_examples = B;
        return r;
    }

    void eval_probs(const uint16_t* tokens, const int32_t* lens,
                    const int32_t* ks, int batch, int seq_len,
                    float* out_probs) override {
        int B = batch, T = seq_len;
        validate_inputs(tokens, lens, ks, B, T);
        forward(tokens, lens, ks, nullptr, B, T, false);
        int k_max = config.k_max;
        std::vector<int32_t> h_found(B);
        CUDA_CHECK(cudaMemcpyAsync(out_probs, d_probs_head_,
                                   (size_t)B * k_max * sizeof(float),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(h_found.data(), d_found_, B * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());  // contract: sync before returning
        warn_missing_decide(h_found.data(), B);
    }

    // Muon update for one 2D matrix stored row-major as (R, C).
    //   B = momentum * B + G
    //   X = B / (||B||_F + 1e-7), orthogonalized by 5 Newton-Schulz quintic
    //   iterations (working on the smaller side; transposed when R > C)
    //   P *= (1 - lr_muon * wd)          [decoupled weight decay, wd = 0.5]
    //   P -= lr_muon * sqrt(max(1, R/C)) * X
    // Constants unchanged from gridworld (spec section 2).
    void muon_step_matrix(float* P, float* G, float* B, int R, int C,
                          float lr_muon, float momentum) {
        const float NS_A = 3.4445f, NS_B = -4.7750f, NS_C = 2.0315f;
        const int NS_STEPS = 5;
        const int n = R * C;
        const bool transposed = (R > C);
        const int r = transposed ? C : R;
        const int c = transposed ? R : C;
        dim3 block(TILE, TILE);
        dim3 grid_rr((r + TILE - 1) / TILE, (r + TILE - 1) / TILE);
        dim3 grid_rc((c + TILE - 1) / TILE, (r + TILE - 1) / TILE);

        muon_momentum_kernel<<<(n + 255) / 256, 256>>>(B, G, n, momentum);
        ns_sumsq_kernel<<<1, 256>>>(B, d_ns_norm_, n);
        muon_normalize_kernel<<<(n + 255) / 256, 256>>>(B, d_ns_w1_, d_ns_norm_,
                                                         R, C, transposed);
        float* Wcur = d_ns_w1_;
        float* Wnext = d_ns_w2_;
        for (int it = 0; it < NS_STEPS; it++) {
            ns_gram_kernel<<<grid_rr, block>>>(Wcur, d_ns_a_, r, c);
            matmul_kernel<<<grid_rr, block>>>(d_ns_a_, d_ns_a_, d_ns_a2_, r, r, r);
            ns_combine_kernel<<<(r * r + 255) / 256, 256>>>(d_ns_a_, d_ns_a2_, d_ns_b_,
                                                             r * r, NS_B, NS_C);
            matmul_kernel<<<grid_rc, block>>>(d_ns_b_, Wcur, d_ns_t_, r, r, c);
            ns_update_kernel<<<(r * c + 255) / 256, 256>>>(Wcur, d_ns_t_, Wnext,
                                                            r * c, NS_A);
            float* tmp = Wcur; Wcur = Wnext; Wnext = tmp;
        }
        const float wd = 0.5f;
        scale_kernel<<<(n + 255) / 256, 256>>>(P, n, 1.0f - lr_muon * wd);
        const float shape = std::sqrt(std::max(1.0f, (float)R / (float)C));
        muon_apply_kernel<<<(n + 255) / 256, 256>>>(P, Wcur, R, C, transposed,
                                                    lr_muon * shape);
    }

    void step(float lr) override {
        adam_step_++;
        const float beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f, wd = 0.1f;
        float bc1 = 1.0f - std::pow(beta1, adam_step_);
        float bc2 = 1.0f - std::pow(beta2, adam_step_);
        int d = config.d_model, ff = config.d_ff, L = config.n_layers;

        // --- Muon on the 2D projection matrices (q/k/v/out, gate/up/down) ---
        const float muon_lr = 0.00125f;
        const float muon_momentum = 0.95f;
        for (int l = 0; l < L; l++) {
            muon_step_matrix(d_params_ + off_q_[l],    d_grads_ + off_q_[l],
                             d_m_ + off_q_[l],    d,  d,  muon_lr, muon_momentum);
            muon_step_matrix(d_params_ + off_k_[l],    d_grads_ + off_k_[l],
                             d_m_ + off_k_[l],    d,  k_dim_,  muon_lr, muon_momentum);
            muon_step_matrix(d_params_ + off_v_[l],    d_grads_ + off_v_[l],
                             d_m_ + off_v_[l],    d,  k_dim_,  muon_lr, muon_momentum);
            muon_step_matrix(d_params_ + off_out_[l],  d_grads_ + off_out_[l],
                             d_m_ + off_out_[l],  d,  d,  muon_lr, muon_momentum);
            muon_step_matrix(d_params_ + off_gate_[l], d_grads_ + off_gate_[l],
                             d_m_ + off_gate_[l], d,  ff, muon_lr, muon_momentum);
            muon_step_matrix(d_params_ + off_up_[l],   d_grads_ + off_up_[l],
                             d_m_ + off_up_[l],   d,  ff, muon_lr, muon_momentum);
            muon_step_matrix(d_params_ + off_down_[l], d_grads_ + off_down_[l],
                             d_m_ + off_down_[l], ff, d,  muon_lr, muon_momentum);
        }

        // --- AdamW on everything else (tok_emb, RMSNorm weights, head) ---
        // Launched per contiguous non-Muon segment so Adam state (d_m_/d_v_)
        // slots of Muon params are left untouched (d_m_ holds Muon momentum).
        auto adamw_seg = [&](int off, int n) {
            if (n <= 0) return;
            adamw_kernel<<<(n + 255) / 256, 256>>>(d_params_ + off, d_grads_ + off,
                                                   d_m_ + off, d_v_ + off, n,
                                                   lr, beta1, beta2, eps, wd, bc1, bc2);
        };
        adamw_seg(0, off_ln1_[0]);  // tok_emb (contiguous from 0)
        for (int l = 0; l < L; l++) {
            adamw_seg(off_ln1_[l], d);  // ln1 weight
            adamw_seg(off_ln2_[l], d);  // ln2 weight
        }
        adamw_seg(off_ln_final_, num_params - off_ln_final_);  // ln_final + head

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void save(const std::string& path) const override {
        std::vector<float> host_params(num_params);
        CUDA_CHECK(cudaMemcpy(host_params.data(), d_params_,
                              num_params * sizeof(float), cudaMemcpyDeviceToHost));
        write_bytes(path, host_params.data(), num_params * sizeof(float));
    }

    void load(const std::string& path) override {
        auto data = read_bytes(path);
        if (data.size() != (size_t)num_params * sizeof(float)) {
            throw std::runtime_error("checkpoint size mismatch");
        }
        CUDA_CHECK(cudaMemcpy(d_params_, data.data(), data.size(),
                              cudaMemcpyHostToDevice));
    }
};

Model* create_model() {
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count == 0) {
        std::fprintf(stderr, "no CUDA device found\n");
        std::exit(1);
    }
    CUDA_CHECK(cudaSetDevice(0));
    return new CudaModel();
}
