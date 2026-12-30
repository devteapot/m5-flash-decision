// model.cu — Jev-style decision model (spec docs/implementation-spec.md section 2).
// Implements the MODEL_INTERFACE_JEV_V2 interface (docs/interface-changes.md IC-1).
//
// Architecture (bidirectional encoder, one forward pass -> K-option distribution):
//   - token embedding [vocab, d] (uint16 token ids); NO learned position embedding
//   - RoPE (base 10000) applied to q/k per head, standard pair formulation
//   - pre-RMSNorm + SwiGLU MLP, no biases anywhere
//   - attention mask: padding masked via lens[]; BIDIRECTIONAL by default
//     (decision mode — byte-identical incumbent behavior with LM off); LM-only
//     causal when lm_path=true (lm_mode=1 entries): full attention t2<=t1,
//     sliding attention t2<=t1 && t1-t2<=window. ONE shared host/device mask
//     definition in src/causal_mask.h (Workstream A causal fix,
//     pod-nl1-causal-fix), used by attn_scores_kernel in forward AND backward
//     and by the hermetic host/device proofs.
//   - alternating attention: layer l uses FULL attention iff l % 3 == 2 (the
//     3rd, 6th, 9th, ... layer, 1-indexed); all other layers use sliding-window
//     attention with |t1 - t2| <= SLIDING_WINDOW (128)
//   - Gem 4 frontier (rig/gem4-port): layers with layer_window(l) != -1
//     replace the whole attention sublayer (q/k/v projections + RoPE +
//     scores/softmax/out) with a CAUSAL selective diagonal SSM scan
//     (ssm_scan_kernel; Mamba-style input-dependent Delta/B/C via shared
//     low-rank maps, per-layer A/D); layer l % 3 == 2 keeps full attention
//     + RoPE unchanged. Scan-layer q/k/v offsets are -1 sentinels; SSM
//     parameters are appended after all incumbent parameters (layout and
//     init: src/param_init.h).
//   - final RMSNorm, then readout (loop14 gem-choice combo = Gem1 link x Gem2
//     pooled statistics): option lines are detected and their value-token
//     hidden states mean-pooled per option (option_pool_kernel); pooled
//     examples score each option o_k with TWO shared [d] maps -> mu_k / tau_k
//     -> P(k best) by fixed-grid log-space Simpson quadrature (G=256) of the
//     Thurstone Case-V integral with truncated-normal f/F on [0,1] (the same
//     aggregation prepare.py uses for its stored targets); logP_k goes through
//     the masked softmax over K. Examples whose detected line count != ks[b]
//     fall back to the incumbent [DECIDE] -> linear [d, k_max] -> softmax
//     readout. Loss = mean soft-target CE + brier_aux * mean Brier.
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
// Optimizer: Muon on the 2D projection matrices (q/k/v/out, gate/up/down)
// with runtime config.muon_lr (default 0.00125), momentum 0.95, decoupled
// wd 0.5, 5 Newton-Schulz quintic steps; AdamW
// (lr from step(lr), betas 0.9/0.95, eps 1e-8, wd 0.1) on the token embedding,
// all RMSNorm weights, and the readout head.
//
// Kernel math was validated against an independent float64 reference plus a
// kernel-faithful float32 simulation (finite-difference gradient checks,
// determinism, padding invariance) before this translation.

#include "model.h"
#include "param_init.h"
#include "lm_head.h"   // Option A LM head host-proven primitives (device path)
#include "lm_data.h"   // Option A LM fail-closed host helpers (build_lm_positions)
#include "causal_mask.h"  // Workstream A: one shared host/device attention mask

#ifndef MODEL_INTERFACE_JEV_V2
#error "src/model.cu implements the Jev v2 model interface (MODEL_INTERFACE_JEV_V2). Apply the v2 src/model.h specified in docs/interface-changes.md (IC-1) before building."
#endif

#include <cuda_runtime.h>
#if defined(__NVCC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>
#define M5_BF16_WMMA_AVAILABLE 1
#define M5_FP16_WMMA_AVAILABLE 1
#else
#define M5_BF16_WMMA_AVAILABLE 0
#define M5_FP16_WMMA_AVAILABLE 0
#endif
#if defined(__clang__) && !defined(__align__)
#define __align__(value) __attribute__((aligned(value)))
#endif
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <memory>

static_assert(sizeof(int32_t) == sizeof(int),
              "OptionRoleView requires 32-bit int-compatible role IDs");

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

static constexpr float ROPE_BASE = 10000.0f;
static constexpr int TILE = 16;              // matmul tile
static constexpr int RM_BLOCK = 256;         // rmsnorm block (power of two)
static constexpr int DW_ROWS_PER_BLOCK = 8;  // rmsnorm dw stage-1 rows/block

// Fix4 (pod-scaling-ladder, ruling 03; ported from 806747b): register-blocked
// fp32 matmul constants. Opt-in via --matmul-rb 1 (default 0 = incumbent
// TILE=16 kernels, bit-identical). BM×BN=64×64 output tile per block, 16×16=256
// threads, each thread owns an RM×RN=4×4 register tile (16 accumulators).
// TK=16 reduction tiles — identical to incumbent TILE, so the per-element
// product sequence is *identical*, not merely equivalent: reduction index
// ascends globally, within-tile ascends 0..15, guarded 0.0f loads, UNBOUNDED
// full-width inner loop (replicating the incumbent's +0.0f out-of-range
// pollution products exactly), guarded stores, bwd_b keeps sum-from-0.0f +
// guarded += (subtotal pattern for grad accumulation).
static constexpr int RB_BM = 64;  // output tile rows per block
static constexpr int RB_BN = 64;  // output tile cols per block
static constexpr int RB_RM = 4;   // register tile rows per thread (RB_BM/16)
static constexpr int RB_RN = 4;   // register tile cols per thread (RB_BN/16)
static constexpr int RB_TK = 16;  // reduction tile (== TILE, same order)
static constexpr int RB_THREADS_X = RB_BN / RB_RN;  // 16
static constexpr int RB_THREADS_Y = RB_BM / RB_RM;  // 16
static_assert(RB_THREADS_X * RB_THREADS_Y == 256, "rb block must be 256 threads");

// Architecture constants and the per-layer window rule live in
// src/param_init.h (single source of truth shared with the host-only layout
// and the CPU controls).
using param_init::SLIDING_WINDOW;
using param_init::SSM_R;
using param_init::layer_window;

// ---------------------------------------------------------------------------
// Gem-choice #2 (loop13 experiment A) + loop14 combo (Gem1 link x Gem2 pool):
// attribute-wise sufficient-statistic readout with probit quadrature
// aggregation. The generator's Bayes posterior depends on an option's
// observations only through their MEAN (plus the printed sigma and A), yet the
// monolithic [DECIDE] readout must learn to locate and average up to ~96
// scattered value tokens. This code mean-pools each option line's value-token
// hidden states (option_pool_kernel) into o_k and scores every option with
// SHARED [d] maps (RUM "same utility function per alternative" bias):
//   mu_k = w_mu . o_k,  tau_k = TAU_FLOOR + softplus(w_tau . o_k),
// then aggregates P(k best) by probit quadrature of the Case-V integral —
// mirroring the generator's own posterior form (z_k|x ~ TN(mu_k, tau^2; [0,1])).
// Any example whose detected line count does not match ks[b] falls back to the
// incumbent [DECIDE] -> W_head softmax readout (pure safety:
// tools/verify_gemA_detection.py confirms the detector matches K on all 60,000
// train/val/cal examples).
//
// Gem4 roles come from the validated MetaInfo -> ModelConfig option_roles
// contract. OptionRoleView keeps the numeric value mask and every header role
// table separate. Numeric masking is evaluated only inside value spans;
// option keyword -> canonical option number -> colon is evaluated only at
// header positions. Cross-table ID overlap is valid (notably V=162/V=180).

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

// Fix4 register-blocked forward: C[m,n] = A[m,k] @ B[k,n].
// BM×BN=64×64 output tile, 16×16 threads, RM×RN=4×4 registers/thread, TK=16.
// Per-element product sequence is IDENTICAL to matmul_kernel: reduction index
// (t*TK+kk) ascends globally, within-tile kk ascends 0..15 UNBOUNDED (full 16
// iterations even on partial tiles, replicating +0.0f pollution products),
// guarded 0.0f loads with the same (row<m && col<k) / (row<k && col<n)
// semantics, same `sum += a * b` expression shape, guarded assign store.
__global__ void matmul_kernel_rb(const float* A, const float* B, float* C,
                                  int m, int k, int n) {
    __shared__ float As[RB_BM][RB_TK];  // [64][16] A-sub-tile: [output_row][reduction]
    __shared__ float Bs[RB_TK][RB_BN];  // [16][64] B-sub-tile: [reduction][output_col]
    const int by = blockIdx.y * RB_BM;   // output row base (m index)
    const int bx = blockIdx.x * RB_BN;   // output col base (n index)
    const int ty = threadIdx.y;           // 0..15
    const int tx = threadIdx.x;           // 0..15
    const int tid = ty * RB_THREADS_X + tx;  // 0..255

    float acc[RB_RM][RB_RN];
#pragma unroll
    for (int r = 0; r < RB_RM; r++)
#pragma unroll
        for (int c = 0; c < RB_RN; c++)
            acc[r][c] = 0.0f;

    const int num_t = (k + RB_TK - 1) / RB_TK;
    for (int t = 0; t < num_t; t++) {
        // Cooperative guarded load: 256 threads load 64*16 + 16*64 = 2048 elems.
        for (int idx = tid; idx < RB_BM * RB_TK; idx += 256) {
            const int r = idx / RB_TK;
            const int kk = idx % RB_TK;
            const int grow = by + r;
            const int gcol = t * RB_TK + kk;
            As[r][kk] = (grow < m && gcol < k) ? A[grow * k + gcol] : 0.0f;
        }
        for (int idx = tid; idx < RB_TK * RB_BN; idx += 256) {
            const int kk = idx / RB_BN;
            const int c = idx % RB_BN;
            const int grow = t * RB_TK + kk;
            const int gcol = bx + c;
            Bs[kk][c] = (grow < k && gcol < n) ? B[grow * n + gcol] : 0.0f;
        }
        __syncthreads();

        // Inner reduction: unbounded full TK width, kk ascending 0..15.
#pragma unroll
        for (int kk = 0; kk < RB_TK; kk++) {
            float a[RB_RM], b[RB_RN];
#pragma unroll
            for (int r = 0; r < RB_RM; r++)
                a[r] = As[ty * RB_RM + r][kk];
#pragma unroll
            for (int c = 0; c < RB_RN; c++)
                b[c] = Bs[kk][tx * RB_RN + c];
#pragma unroll
            for (int r = 0; r < RB_RM; r++)
#pragma unroll
                for (int c = 0; c < RB_RN; c++)
                    acc[r][c] += a[r] * b[c];
        }
        __syncthreads();
    }

    // Guarded assign store (same condition as incumbent: grow<m && gcol<n).
#pragma unroll
    for (int r = 0; r < RB_RM; r++)
#pragma unroll
        for (int c = 0; c < RB_RN; c++) {
            const int grow = by + ty * RB_RM + r;
            const int gcol = bx + tx * RB_RN + c;
            if (grow < m && gcol < n)
                C[grow * n + gcol] = acc[r][c];
        }
}

// RoPE: in-place rotary embedding on q and k (flat [B*T*d], d = H*dh).
// sign = +1 forward, -1 inverse (backward). Thread idx over B*T*H*(dh/2);
// each thread rotates one (2j, 2j+1) pair at one (b, t, h) — disjoint pairs,
// no cross-thread interference. dh must be even (checked in init).
__global__ void rope_kernel(float* q, float* k, int B, int T, int H, int dh,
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
    float q0 = q[base], q1 = q[base + 1];
    q[base] = q0 * c - q1 * s;
    q[base + 1] = q0 * s + q1 * c;
    float k0 = k[base], k1 = k[base + 1];
    k[base] = k0 * c - k1 * s;
    k[base + 1] = k0 * s + k1 * c;
}

// Attention scores: scores[bh,t1,t2] = scale * sum_i q[b,t1,h,i] * k[b,t2,h,i],
// with -INFINITY at masked pairs. The mask is the ONE shared host/device
// definition m5_causal::attn_pair_visible (src/causal_mask.h), used by this
// kernel in BOTH the forward pass and the backward score recomputation and by
// the hermetic host/device proofs (no divergent duplicated mask logic):
// causal=0 keeps the incumbent bidirectional decision behavior byte-identical
// (valid = t1 < len && t2 < len && (window < 0 || |t1-t2| <= window));
// causal=1 (LM-only, lm_path=true) applies full t2<=t1 and sliding
// t2<=t1 && t1-t2<=window. window = -1 for full-attention layers.
//
// P8: tiled shared-memory version, same treatment as P7 attn_dprobs. The
// original thread-per-(t1,t2) layout varies t2 fastest across lanes, so the
// k load strides d floats between adjacent lanes (32 separate 32-byte
// sectors per warp instruction for 128 bytes of useful data). This version
// computes 16x16 (t1,t2) tiles per block, loading the q/k tiles through
// shared memory padded to dh+1 floats (bank-conflict free) with fully
// coalesced global reads. Each thread keeps its own dot product over
// i = 0..dh-1 in the original order plus the original mask and scale
// expressions, so results are bit-identical.
// block: (16, 16). grid: (ceil(T/16), ceil(T/16), B*H).
// Dynamic shared memory: 2 * 16 * (dh+1) floats.
__global__ void attn_scores_kernel(const float* q, const float* k, float* scores,
                                   const int32_t* lens, int B, int T, int H, int dh,
                                   int window, int causal) {
    extern __shared__ float smem[];
    const int stride = dh + 1;
    float* q_s = smem;               // [16][stride] q tile, rows are t1
    float* k_s = smem + 16 * stride; // [16][stride] k tile, rows are t2
    int t1_base = blockIdx.y * 16;
    int t2_base = blockIdx.x * 16;
    int bh = blockIdx.z;  // b * H + h
    int b = bh / H;
    int h = bh % H;
    int d = H * dh;
    int r = threadIdx.y;  // t1 offset within tile
    int c = threadIdx.x;  // t2 offset within tile

    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int tile_elems = 16 * dh;
    for (int idx = tid; idx < tile_elems; idx += 256) {
        int rr = idx / dh;
        int ii = idx % dh;
        q_s[rr * stride + ii] = (t1_base + rr < T)
            ? q[(b * T + t1_base + rr) * d + h * dh + ii] : 0.0f;
        k_s[rr * stride + ii] = (t2_base + rr < T)
            ? k[(b * T + t2_base + rr) * d + h * dh + ii] : 0.0f;
    }
    __syncthreads();

    int t1 = t1_base + r;
    int t2 = t2_base + c;
    if (t1 >= T || t2 >= T) return;
    float* s = &scores[bh * T * T];
    int len = lens[b];
    if (!m5_causal::attn_pair_visible(t1, t2, len, window, causal)) {
        s[t1 * T + t2] = -INFINITY;
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < dh; i++) {
        sum += q_s[r * stride + i] * k_s[c * stride + i];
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

// Attention output: out[b,t1,h,i] = sum_{t2=0}^{T-1} probs[bh,t1,t2] * v[b,t2,h,i].
// probs are exactly 0 at masked/padding positions, so no mask logic is needed
// here; padding rows sum to exactly 0.
__global__ void attn_out_kernel(const float* probs, const float* v, float* out,
                                int B, int T, int H, int dh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // over dh
    int t1 = blockIdx.y;                            // over T
    int bh = blockIdx.z;                            // over B*H
    if (i >= dh || t1 >= T || bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int d = H * dh;
    const float* p = &probs[bh * T * T + t1 * T];
    float sum = 0.0f;
    for (int t2 = 0; t2 < T; t2++) {
        sum += p[t2] * v[(b * T + t2) * d + h * dh + i];
    }
    out[(b * T + t1) * d + h * dh + i] = sum;
}

// ---------------------------------------------------------------------------
// Gem 4 frontier (rig/gem4-port): causal selective diagonal SSM scan
// (Mamba-style) replacing the attention sublayer in scan layers
// (layer_window(l) != -1).
//
// Per channel i in [0,d), per example b (CAUSAL — the task layout is
// causally ordered, evidence first, [DECIDE] readout last):
//   z_t     = W_down^T x_t            (r-dim bottleneck, W_down [d,r])
//   Dpre_t  = U_D z_t,  b_t = U_B z_t,  c_t = U_C z_t   (U_* [r,d])
//   s_t     = softplus(Dpre_t)         (per channel)
//   a_t     = exp(s_t * A_i)           (A_i < 0 => a in (0,1], stable decay)
//   h_i(t)  = a_i(t) * h_i(t-1) + b_i(t) * x_i(t)      h(-1) = 0
//   y_i(t)  = c_i(t) * h_i(t) + D_i * x_i(t)
// Coefficients (z/Dpre/b/c) are precomputed for ALL positions by tiled
// matmul kernels (fully parallel over bt); the scan kernel itself is a pure
// per-thread elementwise chain — thread i owns channel i, h_i lives in a
// register, NO syncthreads, O(1) work per t.
//
// Determinism: fixed-order loops everywhere, one writer per element, no
// atomics, no cross-thread state. Padding rows t >= len: y zeroed (forward),
// all grad buffers zeroed (backward) — buffers are reused across layers.
// A/D parameter grads use the two-stage deterministic reduction (per-example
// partials with a unique writer per slot + single-block fixed-order reduce,
// mirroring the rmsnorm dw discipline); the former cross-block
// "d_A[i] += accA" accumulation raced and is NOT used.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float ssm_softplus(float x) {
    // stable softplus: max(x,0) + log1p(exp(-|x|))
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

// A block owns a tile of independent channel recurrences. grid.x is the
// example and grid.y covers ceil(d / 128) channel tiles, so wider scans can
// span SMs instead of serializing channels inside one block. Each channel
// keeps its original ascending-time recurrence and operation order; scheduling
// tiles on different SMs therefore preserves per-element numerics.
inline constexpr int kSsmScanBlockThreads = 128;

inline dim3 ssm_scan_launch_grid(int B, int d) {
    return dim3(static_cast<unsigned>(B),
                static_cast<unsigned>((d + kSsmScanBlockThreads - 1) /
                                      kSsmScanBlockThreads));
}

// Forward scan. x/Dpre/b/c/y/hsave are [B*T, d] token-major; A/D are [d].
// hsave may be nullptr (eval mode) — per-layer h save for the backward.
__global__ void ssm_scan_kernel(const float* x, const float* Dpre,
                                const float* b, const float* c,
                                const float* A, const float* D, float* y,
                                float* hsave, const int32_t* lens,
                                int B, int T, int d) {
    int ex = blockIdx.x;   // example index (avoids colliding with coeff b)
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (ex >= B || i >= d) return;
    int len = lens[ex];
    float h = 0.0f;
    float Ai = A[i], Di = D[i];
    for (int t = 0; t < len; t++) {
        int idx = (ex * T + t) * d + i;
        float s = ssm_softplus(Dpre[idx]);
        float a = expf(s * Ai);
        float xi = x[idx];
        h = a * h + b[idx] * xi;
        y[idx] = c[idx] * h + Di * xi;
        if (hsave) hsave[idx] = h;
    }
    for (int t = len; t < T; t++) y[(ex * T + t) * d + i] = 0.0f;
}

// Backward scan (reverse fixed order, per-thread channel chain).
// Inputs: d_y (=[bt,d] grad w.r.t. y), saved h (hsave, from forward), the
// forward coefficient buffers Dpre/b/c, x, params A/D.
// Outputs (all [bt,d] unless noted, padding rows zeroed):
//   d_x   -> written directly into d_g_ln1_ (ASSIGN; caller adds the
//            via-z path afterwards)
//   d_dpre, d_b, d_c -> scratch buffers for the matmul backward chain
//   d_Ap, d_Dp -> per-example A/D grad partials [B, d]; unique writer per
//            slot (race-free), reduced by ssm_ad_reduce_kernel afterwards
// Chain rule per channel i, t = len-1..0 (carry = d h_i(t+1) total):
//   g        = d_y[t,i]*c[t,i] + carry
//   d_a      = g * h[t-1,i]                    (h[-1] = 0)
//   d_b[t,i] = g * x[t,i]
//   d_c[t,i] = d_y[t,i] * h[t,i]
//   d_x[t,i] = g * b[t,i] + d_y[t,i] * D_i
//   d_D[i]  += d_y[t,i] * x[t,i]
//   d_Dpre[t,i] = d_a * A_i * a * sigmoid(Dpre[t,i])
//   d_A[i]  += d_a * s * a                     (a = exp(s*A), s = softplus)
//   carry    = g * a[t,i]
__global__ void ssm_scan_backward_kernel(const float* x, const float* Dpre,
                                         const float* b, const float* c,
                                         const float* A, const float* D,
                                         const float* d_y, const float* hsave,
                                         const int32_t* lens,
                                         float* d_x, float* d_dpre,
                                         float* d_b, float* d_c,
                                         float* d_Ap, float* d_Dp,
                                         int B, int T, int d) {
    int ex = blockIdx.x;   // example index (avoids colliding with coeff b)
    int i = blockIdx.y * blockDim.x + threadIdx.x;
    if (ex >= B || i >= d) return;
    int len = lens[ex];
    float Ai = A[i], Di = D[i];
    float carry = 0.0f, accA = 0.0f, accD = 0.0f;
    for (int t = len - 1; t >= 0; t--) {
        int idx = (ex * T + t) * d + i;
        float dpre = Dpre[idx];
        float s = ssm_softplus(dpre);
        float a = expf(s * Ai);
        float h_t = hsave[idx];
        float h_prev = (t > 0) ? hsave[idx - d] : 0.0f;
        float dy = d_y[idx];
        float xi = x[idx];
        float g = dy * c[idx] + carry;
        float d_a = g * h_prev;
        d_b[idx] = g * xi;
        d_c[idx] = dy * h_t;
        d_x[idx] = g * b[idx] + dy * Di;
        accD += dy * xi;
        // d_dpre = d_a * (da/ds) * (ds/ddpre) = d_a * (a*Ai) * sigmoid(dpre)
        d_dpre[idx] = d_a * (a * Ai) / (1.0f + expf(-dpre));
        accA += d_a * s * a;
        carry = g * a;
    }
    for (int t = len; t < T; t++) {
        int idx = (ex * T + t) * d + i;
        d_x[idx] = 0.0f; d_dpre[idx] = 0.0f;
        d_b[idx] = 0.0f; d_c[idx] = 0.0f;
    }
    d_Ap[ex * d + i] = accA;  // per-example partial; unique writer per slot (race-free)
    d_Dp[ex * d + i] = accD;
}

// Deterministic fixed-order reduce of per-example SSM A/D grad partials into
// d_grads_. Mirrors rmsnorm_dw_reduce_kernel: single block, fixed ex order,
// single writer per output slot. Replaces the former cross-block
// "d_A[i] += accA" in ssm_scan_backward_kernel, which raced across the B
// blocks (lost updates + run-order-dependent results).
__global__ void ssm_ad_reduce_kernel(const float* partials, float* dw,
                                     int B, int d) {
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0.0f;
        for (int e = 0; e < B; e++) acc += partials[e * d + i];
        dw[i] += acc;
    }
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

// ---------------------------------------------------------------------------
// Probit (Thurstone Case-V) quadrature aggregation on pooled option vectors —
// loop14 gem-choice combo (Gem 1 link x Gem 2 pooled sufficient statistics).
//
// For pooled examples (pool_ok[b]) the readout replaces loop13-A's softmax
// link with the probit link matched to the generator's Gaussian noise family.
// Each option's mean-pooled value-token vector o_k feeds TWO shared [d] maps
// (RUM weight sharing across options):
//   mu_k  = sum_i o_k[i] * w_mu[i]
//   raw_k = sum_i o_k[i] * w_tau[i];  tau_k = TAU_FLOOR + softplus(raw_k)
// and P(k best) is computed by fixed-grid log-space Simpson quadrature (G=256)
// of the Case-V integral  P(k) = ∫ f_k(z) * prod_{j!=k} F_j(z) dz  on [0,1]
// with truncated-normal f/F — the same aggregation prepare.py uses for its
// stored targets (z_k|x ~ TN(mu_k, tau^2; [0,1])). logP_k is written into the
// logits buffer and the existing masked-softmax/CE/Brier epilogue is
// unchanged, so dlogits holds d(loss)/d(logP_k). Fallback examples (pool_ok=0)
// keep the incumbent [DECIDE] -> W_head softmax readout untouched.
//
// The device math below is ported verbatim from the CPU-validated gem-choice#1
// probit head (commit 5c181e4): G=256 float32 log-space quadrature fed the
// TRUE mu/tau reproduces the stored G=4096 float64 targets to KL ~5e-10 nats,
// and the analytic backward matches central finite differences to ~5e-8
// relative. Everything is log-space; log F_j(z) = log(Phi(az)-Phi(a0)) - logZ_j
// with tail-stable probit_logPhiDiff (upper tail mirrored to the lower tail;
// 5-term asymptotic log-Phi below x = -12). DETERMINISM: no atomicAdd;
// fixed-order loops, single writer per output element; every multiply-add pair
// in the shared device functions uses explicit _rn intrinsics, which pin the
// instruction sequence under the build's --use_fast_math (FMA contraction), so
// the backward kernel's recomputation is bit-identical to the forward.
// ---------------------------------------------------------------------------

static constexpr int PROBIT_G = 256;               // Simpson intervals on [0,1]
static constexpr float PROBIT_TAU_FLOOR = 0.02f;   // tau floor (prepare.py guard)
static constexpr float PROBIT_LOG_SQRT_2PI = 0.91893853f;   // 0.5*log(2*pi)
static constexpr float PROBIT_INV_SQRT2 = 0.70710678f;       // 1/sqrt(2)
static constexpr float PROBIT_LOGW_BASE = -6.6437898f;       // log(1/(3*G))
static constexpr float PROBIT_LOG2 = 0.69314718f;            // log(2)
static constexpr float PROBIT_LOG4 = 1.3862944f;             // log(4)

// Stable log Phi(x). Direct erfcf for x >= -12 (result stays in the float32
// normal range); 5-term asymptotic expansion of log Phi below. All
// multiply-add pairs use explicit _rn intrinsics (see block comment above).
__device__ __forceinline__ float probit_logPhi(float x) {
    if (x >= -12.0f) {
        float t = -x * PROBIT_INV_SQRT2;
        float v = 0.5f * erfcf(t);
        return logf(v);
    }
    float x2 = __fmul_rn(x, x);
    float inv2 = 1.0f / x2;
    float i2 = __fmul_rn(inv2, inv2);
    float i3 = __fmul_rn(i2, inv2);
    float i4 = __fmul_rn(i2, i2);
    float corr = __fsub_rn(1.0f, inv2);
    corr = __fmaf_rn(3.0f, i2, corr);
    corr = __fmaf_rn(-15.0f, i3, corr);
    corr = __fmaf_rn(105.0f, i4, corr);
    float r = __fmul_rn(-0.5f, x2);
    r = __fsub_rn(r, logf(-x));
    r = __fsub_rn(r, PROBIT_LOG_SQRT_2PI);
    r = __fadd_rn(r, logf(corr));
    return r;
}

// log(Phi(hi) - Phi(lo)) for hi > lo; -inf when hi <= lo (F = 0). Upper-tail
// arguments are mirrored to the lower tail via Phi(h)-Phi(l) = Phi(-l)-Phi(-h)
// so the asymptotic branch only ever sees negative arguments.
__device__ __forceinline__ float probit_logPhiDiff(float hi, float lo) {
    if (!(hi > lo)) return -INFINITY;
    if (lo >= 0.0f) {
        float t = hi;
        hi = -lo;
        lo = -t;
    }
    float lhi = probit_logPhi(hi);
    float llo = probit_logPhi(lo);
    float d = llo - lhi;
    float e = expf(d);
    float m = -e;
    float l1 = log1pf(m);
    return lhi + l1;
}

// log standard-normal pdf.
__device__ __forceinline__ float probit_logphi(float x) {
    float x2 = __fmul_rn(x, x);
    float r = __fmul_rn(-0.5f, x2);
    r = __fsub_rn(r, PROBIT_LOG_SQRT_2PI);
    return r;
}

// softplus(x) = log(1+e^x), stable for all x; derivative is probit_sigmoid.
__device__ __forceinline__ float probit_softplus(float x) {
    float a = fabsf(x);
    float e = expf(-a);
    float l = log1pf(e);
    float m = fmaxf(x, 0.0f);
    return m + l;
}

__device__ __forceinline__ float probit_sigmoid(float x) {
    float e = expf(-x);
    float d = 1.0f + e;
    return 1.0f / d;
}

// Per-option head parameters from a pooled option vector o (shared [d] maps):
//   mu = o . w_mu;  raw = o . w_tau;  tau = TAU_FLOOR + softplus(raw);
//   a0 = -mu/tau;  a1 = (1-mu)/tau;  logZ = log(Phi(a1)-Phi(a0)).
// Explicit __fmaf_rn accumulation: identical instructions in every kernel.
__device__ __forceinline__ void probit_option_params_shared(
    const float* o, const float* w_mu, const float* w_tau, int d,
    float* mu, float* raw, float* tau, float* a0, float* a1, float* logZ) {
    float m = 0.0f;
    float r = 0.0f;
    for (int i = 0; i < d; i++) {
        m = __fmaf_rn(o[i], w_mu[i], m);
        r = __fmaf_rn(o[i], w_tau[i], r);
    }
    float t = probit_softplus(r);
    t += PROBIT_TAU_FLOOR;
    float aa0 = (0.0f - m) / t;
    float aa1 = (1.0f - m) / t;
    *mu = m;
    *raw = r;
    *tau = t;
    *a0 = aa0;
    *a1 = aa1;
    *logZ = probit_logPhiDiff(aa1, aa0);
}

// logF[j][g] = log truncated-normal CDF of option j at grid point z_g = g/G:
//   log(Phi((z_g-mu_j)/tau_j) - Phi(-mu_j/tau_j)) - logZ_j.
__device__ __forceinline__ float probit_logF_entry(
    const float* s_mu, const float* s_tau, const float* s_a0, const float* s_logZ,
    int j, int g) {
    float z = (float)g / (float)PROBIT_G;
    float az = (z - s_mu[j]) / s_tau[j];
    float raw = probit_logPhiDiff(az, s_a0[j]);
    return raw - s_logZ[j];
}

// Quadrature term for option k at grid point g:
//   term = log w_g + log f_k(z_g) + sum_{j != k, j < K} logF[j][g]
// with log f_k(z) = -0.5 u^2 - log(tau_k) - 0.5 log(2pi) - logZ_k,
// u = (z_g - mu_k)/tau_k, and Simpson log-weights
// log w_g = log(1/(3G)) + {0 at endpoints, log 4 odd, log 2 even interior}.
// At g = 0 every logF[j][0] = -inf, so term = -inf for K >= 2 (integrand is
// exactly 0 at z = 0); for K = 1 the j-loop is empty and term stays finite.
__device__ __forceinline__ float probit_term(
    const float* s_logF, const float* s_mu, const float* s_tau, const float* s_logZ,
    int k, int g, int K) {
    float z = (float)g / (float)PROBIT_G;
    float u = (z - s_mu[k]) / s_tau[k];
    float u2 = __fmul_rn(u, u);
    float logf_k = __fmul_rn(-0.5f, u2);
    logf_k = __fsub_rn(logf_k, logf(s_tau[k]));
    logf_k = __fsub_rn(logf_k, PROBIT_LOG_SQRT_2PI);
    logf_k = __fsub_rn(logf_k, s_logZ[k]);
    float logw = PROBIT_LOGW_BASE;
    if (g == 0 || g == PROBIT_G) {
        // endpoint Simpson weight 1: logw unchanged
    } else if (g & 1) {
        logw = __fadd_rn(logw, PROBIT_LOG4);
    } else {
        logw = __fadd_rn(logw, PROBIT_LOG2);
    }
    float term = __fadd_rn(logw, logf_k);
    for (int j = 0; j < K; j++) {
        if (j == k) continue;
        term = __fadd_rn(term, s_logF[j * (PROBIT_G + 1) + g]);
    }
    return term;
}

// Readout head forward. One block per example b (128 threads).
//   phase 1 (thread 0): find the [DECIDE] position p in [0, len); if absent
//           (e.g. truncated sequence) fall back to len-1 and set found=0.
//   phase 2: cache h = lnfinal[b, p, :] in shared memory (fallback path).
//   phase 3 (pooled examples, pool_ok[b]): per-option mu/raw/tau/a0/a1/logZ
//            from o_k via the shared w_mu/w_tau maps (threads k), then the
//            logF table [k_max][G+1], then logP_k = logsumexp_g term_kg
//            (fixed order over g, threads k) written into the logits buffer.
//   phase 3 (fallback examples): logits[b,k] = sum_i h[i] * W_head[i,k].
//   phase 4 (thread 0): masked softmax over k < K (logits for k >= K are
//            ignored and probs written as exactly 0); in train mode also
//            per-example nll/brier and dlogits = d(loss)/d(logits) scaled by
//            1/B, including the brier_aux term:
//              CE:    (p_k - t_k) / B
//              Brier: brier_aux * 2 p_k ((p_k - t_k) - sum_j p_j (p_j - t_j)) / B
//            (for pooled examples logits hold logP_k, so dlogits is
//            d(loss)/d(logP_k) — identical formulas, logP in the logits role)
__global__ void head_forward_kernel(const float* lnfinal, const uint16_t* tokens,
                                    const int32_t* lens, const int32_t* ks,
                                    int decide_id, const float* W_head,
                                    const float* option_pool,
                                    const int32_t* pool_ok,
                                    const float* w_mu,
                                    const float* w_tau,
                                    const float* targets, float brier_aux,
                                    float* logits, float* probs,
                                    int32_t* decide_pos, int32_t* found,
                                    float* dlogits, float* ex_nll, float* ex_brier,
                                    int B, int T, int d, int k_max, int train_mode) {
    int b = blockIdx.x;
    if (b >= B) return;
    extern __shared__ float smem[];  // h[d] | mu,raw,tau,a0,a1,logZ [k_max] | logF[k_max][G+1]
    float* h = &smem[0];
    float* s_mu = h + d;
    float* s_raw = s_mu + k_max;
    float* s_tau = s_raw + k_max;
    float* s_a0 = s_tau + k_max;
    float* s_a1 = s_a0 + k_max;
    float* s_logZ = s_a1 + k_max;
    float* s_logF = s_logZ + k_max;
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
    if (pool_ok[b]) {
        // Pooled probit readout (loop14 combo): shared maps -> mu_k/tau_k ->
        // Case-V quadrature aggregation -> logP_k into the logits buffer.
        int K = ks[b];
        for (int k = threadIdx.x; k < k_max; k += blockDim.x) {
            const float* o = &option_pool[(b * k_max + k) * d];
            float mu, raw, tau, a0, a1, logZ;
            probit_option_params_shared(o, w_mu, w_tau, d,
                                        &mu, &raw, &tau, &a0, &a1, &logZ);
            s_mu[k] = mu;
            s_raw[k] = raw;
            s_tau[k] = tau;
            s_a0[k] = a0;
            s_a1[k] = a1;
            s_logZ[k] = logZ;
        }
        __syncthreads();
        int table = k_max * (PROBIT_G + 1);
        for (int idx = threadIdx.x; idx < table; idx += blockDim.x) {
            int j = idx / (PROBIT_G + 1);
            int g = idx - j * (PROBIT_G + 1);
            s_logF[idx] = probit_logF_entry(s_mu, s_tau, s_a0, s_logZ, j, g);
        }
        __syncthreads();
        for (int k = threadIdx.x; k < k_max; k += blockDim.x) {
            float m = -INFINITY;
            for (int g = 0; g <= PROBIT_G; g++) {
                float term = probit_term(s_logF, s_mu, s_tau, s_logZ, k, g, K);
                m = fmaxf(m, term);
            }
            float logP = -INFINITY;
            if (m > -INFINITY) {
                float sum = 0.0f;
                for (int g = 0; g <= PROBIT_G; g++) {
                    float term = probit_term(s_logF, s_mu, s_tau, s_logZ, k, g, K);
                    sum += expf(term - m);
                }
                logP = m + logf(sum);
            }
            logits[b * k_max + k] = logP;
        }
    } else {
        // K-mismatch fallback: incumbent [DECIDE] -> W_head readout.
        for (int k = threadIdx.x; k < k_max; k += blockDim.x) {
            float acc = 0.0f;
            for (int i = 0; i < d; i++) acc += h[i] * W_head[i * k_max + k];
            logits[b * k_max + k] = acc;
        }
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

// Option-line detection + mean-pooling of value-token hidden states.
// Thread 0 scans [1, first SEP) for option -> canonical number -> colon.
// Each value span runs from after its colon to the next header or SEP. Only
// those spans consult the numeric mask; header roles are never ORed into it.
// Count/forward-pool/fallback semantics match the pinned V=162 control for
// canonical generator sequences. Fixed-order loops; no atomicAdd.
__global__ void option_pool_kernel(const uint16_t* tokens, const int32_t* lens,
                                   const int32_t* ks, const float* lnfinal,
                                   float* option_pool, int32_t* pool_info,
                                   int32_t* pool_ok, OptionRoleView roles,
                                   int a1_mode, int decide_id,
                                   int B, int T, int d, int k_max) {
    int b = blockIdx.x;
    if (b >= B) return;
    __shared__ int s_start[kOptionPoolMaxK];
    __shared__ int s_end[kOptionPoolMaxK];
    __shared__ int s_count[kOptionPoolMaxK];
    __shared__ int s_nlines;
    const uint16_t* tok = &tokens[b * T];
    int len = lens[b];
    if (threadIdx.x == 0) {
        int n = 0;
        int ok = 1;
        if (a1_mode) {
            // O-arm A1 mode: option lines live AFTER the second SEP as
            // SEP-delimited spans, position-indexed (span j -> option j).
            // A1 option ids are frequently multi-token, so the canonical
            // header grammar cannot parse them; position indexing is exact
            // for the A1 contract [CLS] state [SEP] instr [SEP]
            // (optline [SEP])*K [DECIDE]. Every span token is pooled (the
            // numeric-mask gate is a canonical-grammar concept; A1 value
            // spans are frequently zero-numeric, e.g. score levels).
            // Fail closed: missing SEPs, missing final [DECIDE], empty
            // spans, K mismatch, or trailing tokens before [DECIDE] all
            // keep the incumbent pool_ok=0 [DECIDE] fallback.
            int sep1 = option_role_find_sep(roles, tok, len);
            int sep2 = -1;
            if (sep1 >= 0) {
                for (int t = sep1 + 1; t < len; t++) {
                    if ((int)tok[t] == roles.sep_id) { sep2 = t; break; }
                }
            }
            if (sep2 < 0 || len < 1 || (int)tok[len - 1] != decide_id) {
                ok = 0;
            } else {
                int start = sep2 + 1;
                for (int t = sep2 + 1; t < len; t++) {
                    if ((int)tok[t] != roles.sep_id) continue;
                    if (n >= k_max || n >= kOptionPoolMaxK) { ok = 0; break; }
                    if (t <= start) { ok = 0; break; }  // empty span
                    s_start[n] = start;
                    s_end[n] = t;
                    s_count[n] = t - start;  // A1 mode pools every span token
                    n++;
                    start = t + 1;
                }
                if (ok && start < len - 1) ok = 0;  // tokens between last SEP and [DECIDE]
                if (ok && n != ks[b]) ok = 0;
                if (ok && n < 1) ok = 0;
            }
        } else {
        int sep = option_role_find_sep(roles, tok, len);
        ok = (sep >= 0) ? 1 : 0;
        if (sep >= 0) {
            int prev = -1;
            for (int t = 1; t + 2 < sep; t++) {
                int number = option_role_header_number(roles, tok, t, sep);
                if (number > 0) {
                    if (number != n + 1) { ok = 0; continue; }
                    if (n >= k_max || n >= kOptionPoolMaxK) { ok = 0; continue; }
                    s_start[n] = t + 3;
                    if (prev >= 0) s_end[prev] = t;
                    prev = n;
                    n++;
                }
            }
            if (prev >= 0) s_end[prev] = sep;
            for (int j = 0; j < n; j++) {
                int c = 0;
                for (int t = s_start[j]; t < s_end[j]; t++) {
                    bool valid = true;
                    if (option_role_numeric_token(roles, (int)tok[t], &valid)) c++;
                    if (!valid) ok = 0;
                }
                s_count[j] = c;
                if (c == 0) ok = 0;
            }
            if (n != ks[b]) ok = 0;
        }
        }  // !a1_mode
        s_nlines = n;
        pool_ok[b] = ok;
        for (int j = 0; j < k_max; j++) {
            int32_t* info = &pool_info[(b * k_max + j) * 3];
            if (j < n) {
                info[0] = s_start[j]; info[1] = s_end[j]; info[2] = s_count[j];
            } else {
                info[0] = 0; info[1] = 0; info[2] = 0;
            }
        }
    }
    __syncthreads();
    int n = s_nlines;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        for (int j = 0; j < k_max; j++) {
            float* out = &option_pool[(b * k_max + j) * d + i];
            if (j < n && s_count[j] > 0) {
                float acc = 0.0f;
                for (int t = s_start[j]; t < s_end[j]; t++) {
                    // A1 mode pools every span token (s_count = span length);
                    // canonical mode pools numeric-mask tokens only.
                    if (a1_mode || option_role_numeric_token(roles, (int)tok[t]))
                        acc += lnfinal[(b * T + t) * d + i];
                }
                *out = acc / (float)s_count[j];
            } else {
                *out = 0.0f;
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
// Experiment A: examples using the pooled readout (pool_ok[b]) do not
// involve W_head and are skipped.
__global__ void head_backward_dw_kernel(const float* lnfinal, const int32_t* decide_pos,
                                        const int32_t* pool_ok,
                                        const float* dlogits, float* dW,
                                        int B, int T, int d, int k_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over d * k_max
    if (idx >= d * k_max) return;
    int i = idx / k_max;
    int k = idx % k_max;
    float acc = 0.0f;
    for (int b = 0; b < B; b++) {
        if (pool_ok[b]) continue;
        int p = decide_pos[b];
        acc += dlogits[b * k_max + k] * lnfinal[(b * T + p) * d + i];
    }
    dW[i * k_max + k] += acc;
}

// Head backward, input gradient: scatter g_b[i] = sum_k dlogits[b,k] * W[i,k]
// into d_lnfinal at (b, decide_pos[b]). Thread per (b,i); decide_pos is unique
// per b so every element has exactly one writer. d_lnfinal must be zeroed first.
// Experiment A: pooled examples (pool_ok[b]) have no [DECIDE] path; skipped.
__global__ void head_backward_dh_kernel(const float* W_head, const int32_t* decide_pos,
                                        const int32_t* pool_ok,
                                        const float* dlogits, float* d_lnfinal,
                                        int B, int T, int d, int k_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B * d
    if (idx >= B * d) return;
    int b = idx / d;
    if (pool_ok[b]) return;
    int i = idx % d;
    int p = decide_pos[b];
    float acc = 0.0f;
    for (int k = 0; k < k_max; k++) {
        acc += dlogits[b * k_max + k] * W_head[i * k_max + k];
    }
    d_lnfinal[(b * T + p) * d + i] = acc;
}

// Loop14 combo, pooled probit backward, stage 1 (one block per example b, 128
// threads; pooled examples only): recompute mu/tau/logF/terms bit-identically
// to the forward kernel from the pooled vectors o_k, form q[k][g] = softmax
// over g of term_kg, then accumulate the analytic chain rule
//   dL/dmu_j  = sum_g [ A_jg * dlogF_jg/dmu_j + gj*q_jg * dlogf_jg/dmu_j ]
//   dL/dtau_j = sum_g [ A_jg * dlogF_jg/dtau_j + gj*q_jg * dlogf_jg/dtau_j ]
//   A_jg = T_g - gj*q_jg,  T_g = sum_k dlogP_k * q_kg,  gj = dlogP_j
// and write dL/dmu_j and dL/draw_j = dL/dtau_j * sigmoid(raw_j) per (b, j)
// (0 for j >= K). Derivations identical to the gem-choice#1 probit head
// (commit 5c181e4, finite-difference validated); only the parameter source
// changes ([DECIDE] h with [d,k_max] columns -> pooled o_k with shared [d]
// maps). Derivatives (validated by finite differences):
//   dlogF/dmu  = (1/tau)(-e_az + e_a0F + e_a1 - e_a0Z)
//   dlogF/dtau = (1/tau)(-az*e_az + a0*e_a0F + a1*e_a1 - a0*e_a0Z)
//   dlogf/dmu  = (1/tau)(az + e_a1 - e_a0Z)
//   dlogf/dtau = (1/tau)(az^2 - 1 + a1*e_a1 - a0*e_a0Z)
// with e_az = phi(az)/(Phi(az)-Phi(a0)), e_a0F = phi(a0)/(Phi(az)-Phi(a0)),
// e_a1 = phi(a1)/Z, e_a0Z = phi(a0)/Z, all evaluated in log space.
// Zero-coefficient terms are skipped, which also avoids 0 * inf at g = 0
// (where logF = -inf but q = 0 and T_0 = 0 exactly for K >= 2).
__global__ void probit_pool_backward_kernel(
    const float* option_pool, const int32_t* pool_ok, const int32_t* ks,
    const float* w_mu, const float* w_tau, const float* dlogits,
    float* dmu_out, float* draw_out, int B, int d, int k_max) {
    int b = blockIdx.x;
    if (b >= B || !pool_ok[b]) return;
    extern __shared__ float smem[];  // 6*k_max | logF[k_max][G+1] | q[k_max][G+1] | T[G+1]
    float* s_mu = &smem[0];
    float* s_raw = s_mu + k_max;
    float* s_tau = s_raw + k_max;
    float* s_a0 = s_tau + k_max;
    float* s_a1 = s_a0 + k_max;
    float* s_logZ = s_a1 + k_max;
    float* s_logF = s_logZ + k_max;
    float* s_q = s_logF + k_max * (PROBIT_G + 1);
    float* s_T = s_q + k_max * (PROBIT_G + 1);
    int K = ks[b];
    for (int k = threadIdx.x; k < k_max; k += blockDim.x) {
        const float* o = &option_pool[(b * k_max + k) * d];
        float mu, raw, tau, a0, a1, logZ;
        probit_option_params_shared(o, w_mu, w_tau, d,
                                    &mu, &raw, &tau, &a0, &a1, &logZ);
        s_mu[k] = mu;
        s_raw[k] = raw;
        s_tau[k] = tau;
        s_a0[k] = a0;
        s_a1[k] = a1;
        s_logZ[k] = logZ;
    }
    __syncthreads();
    int table = k_max * (PROBIT_G + 1);
    for (int idx = threadIdx.x; idx < table; idx += blockDim.x) {
        int j = idx / (PROBIT_G + 1);
        int g = idx - j * (PROBIT_G + 1);
        s_logF[idx] = probit_logF_entry(s_mu, s_tau, s_a0, s_logZ, j, g);
    }
    __syncthreads();
    for (int k = threadIdx.x; k < k_max; k += blockDim.x) {
        float m = -INFINITY;
        for (int g = 0; g <= PROBIT_G; g++) {
            float term = probit_term(s_logF, s_mu, s_tau, s_logZ, k, g, K);
            m = fmaxf(m, term);
        }
        if (m > -INFINITY) {
            float sum = 0.0f;
            for (int g = 0; g <= PROBIT_G; g++) {
                float term = probit_term(s_logF, s_mu, s_tau, s_logZ, k, g, K);
                s_q[k * (PROBIT_G + 1) + g] = term;
                sum += expf(term - m);
            }
            float logP = m + logf(sum);
            for (int g = 0; g <= PROBIT_G; g++) {
                float term = s_q[k * (PROBIT_G + 1) + g];
                s_q[k * (PROBIT_G + 1) + g] = expf(term - logP);
            }
        } else {
            for (int g = 0; g <= PROBIT_G; g++) {
                s_q[k * (PROBIT_G + 1) + g] = 0.0f;
            }
        }
    }
    __syncthreads();
    for (int g = threadIdx.x; g <= PROBIT_G; g += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < k_max; k++) {
            acc += dlogits[b * k_max + k] * s_q[k * (PROBIT_G + 1) + g];
        }
        s_T[g] = acc;
    }
    __syncthreads();
    for (int j = threadIdx.x; j < k_max; j += blockDim.x) {
        float dmu = 0.0f;
        float dtau = 0.0f;
        if (j < K) {
            float gj = dlogits[b * k_max + j];
            float mu = s_mu[j];
            float tau = s_tau[j];
            float a0 = s_a0[j];
            float a1 = s_a1[j];
            float logZ = s_logZ[j];
            float lphi_a0 = probit_logphi(a0);
            float lphi_a1 = probit_logphi(a1);
            float e_a1 = expf(lphi_a1 - logZ);
            float e_a0Z = expf(lphi_a0 - logZ);
            float inv_tau = 1.0f / tau;
            for (int g = 0; g <= PROBIT_G; g++) {
                float q_jg = s_q[j * (PROBIT_G + 1) + g];
                float gjq = gj * q_jg;
                float A_jg = s_T[g] - gjq;
                if (A_jg != 0.0f) {
                    float z = (float)g / (float)PROBIT_G;
                    float az = (z - mu) / tau;
                    float Draw = s_logF[j * (PROBIT_G + 1) + g] + logZ;
                    float e_az = expf(probit_logphi(az) - Draw);
                    float e_a0F = expf(lphi_a0 - Draw);
                    float t1 = -e_az + e_a0F;
                    t1 += e_a1;
                    t1 -= e_a0Z;
                    float dlogF_dmu = t1 * inv_tau;
                    float u1 = az * e_az;
                    float u2 = a0 * e_a0F;
                    float u3 = a1 * e_a1;
                    float u4 = a0 * e_a0Z;
                    float t2 = -u1 + u2;
                    t2 += u3;
                    t2 -= u4;
                    float dlogF_dtau = t2 * inv_tau;
                    dmu += A_jg * dlogF_dmu;
                    dtau += A_jg * dlogF_dtau;
                }
                if (gjq != 0.0f) {
                    float z = (float)g / (float)PROBIT_G;
                    float az = (z - mu) / tau;
                    float v1 = az + e_a1;
                    v1 -= e_a0Z;
                    float dlogf_dmu = v1 * inv_tau;
                    float w1 = az * az;
                    w1 -= 1.0f;
                    float w2 = a1 * e_a1;
                    w1 += w2;
                    float w3 = a0 * e_a0Z;
                    w1 -= w3;
                    float dlogf_dtau = w1 * inv_tau;
                    dmu += gjq * dlogf_dmu;
                    dtau += gjq * dlogf_dtau;
                }
            }
        }
        dmu_out[b * k_max + j] = dmu;
        float sig = probit_sigmoid(s_raw[j]);
        draw_out[b * k_max + j] = dtau * sig;
    }
}

// Loop14 combo, pooled-readout backward, shared-map gradients:
//   dw_mu[i]  += sum_{b pooled} sum_{k<K} dmu[b,k]  * o_{b,k}[i]
//   dw_tau[i] += sum_{b pooled} sum_{k<K} draw[b,k] * o_{b,k}[i]
// Thread per i; fixed order over b then k; single writer per element.
__global__ void option_pool_backward_dw_kernel(const float* option_pool,
                                               const int32_t* pool_ok,
                                               const int32_t* ks,
                                               const float* dmu,
                                               const float* draw,
                                               float* dw_mu,
                                               float* dw_tau,
                                               int B, int d, int k_max) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= d) return;
    float acc_mu = 0.0f;
    float acc_tau = 0.0f;
    for (int b = 0; b < B; b++) {
        if (!pool_ok[b]) continue;
        int K = ks[b];
        for (int k = 0; k < K; k++) {
            float o_i = option_pool[(b * k_max + k) * d + i];
            acc_mu += dmu[b * k_max + k] * o_i;
            acc_tau += draw[b * k_max + k] * o_i;
        }
    }
    dw_mu[i] += acc_mu;
    dw_tau[i] += acc_tau;
}

// Loop14 combo, pooled-readout backward, input gradient: scatter
//   g = (dmu[b,k] * w_mu[i] + draw[b,k] * w_tau[i]) / count
// back to every value-token position of line k (chain through
// o_k[i] = mean of the line's value-token states and mu_k/raw_k = shared maps
// on o_k). Lines are disjoint spans, so each d_lnfinal element has exactly one
// writer; the buffer is zeroed before the head backward. Fixed-order loop
// over t ascending; no atomicAdd.
__global__ void option_pool_backward_dh_kernel(const uint16_t* tokens,
                                               const int32_t* pool_ok,
                                               const int32_t* ks,
                                               const int32_t* pool_info,
                                               const float* dmu,
                                               const float* draw,
                                               const float* w_mu,
                                               const float* w_tau,
                                               float* d_lnfinal,
                                               OptionRoleView roles,
                                               int a1_mode,
                                               int B, int T, int d, int k_max) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B * k_max * d
    if (idx >= B * k_max * d) return;
    int i = idx % d;
    int bk = idx / d;
    int k = bk % k_max;
    int b = bk / k_max;
    if (!pool_ok[b] || k >= ks[b]) return;
    const int32_t* info = &pool_info[(b * k_max + k) * 3];
    int start = info[0], end = info[1], count = info[2];
    if (count <= 0) return;
    float g = (dmu[b * k_max + k] * w_mu[i] + draw[b * k_max + k] * w_tau[i])
              / (float)count;
    const uint16_t* tok = &tokens[b * T];
    for (int t = start; t < end; t++) {
        // A1 mode scatters to every span token (matching the forward pool);
        // canonical mode scatters to numeric-mask tokens only.
        if (a1_mode || option_role_numeric_token(roles, (int)tok[t]))
            d_lnfinal[(b * T + t) * d + i] += g;
    }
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

// Fix4 register-blocked backward A: dA[m,k] = dC[m,n] @ B[k,n]^T (reduction over n).
// Same order contract as matmul_backward_a_kernel: for output dA[grow,gcol]
// (grow over m, gcol over k), the product sequence is
//   for t (n-tiles asc): for kk in 0..15 (unbounded):
//     acc += guard(dC[grow*n + t*TK+kk]) * guard(B[gcol*n + t*TK+kk])
// with guards (grow<m && t*TK+kk<n) and (gcol<k && t*TK+kk<n) — identical to
// the incumbent's (row<m && dc_col<n) / (b_row<k && b_col<n). Guarded assign store.
__global__ void matmul_backward_a_kernel_rb(const float* dC, const float* B, float* dA,
                                             int m, int k, int n) {
    __shared__ float dCs[RB_BM][RB_TK];  // [64][16]: [output_row(m)][reduction(n)]
    __shared__ float Bs[RB_BN][RB_TK];   // [64][16]: [output_col(k)][reduction(n)]
    const int by = blockIdx.y * RB_BM;   // output row base (m index)
    const int bx = blockIdx.x * RB_BN;   // output col base (k index)
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;
    const int tid = ty * RB_THREADS_X + tx;

    float acc[RB_RM][RB_RN];
#pragma unroll
    for (int r = 0; r < RB_RM; r++)
#pragma unroll
        for (int c = 0; c < RB_RN; c++)
            acc[r][c] = 0.0f;

    const int num_t = (n + RB_TK - 1) / RB_TK;
    for (int t = 0; t < num_t; t++) {
        for (int idx = tid; idx < RB_BM * RB_TK; idx += 256) {
            const int r = idx / RB_TK;
            const int kk = idx % RB_TK;
            const int grow = by + r;
            const int gcol = t * RB_TK + kk;
            dCs[r][kk] = (grow < m && gcol < n) ? dC[grow * n + gcol] : 0.0f;
        }
        for (int idx = tid; idx < RB_BN * RB_TK; idx += 256) {
            const int c = idx / RB_TK;
            const int kk = idx % RB_TK;
            const int grow = bx + c;
            const int gcol = t * RB_TK + kk;
            Bs[c][kk] = (grow < k && gcol < n) ? B[grow * n + gcol] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < RB_TK; kk++) {
            float a[RB_RM], b[RB_RN];
#pragma unroll
            for (int r = 0; r < RB_RM; r++)
                a[r] = dCs[ty * RB_RM + r][kk];
#pragma unroll
            for (int c = 0; c < RB_RN; c++)
                b[c] = Bs[tx * RB_RN + c][kk];
#pragma unroll
            for (int r = 0; r < RB_RM; r++)
#pragma unroll
                for (int c = 0; c < RB_RN; c++)
                    acc[r][c] += a[r] * b[c];
        }
        __syncthreads();
    }

    // Guarded assign store (grow<m && gcol<k).
#pragma unroll
    for (int r = 0; r < RB_RM; r++)
#pragma unroll
        for (int c = 0; c < RB_RN; c++) {
            const int grow = by + ty * RB_RM + r;
            const int gcol = bx + tx * RB_RN + c;
            if (grow < m && gcol < k)
                dA[grow * k + gcol] = acc[r][c];
        }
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

// Fix4 register-blocked backward B (accumulating): dB[k,n] += A[m,k]^T @ dC[m,n].
// Reduction over m. Same order contract as matmul_backward_b_accum_kernel: for
// output dB[grow,gcol] (grow over k, gcol over n), the product sequence is
//   for t (m-tiles asc): for kk in 0..15 (unbounded):
//     acc += guard(A[(t*TK+kk)*k + grow]) * guard(dC[(t*TK+kk)*n + gcol])
// with guards (t*TK+kk<m && grow<k) and (t*TK+kk<m && gcol<n) — identical to
// the incumbent's (a_row<m && a_col<k) / (dc_row<m && col<n).
// Store: sum from 0.0f, guarded += (subtotal pattern required for gradient
// accumulation across train_batch calls between zero_grad).
__global__ void matmul_backward_b_accum_kernel_rb(const float* A, const float* dC,
                                                   float* dB, int m, int k, int n) {
    __shared__ float As[RB_TK][RB_BM];   // [16][64]: [reduction(m)][output_row(k)]
    __shared__ float dCs[RB_TK][RB_BN];  // [16][64]: [reduction(m)][output_col(n)]
    const int by = blockIdx.y * RB_BM;   // output row base (k index)
    const int bx = blockIdx.x * RB_BN;   // output col base (n index)
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;
    const int tid = ty * RB_THREADS_X + tx;

    float acc[RB_RM][RB_RN];
#pragma unroll
    for (int r = 0; r < RB_RM; r++)
#pragma unroll
        for (int c = 0; c < RB_RN; c++)
            acc[r][c] = 0.0f;

    const int num_t = (m + RB_TK - 1) / RB_TK;
    for (int t = 0; t < num_t; t++) {
        for (int idx = tid; idx < RB_TK * RB_BM; idx += 256) {
            const int kk = idx / RB_BM;
            const int r = idx % RB_BM;
            const int grow = t * RB_TK + kk;
            const int gcol = by + r;
            As[kk][r] = (grow < m && gcol < k) ? A[grow * k + gcol] : 0.0f;
        }
        for (int idx = tid; idx < RB_TK * RB_BN; idx += 256) {
            const int kk = idx / RB_BN;
            const int c = idx % RB_BN;
            const int grow = t * RB_TK + kk;
            const int gcol = bx + c;
            dCs[kk][c] = (grow < m && gcol < n) ? dC[grow * n + gcol] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < RB_TK; kk++) {
            float a[RB_RM], b[RB_RN];
#pragma unroll
            for (int r = 0; r < RB_RM; r++)
                a[r] = As[kk][ty * RB_RM + r];
#pragma unroll
            for (int c = 0; c < RB_RN; c++)
                b[c] = dCs[kk][tx * RB_RN + c];
#pragma unroll
            for (int r = 0; r < RB_RM; r++)
#pragma unroll
                for (int c = 0; c < RB_RN; c++)
                    acc[r][c] += a[r] * b[c];
        }
        __syncthreads();
    }

    // Guarded += store (grow<k && gcol<n); sum started from 0.0f (subtotal pattern).
#pragma unroll
    for (int r = 0; r < RB_RM; r++)
#pragma unroll
        for (int c = 0; c < RB_RN; c++) {
            const int grow = by + ty * RB_RM + r;
            const int gcol = bx + tx * RB_RN + c;
            if (grow < k && gcol < n)
                dB[grow * n + gcol] += acc[r][c];
        }
}

// ---------------------------------------------------------------------------
// Optional BF16 tensor-core GEMMs. The original FP32 kernels above are kept
// byte-identical and remain the default. BF16 is used only for logical GEMM
// inputs; WMMA accumulators and all outputs remain FP32. Each warp owns one
// 16x16 output tile, eight warps form a block, and out-of-range loads are exact
// +0 through the same host-testable mapping/conversion helper.
// ---------------------------------------------------------------------------
#if M5_BF16_WMMA_AVAILABLE
static constexpr int BF16_WARPS_PER_BLOCK = 8;
static constexpr int BF16_ROWS_PER_BLOCK = BF16_WARPS_PER_BLOCK * TILE;
static_assert(sizeof(__nv_bfloat16) == sizeof(uint16_t),
              "BF16 bit cast requires 16-bit storage");

__device__ __forceinline__ __nv_bfloat16 bf16_from_bits(uint16_t bits) {
    const __nv_bfloat16_raw raw{bits};
    return __nv_bfloat16(raw);  // documented raw-bit constructor; no aliasing
}

template <Bf16GemmKind Kind>
__global__ void matmul_bf16_kernel(const float* A, const float* B, float* C,
                                   int m, int k, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // BF16 WMMA is sm_80+. CudaModel::init rejects this request before launch;
    // trap defensively if a bypassed caller ever launches the stub.
    __trap();
#else
    __shared__ __align__(16) __nv_bfloat16 As[BF16_WARPS_PER_BLOCK][TILE][TILE];
    __shared__ __align__(16) __nv_bfloat16 Bs[BF16_WARPS_PER_BLOCK][TILE][TILE];
    __shared__ __align__(16) float Cs[BF16_WARPS_PER_BLOCK][TILE][TILE];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row0 = (blockIdx.y * BF16_WARPS_PER_BLOCK + warp) * TILE;
    const int col0 = blockIdx.x * TILE;
    const int output_rows = Kind == Bf16GemmKind::BACKWARD_B ? k : m;
    const int output_cols = Kind == Bf16GemmKind::BACKWARD_A ? k : n;
    const int reduction_count = Kind == Bf16GemmKind::FORWARD ? k
                               : Kind == Bf16GemmKind::BACKWARD_A ? n : m;
    if (row0 >= output_rows) return;

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, TILE, TILE, TILE,
                           __nv_bfloat16, nvcuda::wmma::row_major> a_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, TILE, TILE, TILE,
                           __nv_bfloat16, nvcuda::wmma::row_major> b_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, TILE, TILE, TILE,
                           float> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0.0f);

    for (int red0 = 0; red0 < reduction_count; red0 += TILE) {
        // Logical A is [output_row, reduction] for all three operations;
        // BACKWARD_B's helper applies the required A transpose.
        for (int i = lane; i < TILE * TILE; i += 32) {
            const int r = i / TILE, c = i % TILE;
            const uint16_t bits = bf16_gemm_load_bits(
                Kind, A, B, m, k, n, row0 + r, col0, red0 + c, true);
            As[warp][r][c] = bf16_from_bits(bits);
        }
        // Logical B is [reduction, output_col]; BACKWARD_A's helper applies
        // the required B transpose.
        for (int i = lane; i < TILE * TILE; i += 32) {
            const int r = i / TILE, c = i % TILE;
            const uint16_t bits = bf16_gemm_load_bits(
                Kind, A, B, m, k, n, row0, col0 + c, red0 + r, false);
            Bs[warp][r][c] = bf16_from_bits(bits);
        }
        __syncwarp();
        nvcuda::wmma::load_matrix_sync(a_frag, &As[warp][0][0], TILE);
        nvcuda::wmma::load_matrix_sync(b_frag, &Bs[warp][0][0], TILE);
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();  // all lanes finish reading tiles before the next load
    }

    nvcuda::wmma::store_matrix_sync(&Cs[warp][0][0], c_frag, TILE,
                                    nvcuda::wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < TILE * TILE; i += 32) {
        const int r = i / TILE, c = i % TILE;
        const int row = row0 + r, col = col0 + c;
        if (row < output_rows && col < output_cols) {
            if (Kind == Bf16GemmKind::BACKWARD_B) {
                // One warp owns each output element: deterministic FP32 +=.
                C[static_cast<int64_t>(row) * output_cols + col] +=
                    Cs[warp][r][c];
            } else {
                C[static_cast<int64_t>(row) * output_cols + col] =
                    Cs[warp][r][c];
            }
        }
    }
#endif  // __CUDA_ARCH__ >= 800 or host pass
}
#endif  // M5_BF16_WMMA_AVAILABLE

// ---------------------------------------------------------------------------
// Optional FP16 tensor-core GEMMs (pod-t4-fp16): the native sm_75 (Colab T4)
// tensor-core route. Mirrors the BF16 kernels above exactly — same tiling,
// same host-testable logical-GEMM loader mapping (fp16_gemm_load_bits), same
// FP32 accumulators and FP32 outputs; only the input conversion differs
// (float32 -> float16 RNE). FP16 WMMA with an FP32 accumulator requires
// sm_75+; CudaModel::init rejects the request on older devices and the
// kernel traps defensively below sm_75. Default remains the byte-identical
// FP32 kernels; Newton-Schulz calls bypass these wrappers and stay FP32.
// ---------------------------------------------------------------------------
#if M5_FP16_WMMA_AVAILABLE
static constexpr int FP16_WARPS_PER_BLOCK = 8;
static constexpr int FP16_ROWS_PER_BLOCK = FP16_WARPS_PER_BLOCK * TILE;
static_assert(sizeof(__half) == sizeof(uint16_t),
              "FP16 bit cast requires 16-bit storage");

__device__ __forceinline__ __half fp16_from_bits(uint16_t bits) {
    const __half_raw raw{bits};
    return __half(raw);  // documented raw-bit constructor; no aliasing
}

template <Bf16GemmKind Kind>
__global__ void matmul_fp16_kernel(const float* A, const float* B, float* C,
                                   int m, int k, int n) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 750
    // FP16 WMMA with an FP32 accumulator is sm_75+. CudaModel::init rejects
    // this request before launch; trap defensively if a bypassed caller ever
    // launches the stub.
    __trap();
#else
    __shared__ __align__(16) __half As[FP16_WARPS_PER_BLOCK][TILE][TILE];
    __shared__ __align__(16) __half Bs[FP16_WARPS_PER_BLOCK][TILE][TILE];
    __shared__ __align__(16) float Cs[FP16_WARPS_PER_BLOCK][TILE][TILE];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row0 = (blockIdx.y * FP16_WARPS_PER_BLOCK + warp) * TILE;
    const int col0 = blockIdx.x * TILE;
    const int output_rows = Kind == Bf16GemmKind::BACKWARD_B ? k : m;
    const int output_cols = Kind == Bf16GemmKind::BACKWARD_A ? k : n;
    const int reduction_count = Kind == Bf16GemmKind::FORWARD ? k
                               : Kind == Bf16GemmKind::BACKWARD_A ? n : m;
    if (row0 >= output_rows) return;

    nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, TILE, TILE, TILE,
                           __half, nvcuda::wmma::row_major> a_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, TILE, TILE, TILE,
                           __half, nvcuda::wmma::row_major> b_frag;
    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, TILE, TILE, TILE,
                           float> c_frag;
    nvcuda::wmma::fill_fragment(c_frag, 0.0f);

    for (int red0 = 0; red0 < reduction_count; red0 += TILE) {
        // Logical A is [output_row, reduction] for all three operations;
        // BACKWARD_B's helper applies the required A transpose.
        for (int i = lane; i < TILE * TILE; i += 32) {
            const int r = i / TILE, c = i % TILE;
            const uint16_t bits = fp16_gemm_load_bits(
                Kind, A, B, m, k, n, row0 + r, col0, red0 + c, true);
            As[warp][r][c] = fp16_from_bits(bits);
        }
        // Logical B is [reduction, output_col]; BACKWARD_A's helper applies
        // the required B transpose.
        for (int i = lane; i < TILE * TILE; i += 32) {
            const int r = i / TILE, c = i % TILE;
            const uint16_t bits = fp16_gemm_load_bits(
                Kind, A, B, m, k, n, row0, col0 + c, red0 + r, false);
            Bs[warp][r][c] = fp16_from_bits(bits);
        }
        __syncwarp();
        nvcuda::wmma::load_matrix_sync(a_frag, &As[warp][0][0], TILE);
        nvcuda::wmma::load_matrix_sync(b_frag, &Bs[warp][0][0], TILE);
        nvcuda::wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        __syncwarp();  // all lanes finish reading tiles before the next load
    }

    nvcuda::wmma::store_matrix_sync(&Cs[warp][0][0], c_frag, TILE,
                                    nvcuda::wmma::mem_row_major);
    __syncwarp();
    for (int i = lane; i < TILE * TILE; i += 32) {
        const int r = i / TILE, c = i % TILE;
        const int row = row0 + r, col = col0 + c;
        if (row < output_rows && col < output_cols) {
            if (Kind == Bf16GemmKind::BACKWARD_B) {
                // One warp owns each output element: deterministic FP32 +=.
                C[static_cast<int64_t>(row) * output_cols + col] +=
                    Cs[warp][r][c];
            } else {
                C[static_cast<int64_t>(row) * output_cols + col] =
                    Cs[warp][r][c];
            }
        }
    }
#endif  // __CUDA_ARCH__ >= 750 or host pass
}
#endif  // M5_FP16_WMMA_AVAILABLE

// Selection wrappers preserve the exact original FP32 kernel/grid/block when
// gemm_dtype == FP32 (the default). Newton-Schulz calls bypass these wrappers
// and stay FP32. The dtype is read from the live config at each call site, so
// runtime A/B arms can toggle it without re-init (same pattern as the v1
// speed flags).
inline void launch_matmul_forward(const float* A, const float* B, float* C,
                                  int m, int k, int n, dim3 grid, dim3 block,
                                  ComputeDtype gemm_dtype, bool use_rb = false) {
    if (gemm_dtype == ComputeDtype::BF16) {
#if M5_BF16_WMMA_AVAILABLE
        dim3 bf16_grid((n + TILE - 1) / TILE,
                       (m + BF16_ROWS_PER_BLOCK - 1) / BF16_ROWS_PER_BLOCK);
        dim3 bf16_block(BF16_WARPS_PER_BLOCK * 32);
        matmul_bf16_kernel<Bf16GemmKind::FORWARD><<<bf16_grid, bf16_block>>>(
            A, B, C, m, k, n);
#else
        std::fprintf(stderr, "BF16 WMMA is unavailable in this build\n");
        std::exit(1);
#endif
    } else if (gemm_dtype == ComputeDtype::FP16) {
#if M5_FP16_WMMA_AVAILABLE
        dim3 fp16_grid((n + TILE - 1) / TILE,
                       (m + FP16_ROWS_PER_BLOCK - 1) / FP16_ROWS_PER_BLOCK);
        dim3 fp16_block(FP16_WARPS_PER_BLOCK * 32);
        matmul_fp16_kernel<Bf16GemmKind::FORWARD><<<fp16_grid, fp16_block>>>(
            A, B, C, m, k, n);
#else
        std::fprintf(stderr, "FP16 WMMA is unavailable in this build\n");
        std::exit(1);
#endif
    } else if (gemm_dtype == ComputeDtype::FP32) {
        if (use_rb) {
            dim3 rb_grid((n + RB_BN - 1) / RB_BN, (m + RB_BM - 1) / RB_BM);
            dim3 rb_block(RB_THREADS_X, RB_THREADS_Y);
            matmul_kernel_rb<<<rb_grid, rb_block>>>(A, B, C, m, k, n);
        } else {
            matmul_kernel<<<grid, block>>>(A, B, C, m, k, n);
        }
    } else {
        std::fprintf(stderr, "invalid compute dtype in launch_matmul_forward\n");
        std::exit(1);
    }
}

inline void launch_matmul_backward_a(const float* dC, const float* B, float* dA,
                                     int m, int k, int n, dim3 grid, dim3 block,
                                     ComputeDtype gemm_dtype, bool use_rb = false) {
    if (gemm_dtype == ComputeDtype::BF16) {
#if M5_BF16_WMMA_AVAILABLE
        dim3 bf16_grid((k + TILE - 1) / TILE,
                       (m + BF16_ROWS_PER_BLOCK - 1) / BF16_ROWS_PER_BLOCK);
        dim3 bf16_block(BF16_WARPS_PER_BLOCK * 32);
        matmul_bf16_kernel<Bf16GemmKind::BACKWARD_A><<<bf16_grid, bf16_block>>>(
            dC, B, dA, m, k, n);
#else
        std::fprintf(stderr, "BF16 WMMA is unavailable in this build\n");
        std::exit(1);
#endif
    } else if (gemm_dtype == ComputeDtype::FP16) {
#if M5_FP16_WMMA_AVAILABLE
        dim3 fp16_grid((k + TILE - 1) / TILE,
                       (m + FP16_ROWS_PER_BLOCK - 1) / FP16_ROWS_PER_BLOCK);
        dim3 fp16_block(FP16_WARPS_PER_BLOCK * 32);
        matmul_fp16_kernel<Bf16GemmKind::BACKWARD_A><<<fp16_grid, fp16_block>>>(
            dC, B, dA, m, k, n);
#else
        std::fprintf(stderr, "FP16 WMMA is unavailable in this build\n");
        std::exit(1);
#endif
    } else if (gemm_dtype == ComputeDtype::FP32) {
        if (use_rb) {
            dim3 rb_grid((k + RB_BN - 1) / RB_BN, (m + RB_BM - 1) / RB_BM);
            dim3 rb_block(RB_THREADS_X, RB_THREADS_Y);
            matmul_backward_a_kernel_rb<<<rb_grid, rb_block>>>(dC, B, dA, m, k, n);
        } else {
            matmul_backward_a_kernel<<<grid, block>>>(dC, B, dA, m, k, n);
        }
    } else {
        std::fprintf(stderr, "invalid compute dtype in launch_matmul_backward_a\n");
        std::exit(1);
    }
}

inline void launch_matmul_backward_b(const float* A, const float* dC, float* dB,
                                     int m, int k, int n, dim3 grid, dim3 block,
                                     ComputeDtype gemm_dtype, bool use_rb = false) {
    if (gemm_dtype == ComputeDtype::BF16) {
#if M5_BF16_WMMA_AVAILABLE
        dim3 bf16_grid((n + TILE - 1) / TILE,
                       (k + BF16_ROWS_PER_BLOCK - 1) / BF16_ROWS_PER_BLOCK);
        dim3 bf16_block(BF16_WARPS_PER_BLOCK * 32);
        matmul_bf16_kernel<Bf16GemmKind::BACKWARD_B><<<bf16_grid, bf16_block>>>(
            A, dC, dB, m, k, n);
#else
        std::fprintf(stderr, "BF16 WMMA is unavailable in this build\n");
        std::exit(1);
#endif
    } else if (gemm_dtype == ComputeDtype::FP16) {
#if M5_FP16_WMMA_AVAILABLE
        dim3 fp16_grid((n + TILE - 1) / TILE,
                       (k + FP16_ROWS_PER_BLOCK - 1) / FP16_ROWS_PER_BLOCK);
        dim3 fp16_block(FP16_WARPS_PER_BLOCK * 32);
        matmul_fp16_kernel<Bf16GemmKind::BACKWARD_B><<<fp16_grid, fp16_block>>>(
            A, dC, dB, m, k, n);
#else
        std::fprintf(stderr, "FP16 WMMA is unavailable in this build\n");
        std::exit(1);
#endif
    } else if (gemm_dtype == ComputeDtype::FP32) {
        if (use_rb) {
            dim3 rb_grid((n + RB_BN - 1) / RB_BN, (k + RB_BM - 1) / RB_BM);
            dim3 rb_block(RB_THREADS_X, RB_THREADS_Y);
            matmul_backward_b_accum_kernel_rb<<<rb_grid, rb_block>>>(A, dC, dB, m, k, n);
        } else {
            matmul_backward_b_accum_kernel<<<grid, block>>>(A, dC, dB, m, k, n);
        }
    } else {
        std::fprintf(stderr, "invalid compute dtype in launch_matmul_backward_b\n");
        std::exit(1);
    }
}

// SiLU backward: dx[i] = dy[i] * silu'(x[i])
__global__ void silu_backward_kernel(const float* x, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 1.0f / (1.0f + expf(-x[i]));
    dx[i] = dy[i] * s * (1.0f + x[i] * (1.0f - s));
}

// Attention probs gradient: d_probs[bh,t1,t2] = sum_{i=0}^{dh-1}
// d_attn_out[b,t1,h,i] * v[b,t2,h,i].
//
// P7: tiled shared-memory version. The original one-thread-per-(bh,t1,t2)
// layout varies t2 fastest across lanes, so the v load strides d floats
// between adjacent lanes: 32 separate 32-byte sectors per warp instruction
// for 128 bytes of useful data (about 4.4 GB of sector traffic per call at
// B=16, T=256, H=4, dh=32). This version computes 16x16 (t1,t2) output
// tiles per block, loading both input tiles through shared memory with
// fully coalesced global reads. Shared rows are padded to dh+1 floats so
// the per-thread dot-product reads stay bank-conflict free. Each thread
// still accumulates its own dot product over i = 0..dh-1 in the original
// order with the original expression shape, so results are bit-identical.
// block: (16, 16). grid: (ceil(T/16), ceil(T/16), B*H).
// Dynamic shared memory: 2 * 16 * (dh+1) floats.
__global__ void attn_dprobs_kernel(const float* d_attn_out, const float* v,
                                   float* d_probs, int B, int T, int H, int dh) {
    extern __shared__ float smem[];
    const int stride = dh + 1;   // padded to avoid bank conflicts
    float* dA_s = smem;           // [16][stride] d_attn_out tile, rows are t1
    float* v_s = smem + 16 * stride;  // [16][stride] v tile, rows are t2
    int t1_base = blockIdx.y * 16;
    int t2_base = blockIdx.x * 16;
    int bh = blockIdx.z;
    int b = bh / H;
    int h = bh % H;
    int d = H * dh;
    int r = threadIdx.y;  // t1 offset within tile
    int c = threadIdx.x;  // t2 offset within tile

    // Cooperative coalesced load of both tiles (adjacent threads read
    // adjacent i within a row).
    int tid = threadIdx.y * blockDim.x + threadIdx.x;
    int tile_elems = 16 * dh;
    for (int idx = tid; idx < tile_elems; idx += 256) {
        int rr = idx / dh;
        int ii = idx % dh;
        dA_s[rr * stride + ii] = (t1_base + rr < T)
            ? d_attn_out[(b * T + t1_base + rr) * d + h * dh + ii] : 0.0f;
        v_s[rr * stride + ii] = (t2_base + rr < T)
            ? v[(b * T + t2_base + rr) * d + h * dh + ii] : 0.0f;
    }
    __syncthreads();

    int t1 = t1_base + r;
    int t2 = t2_base + c;
    if (t1 >= T || t2 >= T) return;
    float acc = 0.0f;
    for (int i = 0; i < dh; i++) {
        acc += dA_s[r * stride + i] * v_s[c * stride + i];
    }
    d_probs[bh * T * T + t1 * T + t2] = acc;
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

// Attention backward, d_v: thread per flat element (pos = b*T+t2, i):
// d_v[pos,i] = sum_{t1} probs[bh,t1,t2] * d_attn_out[b,t1,i]. Fixed order
// over t1; single writer per element. probs=0 at invalid pairs.
__global__ void attn_dv_kernel(const float* probs, const float* d_attn_out,
                               float* d_v, int B, int T, int H, int dh) {
    int d = H * dh;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B*T*d
    if (idx >= B * T * d) return;
    int pos = idx / d;
    int i = idx % d;
    int b = pos / T;
    int t2 = pos % T;
    int h = i / dh;
    int bh = b * H + h;
    float acc = 0.0f;
    for (int t1 = 0; t1 < T; t1++) {
        acc += probs[bh * T * T + t1 * T + t2] * d_attn_out[(b * T + t1) * d + i];
    }
    d_v[idx] = acc;
}

// Attention backward, d_k: thread per flat element (pos = b*T+t2, i):
// d_k[pos,i] = sum_{t1} d_scores[bh,t1,t2] * q[b,t1,i] * scale.
__global__ void attn_dk_kernel(const float* d_scores, const float* q,
                               float* d_k, int B, int T, int H, int dh, float scale) {
    int d = H * dh;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B*T*d
    if (idx >= B * T * d) return;
    int pos = idx / d;
    int i = idx % d;
    int b = pos / T;
    int t2 = pos % T;
    int h = i / dh;
    int bh = b * H + h;
    float acc = 0.0f;
    for (int t1 = 0; t1 < T; t1++) {
        acc += d_scores[bh * T * T + t1 * T + t2] * q[(b * T + t1) * d + i];
    }
    d_k[idx] = acc * scale;
}

// Attention backward, d_q: thread per flat element (pos = b*T+t1, i):
// d_q[pos,i] = sum_{t2} d_scores[bh,t1,t2] * k[b,t2,i] * scale.
__global__ void attn_dq_kernel(const float* d_scores, const float* k,
                               float* d_q, int B, int T, int H, int dh, float scale) {
    int d = H * dh;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B*T*d
    if (idx >= B * T * d) return;
    int pos = idx / d;
    int i = idx % d;
    int b = pos / T;
    int t1 = pos % T;
    int h = i / dh;
    int bh = b * H + h;
    float acc = 0.0f;
    for (int t2 = 0; t2 < T; t2++) {
        acc += d_scores[bh * T * T + t1 * T + t2] * k[(b * T + t2) * d + i];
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

// Fix4 register-blocked gram: A[r,r] = W[r,c] @ W[r,c]^T (reduction over c).
// Same order contract as ns_gram_kernel: for output A[gi,gj], the product
// sequence is
//   for t (c-tiles asc): for kk in 0..15 (unbounded):
//     acc += guard(W[gi*c + t*TK+kk]) * guard(W[gj*c + t*TK+kk])
// with guards (gi<r && t*TK+kk<c) and (gj<r && t*TK+kk<c) — identical to the
// incumbent's (i<r && kk<c) / (j<r && kk2<c). Guarded assign store.
__global__ void ns_gram_kernel_rb(const float* W, float* A, int r, int c) {
    __shared__ float SA[RB_BM][RB_TK];  // [64][16]: [output_row(i)][reduction(c)]
    __shared__ float SB[RB_BN][RB_TK];  // [64][16]: [output_col(j)][reduction(c)]
    const int by = blockIdx.y * RB_BM;  // output row base (i index)
    const int bx = blockIdx.x * RB_BN;  // output col base (j index)
    const int ty = threadIdx.y;
    const int tx = threadIdx.x;
    const int tid = ty * RB_THREADS_X + tx;

    float acc[RB_RM][RB_RN];
#pragma unroll
    for (int rr = 0; rr < RB_RM; rr++)
#pragma unroll
        for (int cc = 0; cc < RB_RN; cc++)
            acc[rr][cc] = 0.0f;

    const int num_t = (c + RB_TK - 1) / RB_TK;
    for (int t = 0; t < num_t; t++) {
        for (int idx = tid; idx < RB_BM * RB_TK; idx += 256) {
            const int rr = idx / RB_TK;
            const int kk = idx % RB_TK;
            const int gi = by + rr;
            const int gk = t * RB_TK + kk;
            SA[rr][kk] = (gi < r && gk < c) ? W[gi * c + gk] : 0.0f;
        }
        for (int idx = tid; idx < RB_BN * RB_TK; idx += 256) {
            const int cc = idx / RB_TK;
            const int kk = idx % RB_TK;
            const int gj = bx + cc;
            const int gk = t * RB_TK + kk;
            SB[cc][kk] = (gj < r && gk < c) ? W[gj * c + gk] : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < RB_TK; kk++) {
            float a[RB_RM], b[RB_RN];
#pragma unroll
            for (int rr = 0; rr < RB_RM; rr++)
                a[rr] = SA[ty * RB_RM + rr][kk];
#pragma unroll
            for (int cc = 0; cc < RB_RN; cc++)
                b[cc] = SB[tx * RB_RN + cc][kk];
#pragma unroll
            for (int rr = 0; rr < RB_RM; rr++)
#pragma unroll
                for (int cc = 0; cc < RB_RN; cc++)
                    acc[rr][cc] += a[rr] * b[cc];
        }
        __syncthreads();
    }

    // Guarded assign store (gi<r && gj<r).
#pragma unroll
    for (int rr = 0; rr < RB_RM; rr++)
#pragma unroll
        for (int cc = 0; cc < RB_RN; cc++) {
            const int gi = by + ty * RB_RM + rr;
            const int gj = bx + tx * RB_RN + cc;
            if (gi < r && gj < r)
                A[gi * r + gj] = acc[rr][cc];
        }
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
// Option A auxiliary LM head device path (pod-nl1-lm-device; lead Stage-1
// ruling 2026-12-27; lm_mode=1 only). All per-row arithmetic calls the
// host-proven src/lm_head.h primitives (logit_one / log_sum_exp /
// cross_entropy / label_valid) so the device reproduces the exact math
// proven in tools/lm_entry_cpu_test.cpp against the double-precision
// reference and finite differences. All reductions are deterministic
// fixed-order (NO atomicAdd anywhere in this path).
//
// Logits memory strategy (lead assignment: chosen now, not deferred to a
// probe): BOUNDED CHUNK SCRATCH. Predicted positions are processed in
// chunks of kLmChunkPos by SEQUENTIAL stream-ordered kernel launches in
// ascending position order; each chunk materializes its full-V logit rows
// only in the fixed [kLmChunkPos, V] scratch buffer d_lm_rows_, whose
// capacity is checked at allocation (validate_capacity fails closed on
// overflow). No [P, V] batch-wide materialization exists, so memory is
// independent of the batch size.
//
// Reduction orders (predeclared for the later device probe; host
// simulations live in lm_head::host_sim and are pinned in
// tools/lm_device_cpu_test.cpp):
//   - per-logit dot product: i ascending in float (lm_head::logit_one)
//   - per-position lse/CE: serial over v ascending (lm_head::log_sum_exp)
//   - batch loss sum: 256-thread block, thread-strided ascending partials
//     + pairwise tree (lm_loss_reduce_kernel; host_sim::tree_reduce_sum_256)
//   - dW_lm element: positions ascending (chunk-sequential launches
//     preserve global ascending order; host_sim::dw_element_accum_sim)
//   - dH element: v ascending (host_sim::dh_element_accum_sim)
//   - gradient scaling: g_v is scaled by float inv_m = 1/M at formation
//     (the host reference scales the accumulated double sum once; the
//     difference is inside the predeclared probe tolerance)
// ---------------------------------------------------------------------------

// Predicted positions per chunk launch and threads per LM block.
static constexpr int kLmChunkPos = 32;
static constexpr int kLmBlock = 256;
// pod-throughput v1 Fix 1 (opt-in config.lm_head_tiled=1): tiled LM head chunk.
// Multiple of TILE=16 so full chunks have no partial reduction tiles; scratch
// [kLmTiledChunkPos, V] stays under kLmMaxScratchBytes (checked in
// validate_capacity). 256 positions/chunk vs the incumbent 32 also cuts the
// sequential launch count ~8x at P~4095.
static constexpr int kLmTiledChunkPos = 256;
// Fail-closed byte cap for the bounded LM chunk scratch [kLmChunkPos, V].
static constexpr size_t kLmMaxScratchBytes = (size_t)256 * 1024 * 1024;

// Forward chunk: one block per predicted position in the chunk. Phase 1
// computes the full-V logits row into the chunk scratch slot (block-parallel
// over v; each element via lm_head::logit_one, i ascending — the exact
// logits_row arithmetic). Phase 2 (thread 0) computes lse and CE with the
// serial host-proven primitives and writes the per-position values. The
// label is re-validated on device (defense in depth; the host pre-validates
// in lm_data::build_lm_positions); a violation sets *err and the host fails
// closed after synchronize.
__global__ void lm_forward_chunk_kernel(const float* lnfinal,
                                        const uint16_t* tokens,
                                        const int32_t* positions, int P,
                                        int gi_base, const float* W,
                                        int d, int V, int pad_id, int unk_id,
                                        float* rows, float* lse_out,
                                        float* ce_out, int32_t* err) {
    const int gi = gi_base + blockIdx.x;
    if (gi >= P) return;
    const int pos = positions[gi];
    const int label = (int)tokens[pos + 1];
    if (!lm_head::label_valid(label, V, pad_id, unk_id)) {
        if (threadIdx.x == 0) *err = 1;
        return;
    }
    const float* h = lnfinal + (size_t)pos * d;
    float* row = rows + (size_t)blockIdx.x * V;
    for (int v = threadIdx.x; v < V; v += blockDim.x)
        row[v] = lm_head::logit_one(h, W, d, V, v);
    __syncthreads();
    if (threadIdx.x == 0) {
        const float lse = lm_head::log_sum_exp(row, V);
        lse_out[gi] = lse;
        // Bit-identical to lm_head::cross_entropy(row, V, label):
        // cross_entropy is log_sum_exp(row, V) - row[label] and
        // log_sum_exp is deterministic for a fixed row.
        ce_out[gi] = lse - row[label];
    }
}

// Batch loss reduce: single 256-thread block over the P per-position CE
// values; thread-strided ascending partial sums + pairwise tree (the
// incumbent rmsnorm reduce pattern). Writes the batch loss SUM to out[0];
// the host divides by the predicted count M (token-weighted; never a mean
// of per-batch means). No atomicAdd.
__global__ void lm_loss_reduce_kernel(const float* ce, int P, float* out) {
    __shared__ float s[kLmBlock];
    float acc = 0.0f;
    for (int i = threadIdx.x; i < P; i += blockDim.x) acc += ce[i];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) s[threadIdx.x] += s[threadIdx.x + stride];
        __syncthreads();
    }
    if (threadIdx.x == 0) out[0] = s[0];
}

// Backward chunk (gradients wrt logits + hidden): one block per predicted
// position in the chunk. Recomputes the logits row with the same primitives
// and order as the forward (same values), forms the scaled softmax gradient
//   g_v = (expf(logits_v - lse) - (v == label)) * inv_m
// in place in the chunk scratch slot (each element read-then-written by the
// same thread), then computes the hidden gradient
//   dH[i] = sum_v g_v * W[i*V + v]   (v ascending per i)
// and ASSIGNS it into d_g_lnfinal_ at the position. Positions are unique
// flat indices, so every element has exactly one writer; the caller zeroes
// d_g_lnfinal_ first, and the LM hidden gradient is in place BEFORE the
// final RMSNorm backward consumes it (backward_trunk). The decision-head
// backward does not run in LM mode, so there is no assign/accumulate
// conflict at any position.
__global__ void lm_backward_chunk_kernel(const float* lnfinal,
                                         const uint16_t* tokens,
                                         const int32_t* positions, int P,
                                         int gi_base, const float* W,
                                         const float* lse_in,
                                         int d, int V, int pad_id, int unk_id,
                                         float inv_m, float* rows,
                                         float* d_g_lnfinal, int32_t* err) {
    const int gi = gi_base + blockIdx.x;
    if (gi >= P) return;
    const int pos = positions[gi];
    const int label = (int)tokens[pos + 1];
    if (!lm_head::label_valid(label, V, pad_id, unk_id)) {
        if (threadIdx.x == 0) *err = 1;
        return;
    }
    const float* h = lnfinal + (size_t)pos * d;
    float* row = rows + (size_t)blockIdx.x * V;
    for (int v = threadIdx.x; v < V; v += blockDim.x)
        row[v] = lm_head::logit_one(h, W, d, V, v);
    __syncthreads();
    const float lse = lse_in[gi];
    for (int v = threadIdx.x; v < V; v += blockDim.x)
        row[v] = (expf(row[v] - lse) - (v == label ? 1.0f : 0.0f)) * inv_m;
    __syncthreads();
    float* dh = d_g_lnfinal + (size_t)pos * d;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0.0f;
        for (int v = 0; v < V; v++) acc += row[v] * W[(size_t)i * V + v];
        dh[i] = acc;
    }
}

// dW_lm chunk: one thread per (i, v) element of the [d, V] tail (single
// writer per element per launch — the head_backward_dw_kernel pattern).
// Accumulates the chunk's positions in ascending order into the running
// element value; chunks are separate stream-ordered launches in ascending
// order, so the cross-chunk read-modify-write accumulation is deterministic
// fixed-order (no atomicAdd). g rows are read from the chunk scratch written
// by lm_backward_chunk_kernel for the SAME chunk (stream order guarantees
// visibility and that the next chunk's backward cannot overwrite the scratch
// before this kernel reads it). Hidden rows are read from lnfinal, which the
// LM backward never writes (lifetime: lnfinal is produced by the forward
// final RMSNorm and consumed here before backward_trunk runs; backward_trunk
// never writes lnfinal).
__global__ void lm_dw_chunk_kernel(const float* lnfinal,
                                   const int32_t* positions, int P,
                                   int gi_base, int chunk_len,
                                   const float* rows, float* dW,
                                   int d, int V) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over d * V
    if (idx >= d * V) return;
    const int i = idx / V;
    const int v = idx % V;
    float acc = dW[idx];  // prior chunks / zero_grad state (stream-ordered)
    for (int c = 0; c < chunk_len; c++) {
        const int gi = gi_base + c;
        if (gi >= P) break;
        const int pos = positions[gi];
        acc += rows[(size_t)c * V + v] * lnfinal[(size_t)pos * d + i];
    }
    dW[idx] = acc;
}

// ---------------------------------------------------------------------------
// pod-throughput v1 Fix 1 (opt-in config.lm_head_tiled=1, lm_mode=1 only):
// tiled LM head. Replaces the per-position chunk kernels (which re-read the
// entire [d, V] head W per predicted position) with gather + tiled matmuls that
// reuse W across a whole chunk of positions.
//
// Bit-identity contract vs the incumbent kernels, proven by host simulation
// (tools/pod_throughput_cpu_test.cpp; evidence private/pod-throughput-evidence/):
//  - logits: matmul_kernel keeps the per-element i-ascending accumulation of
//    lm_head::logit_one (reduction tiles ascend, within-tile index ascends;
//    k=d_model is a multiple of TILE so no partial reduction tile exists) with
//    the same operands h[i] * W[i*V+v] => same order => bit-identical (modulo
//    the build's FMA-contraction flags, the same caveat lm_head.h predeclares
//    for the incumbent kernels themselves).
//  - lse/CE (lm_row_stats_kernel): max via fmaxf tree — order-independent and
//    NaN-skipping exactly like the incumbent serial chain, with the
//    incumbent's mx=logits[0] start semantics replicated explicitly (a NaN at
//    v=0 propagates); per-element expf (deterministic); the sum kept SERIAL in
//    ascending v over shared-memory tiles (same values, same order) =>
//    bit-identical. The expf values overwrite the logits row in place; nothing
//    reads d_lm_rows_ between the forward chunks and the backward recompute
//    (audited: loss reduce reads d_lm_ce_, epilogue reads d_lm_out_/d_lm_err_).
//  - g (lm_g_form_kernel): the identical expression as the incumbent, parallel
//    over v exactly as the incumbent.
//  - dH (lm_dh_matmul_kernel): bounded-inner-loop copy of
//    matmul_backward_a_kernel; v-ascending with operands row[v] * W[i*V+v] in
//    the same order; the bound skips out-of-range tile slots so the iteration
//    count is identical to the incumbent serial loop under every rounding mode
//    (defense in depth: an unbounded tile adds +0.0f per out-of-range slot,
//    which cannot flip a running sum that started at +0.0 in round-to-nearest
//    but is kept exact regardless).
//  - dW (lm_dw_matmul_kernel): bounded-inner-loop copy of
//    matmul_backward_b_accum_kernel whose accumulation STARTS from the running
//    dW element and assigns back (NOT a per-chunk subtotal — fp addition is
//    not associative); c-ascending within the chunk and chunks remain separate
//    stream-ordered launches in ascending base => global position-ascending,
//    exactly the incumbent lm_dw_chunk_kernel order; operands gathered * rows
//    (h * g) vs the incumbent's rows * lnfinal (g * h) — IEEE multiply and
//    fma are commutative in the multiplicands => bit-identical.
//  - dH scatter (lm_scatter_dh_kernel): ASSIGN into the zeroed d_g_lnfinal_
//    at unique predicted positions, same as the incumbent.
// ---------------------------------------------------------------------------

// Gather one chunk of predicted-position hidden rows into a contiguous
// [chunk_len, d] buffer (pure copy; values bit-identical).
__global__ void lm_gather_rows_kernel(const float* lnfinal,
                                      const int32_t* positions, int P,
                                      int gi_base, int chunk_len,
                                      float* gathered, int d) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chunk_len * d) return;
    const int c = idx / d;
    const int i = idx - c * d;
    const int gi = gi_base + c;
    if (gi >= P) return;
    const int pos = positions[gi];
    gathered[idx] = lnfinal[(size_t)pos * d + i];
}

// Per-position lse/CE over a chunk row of the logits scratch. One 256-thread
// block per position; replicates lm_head::log_sum_exp + cross_entropy
// bit-identically (see contract above) and re-validates the label on device
// (defense in depth; sets *err and skips writes — the host epilogue fails
// closed on the flag), exactly like the incumbent lm_forward_chunk_kernel.
__global__ void lm_row_stats_kernel(float* rows, const uint16_t* tokens,
                                    const int32_t* positions, int P, int gi_base,
                                    int chunk_len, int V, int pad_id, int unk_id,
                                    float* lse_out, float* ce_out, int32_t* err) {
    const int c = blockIdx.x;
    if (c >= chunk_len) return;
    const int gi = gi_base + c;
    if (gi >= P) return;
    const int pos = positions[gi];
    const int label = (int)tokens[pos + 1];
    if (!lm_head::label_valid(label, V, pad_id, unk_id)) {
        if (threadIdx.x == 0) *err = 1;
        return;
    }
    float* row = rows + (size_t)c * V;
    __shared__ float s_tile[1024];
    __shared__ float s_reduce[256];
    __shared__ float s_mx;
    __shared__ float s_label_logit;
    // Pass 1: max. Incumbent log_sum_exp starts mx = logits[0] and applies
    // `if (logits[v] > mx) mx = logits[v]`; for non-NaN inputs this equals an
    // fmaxf reduction (order-independent), NaN entries at v>0 are skipped by
    // both, and a NaN at v=0 keeps mx NaN in the incumbent — replicated here.
    float m = -INFINITY;
    for (int t0 = 0; t0 < V; t0 += 1024) {
        const int tl = min(1024, V - t0);
        for (int v = threadIdx.x; v < tl; v += blockDim.x) s_tile[v] = row[t0 + v];
        __syncthreads();
        for (int v = threadIdx.x; v < tl; v += blockDim.x) m = fmaxf(m, s_tile[v]);
        __syncthreads();
    }
    s_reduce[threadIdx.x] = m;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            s_reduce[threadIdx.x] = fmaxf(s_reduce[threadIdx.x],
                                          s_reduce[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float mx = s_reduce[0];
        if (isnan(row[0])) mx = row[0];  // incumbent: mx starts at logits[0]
        s_mx = mx;
        s_label_logit = row[label];      // capture before the in-place overwrite
    }
    __syncthreads();
    const float mx = s_mx;
    // Pass 2: per-element expf in place (deterministic per element; same
    // expression as the incumbent's expf(logits[v] - mx)).
    for (int v = threadIdx.x; v < V; v += blockDim.x) row[v] = expf(row[v] - mx);
    __syncthreads();
    // Pass 3: SERIAL ascending sum over shared-memory tiles (same values, same
    // order as the incumbent's serial sum => bit-identical).
    float sum = 0.0f;
    for (int t0 = 0; t0 < V; t0 += 1024) {
        const int tl = min(1024, V - t0);
        for (int v = threadIdx.x; v < tl; v += blockDim.x) s_tile[v] = row[t0 + v];
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int v = 0; v < tl; v++) sum += s_tile[v];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float lse = mx + logf(sum);
        lse_out[gi] = lse;
        ce_out[gi] = lse - s_label_logit;
    }
}

// Scaled softmax gradient g in place in the chunk scratch. The expression is
// identical to the incumbent lm_backward_chunk_kernel (parallel over v, same
// per-element arithmetic); label re-validated on device with the same
// fail-closed err flag.
__global__ void lm_g_form_kernel(float* rows, const uint16_t* tokens,
                                 const int32_t* positions, int P, int gi_base,
                                 int chunk_len, const float* lse_in, int V,
                                 int pad_id, int unk_id, float inv_m,
                                 int32_t* err) {
    const int c = blockIdx.x;
    if (c >= chunk_len) return;
    const int gi = gi_base + c;
    if (gi >= P) return;
    const int pos = positions[gi];
    const int label = (int)tokens[pos + 1];
    if (!lm_head::label_valid(label, V, pad_id, unk_id)) {
        if (threadIdx.x == 0) *err = 1;
        return;
    }
    float* row = rows + (size_t)c * V;
    const float lse = lse_in[gi];
    for (int v = threadIdx.x; v < V; v += blockDim.x)
        row[v] = (expf(row[v] - lse) - (v == label ? 1.0f : 0.0f)) * inv_m;
}

// dH chunk: dA[c, i] = sum_{v ascending} rows[c, v] * W[i, v]. Bounded
// inner-loop copy of matmul_backward_a_kernel (see contract above).
// dC = rows [m=chunk_len, n=V]; B = W [k=d, n=V]; dA = dh chunk [m, k=d].
__global__ void lm_dh_matmul_kernel(const float* dC, const float* B, float* dA,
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
        const int tile_elems = min(TILE, n - t * TILE);  // bound: no +0.0f adds
        for (int i = 0; i < tile_elems; i++) {
            sum += dCs[threadIdx.y][i] * Bs[threadIdx.x][i];
        }
        __syncthreads();
    }
    if (row < m && col < k) dA[row * k + col] = sum;
}

// Scatter-assign the dH chunk into the zeroed d_g_lnfinal_ at the unique
// predicted positions (same ASSIGN semantics as the incumbent).
__global__ void lm_scatter_dh_kernel(const int32_t* positions, int P,
                                     int gi_base, int chunk_len,
                                     const float* dh_chunk,
                                     float* d_g_lnfinal, int d) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= chunk_len * d) return;
    const int c = idx / d;
    const int i = idx - c * d;
    const int gi = gi_base + c;
    if (gi >= P) return;
    const int pos = positions[gi];
    d_g_lnfinal[(size_t)pos * d + i] = dh_chunk[idx];
}

// dW chunk: dB[i, v] = dB[i, v] + sum_{c ascending} gathered[c, i] * rows[c, v],
// where the running dB value is read as the accumulation START (not 0.0f) and
// the result is assigned back. This preserves the incumbent
// lm_dw_chunk_kernel's exact per-element order — acc = dW[idx]; then one
// += per position in global ascending gi order (chunks are separate
// stream-ordered launches in ascending base) — instead of forming a per-chunk
// subtotal (fp addition is not associative, so a subtotal + one += would NOT
// be bit-identical). Bounded inner-loop copy of matmul_backward_b_accum_kernel
// otherwise (see contract above). A = gathered [m=chunk_len, k=d];
// dC = rows [m, n=V]; dB = dW [k=d, n=V].
__global__ void lm_dw_matmul_kernel(const float* A, const float* dC,
                                    float* dB, int m, int k, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float dCs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;  // over k
    int col = blockIdx.x * TILE + threadIdx.x;  // over n
    // Running value as the accumulation start (incumbent order preservation);
    // out-of-range elements never read/write OOB.
    float sum = (row < k && col < n) ? dB[(size_t)row * n + col] : 0.0f;
    for (int t = 0; t < (m + TILE - 1) / TILE; t++) {
        int a_row = t * TILE + threadIdx.y;
        int dc_row = t * TILE + threadIdx.y;
        int a_col = blockIdx.y * TILE + threadIdx.x;  // k index
        As[threadIdx.y][threadIdx.x] = (a_row < m && a_col < k) ? A[a_row * k + a_col] : 0.0f;
        dCs[threadIdx.y][threadIdx.x] = (dc_row < m && col < n) ? dC[dc_row * n + col] : 0.0f;
        __syncthreads();
        const int tile_elems = min(TILE, m - t * TILE);  // bound: no +0.0f adds
        for (int i = 0; i < tile_elems; i++) {
            sum += As[i][threadIdx.y] * dCs[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < k && col < n) dB[(size_t)row * n + col] = sum;  // assign back
}

// ---------------------------------------------------------------------------
// pod-throughput v1 Fix 2 (opt-in config.attn_softmax_par=1): 256-thread
// bit-identical row softmax forward/backward, replacing the incumbent
// one-thread-per-block launches (grid (T, B*H) = 32768 single-thread blocks).
// Orders preserved exactly: max via fmaxf (order-independent; the incumbent
// chain starts at -INFINITY and uses fmaxf, so NaN-skipping semantics match),
// per-element expf (deterministic), the sum kept SERIAL in ascending t2
// (thread 0 reads global with the identical expression, so FMA-contraction
// behavior is identical under any build flags), per-element scale/output.
// ---------------------------------------------------------------------------

__global__ void softmax_forward_par_kernel(const float* scores, float* probs,
                                           const int32_t* lens, int B, int T,
                                           int H) {
    int t1 = blockIdx.x;
    int bh = blockIdx.y;
    if (t1 >= T || bh >= B * H) return;
    int b = bh / H;
    int len = lens[b];
    const float* s = &scores[bh * T * T + t1 * T];
    float* p = &probs[bh * T * T + t1 * T];
    if (t1 >= len) {
        for (int t2 = threadIdx.x; t2 < T; t2 += blockDim.x) p[t2] = 0.0f;
        return;
    }
    __shared__ float s_tile[1024];
    __shared__ float s_reduce[256];
    __shared__ float s_mx;
    __shared__ float s_inv;
    float m = -INFINITY;
    for (int t0 = 0; t0 < T; t0 += 1024) {
        const int tl = min(1024, T - t0);
        for (int v = threadIdx.x; v < tl; v += blockDim.x) s_tile[v] = s[t0 + v];
        __syncthreads();
        for (int v = threadIdx.x; v < tl; v += blockDim.x) m = fmaxf(m, s_tile[v]);
        __syncthreads();
    }
    s_reduce[threadIdx.x] = m;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            s_reduce[threadIdx.x] = fmaxf(s_reduce[threadIdx.x],
                                          s_reduce[threadIdx.x + stride]);
        __syncthreads();
    }
    if (threadIdx.x == 0) s_mx = s_reduce[0];
    __syncthreads();
    const float maxv = s_mx;
    // Per-element expf, identical expression to the incumbent.
    for (int t2 = threadIdx.x; t2 < T; t2 += blockDim.x) p[t2] = expf(s[t2] - maxv);
    __syncthreads();
    // SERIAL ascending sum, thread 0 reading global with the incumbent's
    // exact expression (plain adds of the same float values in the same order).
    float sum = 0.0f;
    if (threadIdx.x == 0) {
        for (int t2 = 0; t2 < T; t2++) sum += p[t2];
        s_inv = 1.0f / sum;
    }
    __syncthreads();
    const float inv = s_inv;
    for (int t2 = threadIdx.x; t2 < T; t2 += blockDim.x) p[t2] *= inv;
}

__global__ void softmax_backward_par_kernel(const float* probs,
                                            const float* d_probs,
                                            float* d_scores, int B, int T,
                                            int H) {
    int t1 = blockIdx.x;
    int bh = blockIdx.y;
    if (t1 >= T || bh >= B * H) return;
    const float* p = &probs[bh * T * T + t1 * T];
    const float* dp = &d_probs[bh * T * T + t1 * T];
    float* ds = &d_scores[bh * T * T + t1 * T];
    __shared__ float s_dot;
    // SERIAL ascending dot, thread 0 reading global with the incumbent's exact
    // expression (identical FMA-contraction behavior under any build flags).
    if (threadIdx.x == 0) {
        float dot = 0.0f;
        for (int t2 = 0; t2 < T; t2++) dot += dp[t2] * p[t2];
        s_dot = dot;
    }
    __syncthreads();
    const float dot = s_dot;
    for (int t2 = threadIdx.x; t2 < T; t2 += blockDim.x)
        ds[t2] = p[t2] * (dp[t2] - dot);
}

// ---------------------------------------------------------------------------
// pod-throughput v1 Fix 3 (opt-in config.embed_bwd_csr=1, LM path only):
// CSR embed backward. The host builds, per step, a counting-sort CSR over the
// valid positions (token -> ascending flat-position list) and uploads it; the
// kernel then touches only matching positions instead of scanning all B*T
// positions per vocab token (incumbent cost O(V * B*T * d)). Per-element
// accumulation order is unchanged (pos ascending over exactly the same value
// sequence; empty lists still do += 0.0f like the incumbent) => bit-identical.
// ---------------------------------------------------------------------------

__global__ void embed_backward_csr_kernel(const int32_t* csr_offsets,
                                          const int32_t* csr_positions,
                                          const float* dx, float* d_tok_emb,
                                          int V, int d) {
    int tok = blockIdx.x;
    if (tok >= V) return;
    const int beg = csr_offsets[tok];
    const int end = csr_offsets[tok + 1];
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = beg; j < end; j++) {
            const int pos = csr_positions[j];
            acc += dx[(size_t)pos * d + i];
        }
        d_tok_emb[(size_t)tok * d + i] += acc;  // += 0.0f when empty, as incumbent
    }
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
    int off_mu_ = 0, off_tau_ = 0;  // loop14 combo: shared probit maps [d]
    // Gem 4 SSM offsets (appended after all incumbent parameters; off_ssm_A_/
    // off_ssm_D_ are -1 sentinels on full-attention layers)
    int off_ssm_wdown_ = 0, off_ssm_Ud_ = 0, off_ssm_Ub_ = 0, off_ssm_Uc_ = 0;
    std::vector<int> off_ssm_A_, off_ssm_D_;
    // Option A auxiliary LM head (pod-nl1-lm-design, lead Stage-1 ruling
    // 2026-12-27; implementation seat pod-nl1-lm-cuda). off_lm_head_ is the
    // -1 sentinel when lm_mode==0 (incumbent layout unchanged); when
    // lm_mode==1 it is the [d_model, vocab_size] tail appended at the very END
    // (off_lm_head_ == base num_params). The tail already flows through
    // num_params for buffer sizing/upload, zero_grad, the final AdamW segment
    // [off_ln_final_, num_params) in step(), and checkpoint save/load binding.
    int off_lm_head_ = -1;
    int lm_mode_ = 0;

    // Capacity (buffers are sized for max_B_ x max_T_; grown on demand)
    int max_B_ = 0, max_T_ = 0, max_bt_ = 0;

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
    // Gem 4 SSM scratch (coefficients, scan state, grad chain)
    float *d_ssm_z_ = nullptr, *d_ssm_dpre_ = nullptr, *d_ssm_b_ = nullptr,
          *d_ssm_c_ = nullptr, *d_ssm_ddpre_ = nullptr, *d_ssm_db_ = nullptr,
          *d_ssm_dc_ = nullptr, *d_ssm_dz_ = nullptr, *d_ssm_dzb_ = nullptr;
    std::vector<float*> d_ssm_h_;  // per-layer saved scan state h [bt, d]
    // A/D grad per-example partials [B, d] (two-stage deterministic reduce)
    float* d_ssm_apart_ = nullptr, *d_ssm_dpart_ = nullptr;
    // Saved per-layer activations for backward (train mode only)
    std::vector<float*> d_saved_xin_, d_saved_ln1_, d_saved_q_, d_saved_k_,
        d_saved_v_, d_saved_attn_out_, d_saved_xmid_, d_saved_ln2_,
        d_saved_gate_pre_, d_saved_up_out_;
    float* d_x_final_ = nullptr;  // x before final RMSNorm
    // RMSNorm dw two-stage reduction scratch
    float* d_dw_partials_ = nullptr;
    // Head outputs / per-example values
    float *d_logits_ = nullptr, *d_probs_head_ = nullptr, *d_dlogits_ = nullptr,
          *d_ex_nll_ = nullptr, *d_ex_brier_ = nullptr,
          *d_dmu_ = nullptr, *d_draw_ = nullptr;  // loop14 combo: probit stage-1 grads
    int32_t* d_decide_pos_ = nullptr;
    int32_t* d_found_ = nullptr;
    // Experiment A: option pooling
    float* d_option_pool_ = nullptr;  // [B, k_max, d] pooled option vectors
    int32_t* d_pool_info_ = nullptr;   // [B, k_max, 3] (start, end, count)
    int32_t* d_pool_ok_ = nullptr;     // [B] 1 = pooled readout, 0 = fallback
    // Inputs (device copies)
    uint16_t* d_tokens_ = nullptr;
    int32_t *d_lens_ = nullptr, *d_ks_ = nullptr;
    float* d_targets_ = nullptr;

    // Option A LM path buffers (lm_mode=1 only; allocated in
    // allocate_buffers under the lm_mode_ gate so the default-off decision
    // path is byte-identical). Bounded chunk scratch strategy: d_lm_rows_
    // is the fixed [kLmChunkPos, V] logit/gradient row buffer reused by
    // sequential chunk launches; capacity-checked in validate_capacity.
    int32_t* d_lm_positions_ = nullptr;  // [max_bt] flat predicted positions
    float* d_lm_lse_ = nullptr;          // [max_bt] per-position log-sum-exp
    float* d_lm_ce_ = nullptr;           // [max_bt] per-position cross-entropy
    float* d_lm_rows_ = nullptr;         // [chunk * V] chunk row scratch
    float* d_lm_out_ = nullptr;          // [1] batch loss sum (reduce output)
    int32_t* d_lm_err_ = nullptr;        // [1] device-side label-validity flag
    // pod-throughput v1 Fix 1/3 buffers (opt-in; allocated under the same
    // lm_mode_ gate in allocate_buffers):
    float* d_lm_gathered_ = nullptr;     // [kLmTiledChunkPos * d] gathered rows
    float* d_lm_dh_ = nullptr;           // [kLmTiledChunkPos * d] dH chunk
    int32_t* d_csr_offsets_ = nullptr;   // [V+1] embed-backward CSR offsets
    int32_t* d_csr_positions_ = nullptr;// [max_bt] embed-backward CSR positions
    std::vector<int32_t> h_csr_offsets_; // host CSR staging (Fix 3)
    std::vector<int32_t> h_csr_positions_;
    std::vector<int32_t> h_csr_cursor_;
    int h_csr_valid_ = 0;
    bool lm_span_bypassed_warned_ = false;

    // Immutable span-scoped role image, built once at init. Host and device
    // views have identical counts/bounds but point to their own separate tables.
    std::unique_ptr<OptionRoleImage> role_image_;
    OptionRoleView device_roles_;
    // O-arm runtime readout mode (ModelConfig::a1_pool). Not checkpoint-bound;
    // 0 preserves the incumbent canonical scan bit-identically.
    int a1_pool_ = 0;
    // Cached device properties (queried once in init) backing the
    // compute_dtype_supported() capability query for runtime dtype arms.
    int device_major_ = 0;
    int device_minor_ = 0;
    uint64_t* d_numeric_value_mask_ = nullptr;
    int32_t* d_option_keyword_ids_ = nullptr;
    int32_t* d_colon_ids_ = nullptr;
    int32_t* d_option_number_ids_ = nullptr;
    int32_t* d_option_number_values_ = nullptr;

    bool warned_missing_decide_ = false;
    bool train_pool_reported_ = false;
    bool eval_pool_reported_ = false;

    std::string device_name() const override { return "cuda:0"; }

    // Capability query for runtime dtype arms (train.cpp --ab-mode 2
    // pre-validation); rule is the shared compute_dtype_sm_supported.
    bool compute_dtype_supported(ComputeDtype dtype) const override {
        return compute_dtype_sm_supported(dtype, device_major_, device_minor_);
    }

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
        free_buf(d_ssm_z_); free_buf(d_ssm_dpre_); free_buf(d_ssm_b_);
        free_buf(d_ssm_c_); free_buf(d_ssm_ddpre_); free_buf(d_ssm_db_);
        free_buf(d_ssm_dc_); free_buf(d_ssm_dz_); free_buf(d_ssm_dzb_);
        free_buf(d_ssm_apart_); free_buf(d_ssm_dpart_);
        for (auto p : d_ssm_h_) cudaFree(p);
        d_ssm_h_.clear();
        free_buf(d_x_final_); free_buf(d_dw_partials_);
        free_buf(d_logits_); free_buf(d_probs_head_); free_buf(d_dlogits_);
        free_buf(d_ex_nll_); free_buf(d_ex_brier_); free_buf(d_targets_);
        free_buf(d_dmu_); free_buf(d_draw_);
        free_buf(d_option_pool_);
        if (d_pool_info_) { cudaFree(d_pool_info_); d_pool_info_ = nullptr; }
        if (d_pool_ok_) { cudaFree(d_pool_ok_); d_pool_ok_ = nullptr; }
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
        if (d_lm_positions_) { cudaFree(d_lm_positions_); d_lm_positions_ = nullptr; }
        free_buf(d_lm_lse_); free_buf(d_lm_ce_); free_buf(d_lm_rows_);
        free_buf(d_lm_out_); free_buf(d_lm_gathered_); free_buf(d_lm_dh_);
        if (d_lm_err_) { cudaFree(d_lm_err_); d_lm_err_ = nullptr; }
        if (d_csr_offsets_) { cudaFree(d_csr_offsets_); d_csr_offsets_ = nullptr; }
        if (d_csr_positions_) { cudaFree(d_csr_positions_); d_csr_positions_ = nullptr; }
        if (d_numeric_value_mask_) { cudaFree(d_numeric_value_mask_); d_numeric_value_mask_ = nullptr; }
        if (d_option_keyword_ids_) { cudaFree(d_option_keyword_ids_); d_option_keyword_ids_ = nullptr; }
        if (d_colon_ids_) { cudaFree(d_colon_ids_); d_colon_ids_ = nullptr; }
        if (d_option_number_ids_) { cudaFree(d_option_number_ids_); d_option_number_ids_ = nullptr; }
        if (d_option_number_values_) { cudaFree(d_option_number_values_); d_option_number_values_ = nullptr; }
        role_image_.reset();
    }

    template <typename T>
    void allocate_typed(T*& buf, size_t n, const char* what) {
        if (buf) { cudaFree(buf); buf = nullptr; }
        const size_t bytes = option_roles_detail::checked_array_bytes(n, sizeof(T), what);
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&buf), bytes));
    }

    void allocate_buffer(float*& buf, size_t n) {
        allocate_typed(buf, n, "float device buffer");
    }

    [[noreturn]] void fail(const std::string& msg) {
        std::fprintf(stderr, "model init error: %s\n", msg.c_str());
        std::exit(1);
    }

    void init_role_image(const ModelConfig& cfg) {
        role_image_.reset(new OptionRoleImage(cfg.option_roles, cfg.vocab_size,
                                              cfg.k_max, cfg.sep_id, cfg.decide_id));
        const auto& host = role_image_;
        allocate_typed(d_numeric_value_mask_, host->numeric_value_mask.size(),
                       "numeric value mask");
        allocate_typed(d_option_keyword_ids_, host->option_keyword_ids.size(),
                       "option keyword role table");
        allocate_typed(d_colon_ids_, host->colon_ids.size(), "colon role table");
        allocate_typed(d_option_number_ids_, host->option_number_ids.size(),
                       "option number ID role table");
        allocate_typed(d_option_number_values_, host->option_number_values.size(),
                       "option number value role table");
        CUDA_CHECK(cudaMemcpy(d_numeric_value_mask_, host->numeric_value_mask.data(),
            option_roles_detail::checked_array_bytes(host->numeric_value_mask.size(),
                sizeof(uint64_t), "numeric mask upload"), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_option_keyword_ids_, host->option_keyword_ids.data(),
            option_roles_detail::checked_array_bytes(host->option_keyword_ids.size(),
                sizeof(int32_t), "option keyword upload"), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_colon_ids_, host->colon_ids.data(),
            option_roles_detail::checked_array_bytes(host->colon_ids.size(),
                sizeof(int32_t), "colon upload"), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_option_number_ids_, host->option_number_ids.data(),
            option_roles_detail::checked_array_bytes(host->option_number_ids.size(),
                sizeof(int32_t), "option number ID upload"), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_option_number_values_, host->option_number_values.data(),
            option_roles_detail::checked_array_bytes(host->option_number_values.size(),
                sizeof(int32_t), "option number value upload"), cudaMemcpyHostToDevice));

        device_roles_ = host->view;
        device_roles_.numeric_value_mask = d_numeric_value_mask_;
        device_roles_.option_keyword_ids = d_option_keyword_ids_;
        device_roles_.colon_ids = d_colon_ids_;
        device_roles_.option_number_ids = d_option_number_ids_;
        device_roles_.option_number_values = d_option_number_values_;
    }

    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        int d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
        int T = cfg.max_seq_len, L = cfg.n_layers, H = cfg.n_heads;
        int k_max = cfg.k_max;
        if (V < 1 || V > 65536) fail("vocab_size outside uint16 interface [1, 65536]");
        if (d < 1 || ff < 1 || L < 1 || H < 1 || T < 1) fail("dims must be >= 1");
        if (d % H != 0) fail("d_model must be divisible by n_heads");
        int dh = d / H;
        if (dh % 2 != 0) fail("head dim (d_model/n_heads) must be even for RoPE");
        if (d > 4096) fail("d_model > 4096 exceeds shared-memory kernel limits");
        if (d / H > 380) fail("head dim > 380 exceeds attn_dprobs tile shared memory");
        if (k_max < 1) fail("k_max must be >= 1");
        if (k_max > kOptionPoolMaxK) fail("k_max > 16 exceeds the option-pool shared-span capacity");
        if (cfg.sep_id < 0 || cfg.sep_id >= V)
            fail("sep_id out of range [0, vocab_size)");
        if (cfg.decide_id < 0 || cfg.decide_id >= V)
            fail("decide_id out of range [0, vocab_size)");
        if (T > 65535) fail("max_seq_len > 65535 exceeds grid limits");
        if (!option_roles_detail::lowercase_sha256(config.vocab_sha256))
            fail("vocab_sha256 missing or malformed");
        if (cfg.a1_pool != 0 && cfg.a1_pool != 1)
            fail("a1_pool must be 0 or 1");
        if (cfg.matmul_rb != 0 && cfg.matmul_rb != 1)
            fail("matmul_rb must be 0 or 1");
        if (cfg.compute_dtype != ComputeDtype::FP32 &&
            cfg.compute_dtype != ComputeDtype::BF16 &&
            cfg.compute_dtype != ComputeDtype::FP16)
            fail("compute_dtype must be FP32, BF16, or FP16");
        a1_pool_ = cfg.a1_pool;
        // Query the device once at init; the capability rule is the shared
        // compute_dtype_sm_supported (src/model.h). The properties are cached
        // so runtime dtype arms (train.cpp --ab-mode 2) can be pre-validated
        // through compute_dtype_supported() without re-querying.
        {
            cudaDeviceProp prop{};
            CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
            device_major_ = prop.major;
            device_minor_ = prop.minor;
        }
        if (!compute_dtype_sm_supported(cfg.compute_dtype, device_major_,
                                        device_minor_)) {
            if (cfg.compute_dtype == ComputeDtype::BF16)
                fail("compute-dtype bf16 requires sm_80 or newer");
            if (cfg.compute_dtype == ComputeDtype::FP16)
                fail("compute-dtype fp16 requires sm_75 or newer");
            fail("compute_dtype is not supported on this device");
        }
#if !M5_BF16_WMMA_AVAILABLE
        if (cfg.compute_dtype == ComputeDtype::BF16)
            fail("compute-dtype bf16 requires an NVCC build with WMMA headers");
#endif
#if !M5_FP16_WMMA_AVAILABLE
        if (cfg.compute_dtype == ComputeDtype::FP16)
            fail("compute-dtype fp16 requires an NVCC build with WMMA headers");
#endif
        init_role_image(cfg);  // recomputes/validates the fingerprint before any run

        // Parameter layout + host init: single source of truth in
        // src/param_init.h (shared with the hermetic CPU controls; layout
        // documented there). num_params is exposed as the Model::num_params
        // member; the old v1 config-side formula was removed from model.h
        // (IC-9). Gem 4: scan layers carry -1 q/k/v sentinels and the SSM
        // offsets are appended after all incumbent parameters.
        const param_init::Layout lay = param_init::compute_layout(cfg);
        off_tok_emb_ = lay.off_tok_emb;
        off_ln1_ = lay.off_ln1; off_q_ = lay.off_q; off_k_ = lay.off_k;
        off_v_ = lay.off_v; off_out_ = lay.off_out;
        off_ln2_ = lay.off_ln2; off_gate_ = lay.off_gate; off_up_ = lay.off_up;
        off_down_ = lay.off_down;
        off_ln_final_ = lay.off_ln_final; off_head_ = lay.off_head;
        off_mu_ = lay.off_mu; off_tau_ = lay.off_tau;
        off_ssm_wdown_ = lay.off_ssm_wdown; off_ssm_Ud_ = lay.off_ssm_Ud;
        off_ssm_Ub_ = lay.off_ssm_Ub; off_ssm_Uc_ = lay.off_ssm_Uc;
        off_ssm_A_ = lay.off_ssm_A; off_ssm_D_ = lay.off_ssm_D;
        off_lm_head_ = lay.off_lm_head;  // Option A: -1 sentinel when lm_mode==0
        lm_mode_ = cfg.lm_mode;
        num_params = lay.num_params;

        // Option A atomic-wiring gate (lead ruling R1, 2026-12-27): SATISFIED
        // by this commit (pod-nl1-lm-device). The flag (train.cpp --lm-mode
        // 1), the meta gate (lm_mode_required=1 via lm_data::load_lm_meta),
        // the data path (LmDataset), the device forward/backward/loss kernels
        // (lm_*_chunk_kernel / lm_loss_reduce_kernel above), the optimizer
        // (the tail lies in the final AdamW segment; Muon ranges unchanged),
        // and the checkpoint binding (layout-derived num_params) land
        // TOGETHER, so lm_mode=1 no longer fails closed here. What remains
        // fail-closed: any layout/config inconsistency (verified below), any
        // lm_mode outside {0,1} (param_init::compute_layout), and any
        // cross-mode entry point call (decision_entry_allowed /
        // lm_entry_allowed in model.h, enforced in every entry point).
        // Device execution has NOT run on this seat (compile-only proofs);
        // the predeclared probe tolerance and reduction orders are recorded
        // in the seat evidence. Default lm_mode==0 is byte-identical.
        if (cfg.lm_mode != 0 && cfg.lm_mode != 1)
            fail("lm_mode must be exactly 0 or 1");
        if (cfg.lm_mode == 1) {
            const int64_t head = (int64_t)d * (int64_t)V;
            if (off_lm_head_ < 0 ||
                (int64_t)off_lm_head_ + head != (int64_t)num_params)
                fail("lm_mode=1 requires the off_lm_head [d_model, vocab_size] "
                     "tail at the very END of the parameter layout");
            if (cfg.pad_id < 0 || cfg.pad_id >= V)
                fail("lm_mode=1 requires pad_id in [0, vocab_size)");
            if (cfg.unk_id < -1 || cfg.unk_id >= V)
                fail("lm_mode=1 requires unk_id in [-1, vocab_size)");
        }
        // pod-throughput v1 opt-in speed flags: fail closed on bad values and
        // on mode mismatches (Fix 1 and Fix 3 are lm_mode=1-only in v1).
        if (cfg.lm_head_tiled != 0 && cfg.lm_head_tiled != 1)
            fail("lm_head_tiled must be exactly 0 or 1");
        if (cfg.attn_softmax_par != 0 && cfg.attn_softmax_par != 1)
            fail("attn_softmax_par must be exactly 0 or 1");
        if (cfg.embed_bwd_csr != 0 && cfg.embed_bwd_csr != 1)
            fail("embed_bwd_csr must be exactly 0 or 1");
        if (cfg.lm_head_tiled && cfg.lm_mode != 1)
            fail("lm_head_tiled=1 requires lm_mode=1");
        if (cfg.lm_head_tiled && (cfg.d_model % TILE) != 0)
            fail("lm_head_tiled=1 requires d_model %% TILE == 0 (the tiled "
                 "logits launch reuses matmul_kernel, whose unbounded inner "
                 "tile loop would add +0.0f on a partial k tile)");
        if (cfg.embed_bwd_csr && cfg.lm_mode != 1)
            fail("embed_bwd_csr=1 requires lm_mode=1 (LM path only in v1)");

        // Host-side initialization, fixed RNG draw order (deterministic).
        std::vector<float> host_params;
        param_init::fill_host_params(cfg, lay, seed, host_params);

        allocate_buffer(d_params_, num_params);
        allocate_buffer(d_grads_, num_params);
        allocate_buffer(d_m_, num_params);
        allocate_buffer(d_v_, num_params);
        CUDA_CHECK(cudaMemcpy(d_params_, host_params.data(),
                              num_params * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_grads_, 0, num_params * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_m_, 0, num_params * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v_, 0, num_params * sizeof(float)));

        // Runtime initial capacity (training default 32, infer 1); grows on demand.
        max_B_ = cfg.init_batch;
        max_T_ = T;
        validate_capacity(max_B_, max_T_);
        max_bt_ = max_B_ * max_T_;
        if (max_B_ * H > 65535) fail("batch * n_heads exceeds gridDim.z limit");
        allocate_buffers();
    }

    void validate_capacity(int B, int T) {
        if (B < 1 || T < 1) fail("batch/sequence capacity must be positive");
        const size_t bt = option_roles_detail::checked_mul_size((size_t)B, (size_t)T,
                                                                "B*T capacity");
        const size_t elements = option_roles_detail::checked_mul_size(
            bt, (size_t)config.d_model, "B*T*d capacity");
        const size_t ff_elements = option_roles_detail::checked_mul_size(
            bt, (size_t)config.d_ff, "B*T*ff capacity");
        const size_t bh = option_roles_detail::checked_mul_size(
            (size_t)B, (size_t)config.n_heads, "B*H capacity");
        const size_t tt = option_roles_detail::checked_mul_size((size_t)T, (size_t)T,
                                                                "T*T capacity");
        const size_t scores = option_roles_detail::checked_mul_size(bh, tt,
                                                                    "attention scores");
        const size_t pool = option_roles_detail::checked_mul_size(
            option_roles_detail::checked_mul_size((size_t)B, (size_t)config.k_max,
                                                  "B*k_max capacity"),
            (size_t)config.d_model, "B*k_max*d capacity");
        // Gem 4 SSM scratch: z/dz [bt, SSM_R] and A/D grad partials [B, d]
        // (the [bt, d] coefficient/grad buffers are covered by elements).
        const size_t ssm_z = option_roles_detail::checked_mul_size(
            bt, (size_t)param_init::SSM_R, "B*T*SSM_R capacity");
        const size_t ssm_ad = option_roles_detail::checked_mul_size(
            (size_t)B, (size_t)config.d_model, "B*d capacity");
        // Leave room for every flat-index roundup (+255) as well as the
        // DW_ROWS_PER_BLOCK roundup (+7) used by subsequent launch arithmetic.
        const size_t index_limit = (size_t)std::numeric_limits<int>::max() - 255U;
        if (bt > index_limit || elements > index_limit || ff_elements > index_limit ||
            scores > index_limit || pool > index_limit || ssm_z > index_limit ||
            ssm_ad > index_limit)
            fail("capacity exceeds signed-int kernel indexing or checked allocation bounds");
        // Option A LM path (lm_mode=1 only): the bounded chunk scratch
        // [kLmChunkPos, V] and the per-position buffers [max_bt] must fit the
        // same indexing bounds and the explicit byte cap. Fail closed on
        // overflow (the logits memory strategy is chosen now: bounded chunk
        // scratch, never a batch-wide [P, V] materialization).
        if (lm_mode_ == 1) {
            const int lm_chunk = config.lm_head_tiled ? kLmTiledChunkPos : kLmChunkPos;
            const size_t lm_rows = option_roles_detail::checked_mul_size(
                (size_t)lm_chunk, (size_t)config.vocab_size,
                "LM chunk row scratch");
            const size_t lm_bytes = option_roles_detail::checked_mul_size(
                lm_rows, sizeof(float), "LM chunk row scratch bytes");
            if (lm_rows > index_limit || bt > index_limit)
                fail("LM capacity exceeds signed-int kernel indexing bounds");
            if (lm_bytes > kLmMaxScratchBytes)
                fail("LM chunk scratch exceeds the bounded capacity cap "
                     "(kLmMaxScratchBytes); reduce vocab_size or the chunk "
                     "constant — fail closed, no silent fallback");
            if (config.lm_head_tiled) {
                const size_t gathered = option_roles_detail::checked_mul_size(
                    (size_t)kLmTiledChunkPos, (size_t)config.d_model,
                    "LM gathered chunk rows");
                if (gathered > index_limit)
                    fail("LM gathered chunk exceeds signed-int indexing bounds");
            }
        }
    }

    // (Re)allocate all activation/scratch buffers for the current capacity.
    void allocate_buffers() {
        int d = config.d_model, ff = config.d_ff, H = config.n_heads;
        int L = config.n_layers, k_max = config.k_max;
        int bt = max_bt_, B = max_B_, T = max_T_;
        size_t scores_elems = (size_t)B * H * T * T;

        allocate_buffer(d_x_, (size_t)bt * d);
        allocate_buffer(d_ln1_, (size_t)bt * d);
        allocate_buffer(d_q_, (size_t)bt * d);
        allocate_buffer(d_k_, (size_t)bt * d);
        allocate_buffer(d_v_act_, (size_t)bt * d);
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
        allocate_buffer(d_g_k_, (size_t)bt * d);
        allocate_buffer(d_g_v_, (size_t)bt * d);
        allocate_buffer(d_g_ln1_, (size_t)bt * d);
        allocate_buffer(d_g_ln1_b_, (size_t)bt * d);
        allocate_buffer(d_g_xin_ln_, (size_t)bt * d);
        allocate_buffer(d_x_final_, (size_t)bt * d);

        int chunks = (bt + DW_ROWS_PER_BLOCK - 1) / DW_ROWS_PER_BLOCK;
        allocate_buffer(d_dw_partials_, (size_t)chunks * d);

        // Gem 4 SSM scratch buffers (checked allocations, same interfaces as
        // every incumbent buffer)
        allocate_buffer(d_ssm_z_, (size_t)bt * SSM_R);
        allocate_buffer(d_ssm_dpre_, (size_t)bt * d);
        allocate_buffer(d_ssm_b_, (size_t)bt * d);
        allocate_buffer(d_ssm_c_, (size_t)bt * d);
        allocate_buffer(d_ssm_ddpre_, (size_t)bt * d);
        allocate_buffer(d_ssm_db_, (size_t)bt * d);
        allocate_buffer(d_ssm_dc_, (size_t)bt * d);
        allocate_buffer(d_ssm_dz_, (size_t)bt * SSM_R);
        allocate_buffer(d_ssm_dzb_, (size_t)bt * SSM_R);
        for (auto p : d_ssm_h_) cudaFree(p);
        d_ssm_h_.assign(L, nullptr);
        for (int l = 0; l < L; l++)
            allocate_typed(d_ssm_h_[l], (size_t)bt * d, "saved SSM scan state");
        allocate_buffer(d_ssm_apart_, (size_t)B * d);
        allocate_buffer(d_ssm_dpart_, (size_t)B * d);

        allocate_buffer(d_logits_, (size_t)B * k_max);
        allocate_buffer(d_probs_head_, (size_t)B * k_max);
        allocate_buffer(d_dlogits_, (size_t)B * k_max);
        allocate_buffer(d_dmu_, (size_t)B * k_max);
        allocate_buffer(d_draw_, (size_t)B * k_max);
        allocate_buffer(d_ex_nll_, B);
        allocate_buffer(d_ex_brier_, B);
        allocate_buffer(d_targets_, (size_t)B * k_max);
        if (d_decide_pos_) cudaFree(d_decide_pos_);
        if (d_found_) cudaFree(d_found_);
        allocate_typed(d_decide_pos_, B, "decide positions");
        allocate_typed(d_found_, B, "decide found flags");
        if (d_tokens_) cudaFree(d_tokens_);
        if (d_lens_) cudaFree(d_lens_);
        if (d_ks_) cudaFree(d_ks_);
        allocate_typed(d_tokens_, bt, "token inputs");
        allocate_typed(d_lens_, B, "sequence lengths");
        allocate_typed(d_ks_, B, "option counts");
        // Experiment A: option-pooling buffers
        allocate_buffer(d_option_pool_, (size_t)B * k_max * d);
        if (d_pool_info_) cudaFree(d_pool_info_);
        if (d_pool_ok_) cudaFree(d_pool_ok_);
        allocate_typed(d_pool_info_, (size_t)B * k_max * 3, "option pool span info");
        allocate_typed(d_pool_ok_, B, "option pool flags");

        // Per-layer saved activations (train mode)
        for (auto& v : {&d_saved_xin_, &d_saved_ln1_, &d_saved_q_, &d_saved_k_,
                        &d_saved_v_, &d_saved_attn_out_, &d_saved_xmid_,
                        &d_saved_ln2_, &d_saved_gate_pre_, &d_saved_up_out_}) {
            for (auto p : *v) cudaFree(p);
            v->assign(L, nullptr);
        }
        for (int l = 0; l < L; l++) {
            allocate_typed(d_saved_xin_[l], (size_t)bt * d, "saved xin");
            allocate_typed(d_saved_ln1_[l], (size_t)bt * d, "saved ln1");
            allocate_typed(d_saved_q_[l], (size_t)bt * d, "saved q");
            allocate_typed(d_saved_k_[l], (size_t)bt * d, "saved k");
            allocate_typed(d_saved_v_[l], (size_t)bt * d, "saved v");
            allocate_typed(d_saved_attn_out_[l], (size_t)bt * d, "saved attention output");
            allocate_typed(d_saved_xmid_[l], (size_t)bt * d, "saved xmid");
            allocate_typed(d_saved_ln2_[l], (size_t)bt * d, "saved ln2");
            allocate_typed(d_saved_gate_pre_[l], (size_t)bt * ff, "saved gate pre");
            allocate_typed(d_saved_up_out_[l], (size_t)bt * ff, "saved up output");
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

        // Option A LM path buffers (lm_mode=1 only; the default-off decision
        // path allocates nothing new). Bounded chunk scratch [kLmChunkPos, V]
        // plus per-position buffers [max_bt]; capacity-checked in
        // validate_capacity before any launch.
        if (lm_mode_ == 1) {
            const int V = config.vocab_size;
            allocate_typed(d_lm_positions_, (size_t)bt, "LM predicted positions");
            allocate_buffer(d_lm_lse_, (size_t)bt);
            allocate_buffer(d_lm_ce_, (size_t)bt);
            const int lm_chunk = config.lm_head_tiled ? kLmTiledChunkPos : kLmChunkPos;
            allocate_buffer(d_lm_rows_, (size_t)lm_chunk * (size_t)V);
            allocate_buffer(d_lm_out_, 1);
            allocate_typed(d_lm_err_, 1, "LM device error flag");
            if (config.lm_head_tiled) {
                // pod-throughput v1 Fix 1 scratch (bounded chunk strategy).
                allocate_buffer(d_lm_gathered_, (size_t)kLmTiledChunkPos * (size_t)d);
                allocate_buffer(d_lm_dh_, (size_t)kLmTiledChunkPos * (size_t)d);
            }
            if (config.embed_bwd_csr) {
                // pod-throughput v1 Fix 3 CSR (LM path).
                allocate_typed(d_csr_offsets_, (size_t)V + 1, "embed CSR offsets");
                allocate_typed(d_csr_positions_, (size_t)bt, "embed CSR positions");
            }
        }
    }

    void ensure_capacity(int B, int T) {
        if (B <= max_B_ && T <= max_T_) return;
        max_B_ = std::max(max_B_, B);
        max_T_ = std::max(max_T_, T);
        validate_capacity(max_B_, max_T_);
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

    // pod-throughput A/B packet (reviewer-§8 bit-counter gate): SHA-256 of the
    // raw device params/grads buffer (num_params little-endian float32 bytes),
    // via the repo's own option_roles_detail::sha256_hex. Synchronous
    // cudaMemcpy orders after all prior stream work. Called only by
    // train.cpp --ab-mode 1; default-off runs never call it.
    std::string ab_state_sha256(const char* what) override {
        const float* src = nullptr;
        if (std::strcmp(what, "params") == 0) src = d_params_;
        else if (std::strcmp(what, "grads") == 0) src = d_grads_;
        else
            throw std::runtime_error(
                "ab_state_sha256: what must be \"params\" or \"grads\"");
        std::vector<float> host((size_t)num_params);
        CUDA_CHECK(cudaMemcpy(host.data(), src, (size_t)num_params * sizeof(float),
                              cudaMemcpyDeviceToHost));
        return option_roles_detail::sha256_hex(
            reinterpret_cast<const uint8_t*>(host.data()),
            (size_t)num_params * sizeof(float));
    }

    // --- A/B matched-control trainer-state snapshot (reviewer-§8 pair gate) ---
    // Snapshot/restore the FULL state that influences train/step outputs:
    // d_params_, d_m_ (Muon momentum / AdamW first moment), d_v_ (AdamW second
    // moment), adam_step_ (bias-correction counter, incremented by step()).
    // d_grads_ needs no snapshot (zero_grad() runs before every backward);
    // forward/backward scratch and saved activations are overwritten within
    // each step. Without matching this state across paired blocks the §8 bit
    // gate compares blocks that start from different trainer states and can
    // never PASS (host-proven in tools/ab_packet_cpu_test.cpp).
    std::vector<float> ab_snap_params_, ab_snap_m_, ab_snap_v_;
    int ab_snap_adam_step_ = -1;
    bool ab_snap_valid_ = false;

    void ab_snapshot_state() override {
        const size_t n = (size_t)num_params;
        const size_t bytes = n * sizeof(float);
        ab_snap_params_.resize(n);
        ab_snap_m_.resize(n);
        ab_snap_v_.resize(n);
        CUDA_CHECK(cudaMemcpy(ab_snap_params_.data(), d_params_, bytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ab_snap_m_.data(), d_m_, bytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(ab_snap_v_.data(), d_v_, bytes,
                              cudaMemcpyDeviceToHost));
        ab_snap_adam_step_ = adam_step_;
        ab_snap_valid_ = true;
    }

    void ab_restore_state() override {
        if (!ab_snap_valid_ || ab_snap_params_.size() != (size_t)num_params)
            throw std::runtime_error(
                "ab_restore_state: no matching snapshot (fail closed)");
        const size_t bytes = (size_t)num_params * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_params_, ab_snap_params_.data(), bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_m_, ab_snap_m_.data(), bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_, ab_snap_v_.data(), bytes,
                              cudaMemcpyHostToDevice));
        adam_step_ = ab_snap_adam_step_;
    }

    // pod-resume exact multi-session continuation (src/resume_state.h):
    // host-vector export/import of the same full trainer state
    // (params + m + v + adam_step) for resume-file save/restore.
    void export_trainer_state(std::vector<float>& params,
                              std::vector<float>& m,
                              std::vector<float>& v,
                              int& adam_step) const override {
        const size_t n = (size_t)num_params;
        const size_t bytes = n * sizeof(float);
        params.resize(n);
        m.resize(n);
        v.resize(n);
        CUDA_CHECK(cudaMemcpy(params.data(), d_params_, bytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(m.data(), d_m_, bytes,
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(v.data(), d_v_, bytes,
                              cudaMemcpyDeviceToHost));
        adam_step = adam_step_;
    }

    void import_trainer_state(const std::vector<float>& params,
                              const std::vector<float>& m,
                              const std::vector<float>& v,
                              int adam_step) override {
        const size_t n = (size_t)num_params;
        if (params.size() != n || m.size() != n || v.size() != n)
            throw std::runtime_error(
                "import_trainer_state: trainer-state array size mismatch "
                "(fail closed)");
        if (adam_step < 0)
            throw std::runtime_error(
                "import_trainer_state: negative adam_step (fail closed)");
        const size_t bytes = n * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_params_, params.data(), bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_m_, m.data(), bytes,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_v_, v.data(), bytes,
                              cudaMemcpyHostToDevice));
        adam_step_ = adam_step;
    }

    // Host-side input validation (cheap: O(B*T) for the token scan).
    void validate_inputs(const uint16_t* tokens, const int32_t* lens,
                         const int32_t* ks, int B, int T) {
        // od-review-2 ruling condition 2: the opt-in is honored only for
        // allowlisted one-row recovery splits; flag + any other split exits here,
        // before any launch, even if every row would pass the span guard.
        const bool role_row_opt_in = config.role_row_fallback != 0;
        if (role_row_opt_in &&
            !role_row_fallback_split_allowed(config.role_row_split)) {
            std::fprintf(stderr,
                         "model error: %s opt-in requires an allowlisted one-row "
                         "recovery split (odrec_rg_* or odarm2_rg_*); got split '%s'\n",
                         kRoleRowFallbackFlag, config.role_row_split.c_str());
            std::exit(1);
        }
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
        if (!role_image_) {
            std::fprintf(stderr, "model error: missing initialized option role image\n");
            std::exit(1);
        }
        for (int b = 0; b < B; b++) {
            std::string error;
            bool bypassed = false;
            // Shared with the CPU no-UB gate harness so the gate runs the
            // exact production guard decision (option_roles.h).
            if (!option_roles_detail::span_guard_row_allowed(
                    role_image_->view, tokens + (size_t)b * T, lens[b], ks[b],
                    role_row_opt_in, &error, &bypassed)) {
                std::fprintf(stderr, "model error: example %d inconsistent option spans: %s\n",
                             b, error.c_str());
                std::exit(1);
            }
            if (bypassed) {
                // Narrow bypass (ruling condition 3): ONLY the
                // validate_sequence_spans malformed-header exit is skipped,
                // and only under the allowlisted opt-in. Every other check
                // above (lens range, ks range, token id < vocab, role image
                // present) remains active. The device readout path is
                // mode-aware (od-role-a1): under canonical a1_pool=0 the
                // device fallback must report pool_ok=0 for this row or the
                // run exits (ruling condition 4); under a1_pool=1 the
                // complete post-SEP A1 grammar decides the readout
                // (pool_ok=1 pooled, pool_ok=0 fail-closed [DECIDE]
                // fallback), independent of the bypassed pre-SEP header.
                if (config.a1_pool != 0) {
                    std::fprintf(stderr,
                                 "model diagnostic: %s bypasses the host span guard for "
                                 "example %d (%s); a1_pool=1: device A1 grammar decides "
                                 "the readout (pool_ok=1 pooled, pool_ok=0 [DECIDE] "
                                 "fallback)\n",
                                 kRoleRowFallbackFlag, b, error.c_str());
                } else {
                    std::fprintf(stderr,
                                 "model diagnostic: %s bypasses the host span guard for "
                                 "example %d (%s); device fallback must report pool_ok=0 "
                                 "or the run exits\n",
                                 kRoleRowFallbackFlag, b, error.c_str());
                }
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

    // Print the device-selected readout once for the first train and eval batches.
    // Callers copy d_pool_ok_ only when the corresponding report is still pending.
    void report_pool_ok(const int32_t* h_pool_ok, int B, bool training) {
        int pooled = 0;
        for (int b = 0; b < B; b++) if (h_pool_ok[b] != 0) pooled++;
        std::fprintf(stderr, "model diagnostic: %s_pool_ok=%d/%d\n",
                     training ? "train" : "eval", pooled, B);
    }

    // -------------------------------------------------------------------------
    // Forward pass (device). Mirrors the validated reference launch sequence.
    // train_mode=1 also saves per-layer activations and computes loss grads.
    // lm_path=true (Option A, lm_mode=1 only) skips the decision-only input
    // copies (ks/targets) and the decision readout tail; the LM head runs
    // separately in forward_lm_head_chunks. Default false is the unchanged
    // incumbent decision path.
    // -------------------------------------------------------------------------
    void forward(const uint16_t* tokens, const int32_t* lens, const int32_t* ks,
                 const float* targets, int B, int T, bool train_mode,
                 bool lm_path = false) {
        int d = config.d_model, H = config.n_heads, dh = config.d_head();
        int L = config.n_layers, ff = config.d_ff, k_max = config.k_max;
        int bt = B * T;
        ensure_capacity(B, T);

        // Copy inputs to device
        CUDA_CHECK(cudaMemcpyAsync(d_tokens_, tokens, (size_t)bt * sizeof(uint16_t),
                                   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpyAsync(d_lens_, lens, B * sizeof(int32_t),
                                   cudaMemcpyHostToDevice));
        if (!lm_path) {
            CUDA_CHECK(cudaMemcpyAsync(d_ks_, ks, B * sizeof(int32_t),
                                       cudaMemcpyHostToDevice));
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_targets_, targets,
                                           (size_t)B * k_max * sizeof(float),
                                           cudaMemcpyHostToDevice));
            }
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
            // Q, K, V projections
            dim3 grid_matmul((d + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
            int window = layer_window(l);
            if (window == -1) {
            launch_matmul_forward(d_ln1_, d_params_ + off_q_[l],
                                                          d_q_, bt, d, d, grid_matmul, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            launch_matmul_forward(d_ln1_, d_params_ + off_k_[l],
                                                          d_k_, bt, d, d, grid_matmul, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            launch_matmul_forward(d_ln1_, d_params_ + off_v_[l],
                                                          d_v_act_, bt, d, d, grid_matmul, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            // RoPE on q/k (in place)
            int rope_total = bt * d / 2;
            rope_kernel<<<(rope_total + 255) / 256, block256>>>(d_q_, d_k_, B, T, H,
                                                                 dh, 1.0f);
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_q_[l], d_q_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_saved_k_[l], d_k_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
                CUDA_CHECK(cudaMemcpyAsync(d_saved_v_[l], d_v_act_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            // Attention scores (shared mask src/causal_mask.h: bidirectional
            // decision default, byte-identical with LM off; LM-only causal
            // when lm_path=true), softmax, out
            dim3 block_scores(16, 16);
            dim3 grid_scores((T + 15) / 16, (T + 15) / 16, B * H);
            attn_scores_kernel<<<grid_scores, block_scores,
                                 (size_t)2 * 16 * (dh + 1) * sizeof(float)>>>(d_q_, d_k_, d_scores_,
                                                              d_lens_, B, T, H, dh,
                                                              window,
                                                              lm_path ? 1 : 0);
            dim3 grid_softmax(T, B * H);
            if (config.attn_softmax_par) {
                // pod-throughput v1 Fix 2 (opt-in): 256-thread bit-identical
                // row softmax (see kernel contract above).
                softmax_forward_par_kernel<<<grid_softmax, 256>>>(
                    d_scores_, d_probs_, d_lens_, B, T, H);
            } else {
                softmax_forward_kernel<<<grid_softmax, 1>>>(d_scores_, d_probs_, d_lens_,
                                                            B, T, H);
            }
            dim3 grid_attnout((dh + 63) / 64, T, B * H);
            attn_out_kernel<<<grid_attnout, 64>>>(d_probs_, d_v_act_, d_attn_out_,
                                                  B, T, H, dh);
            } else {
                // Gem 4 frontier: causal selective diagonal SSM replaces the
                // whole attention sublayer (no q/k/v, no RoPE). Coefficients
                // are precomputed for ALL positions by tiled matmuls (fully
                // parallel over bt); the scan kernel is a per-thread
                // elementwise chain (register state, no syncthreads).
                //   z    = x @ W_down            [bt, r]   (W_down [d, r])
                //   Dpre = z @ U_D, b = z @ U_B, c = z @ U_C   [bt, d] (U_* [r, d])
                dim3 grid_z((SSM_R + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
                launch_matmul_forward(d_ln1_, d_params_ + off_ssm_wdown_,
                                                        d_ssm_z_, bt, d, SSM_R, grid_z, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                dim3 grid_coeff((d + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
                launch_matmul_forward(d_ssm_z_, d_params_ + off_ssm_Ud_,
                                                            d_ssm_dpre_, bt, SSM_R, d, grid_coeff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                launch_matmul_forward(d_ssm_z_, d_params_ + off_ssm_Ub_,
                                                            d_ssm_b_, bt, SSM_R, d, grid_coeff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                launch_matmul_forward(d_ssm_z_, d_params_ + off_ssm_Uc_,
                                                            d_ssm_c_, bt, SSM_R, d, grid_coeff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                ssm_scan_kernel<<<ssm_scan_launch_grid(B, d),
                                  kSsmScanBlockThreads>>>(
                                            d_ln1_, d_ssm_dpre_, d_ssm_b_, d_ssm_c_,
                                            d_params_ + off_ssm_A_[l],
                                            d_params_ + off_ssm_D_[l],
                                            d_attn_out_,
                                            train_mode ? d_ssm_h_[l] : nullptr,
                                            d_lens_, B, T, d);
            }
            if (train_mode) {
                CUDA_CHECK(cudaMemcpyAsync(d_saved_attn_out_[l], d_attn_out_,
                                           (size_t)bt * d * sizeof(float),
                                           cudaMemcpyDeviceToDevice));
            }
            // Output projection + residual
            launch_matmul_forward(d_attn_out_,
                                                          d_params_ + off_out_[l],
                                                          d_proj_, bt, d, d, grid_matmul, block_matmul, config.compute_dtype, config.matmul_rb == 1);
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
            launch_matmul_forward(d_ln2_,
                                                             d_params_ + off_gate_[l],
                                                             d_gate_pre_, bt, d, ff, grid_matmul_ff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            launch_matmul_forward(d_ln2_,
                                                             d_params_ + off_up_[l],
                                                             d_up_out_, bt, d, ff, grid_matmul_ff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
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
            launch_matmul_forward(d_mlp_h_,
                                                          d_params_ + off_down_[l],
                                                          d_mlp_out_, bt, ff, d, grid_matmul, block_matmul, config.compute_dtype, config.matmul_rb == 1);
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

        if (lm_path) return;  // Option A: the LM head runs in
                              // forward_lm_head_chunks (called by the LM entry
                              // points); the decision readout tail below does
                              // not run in LM mode.

        // Experiment A: detect option lines and mean-pool value-token states
        option_pool_kernel<<<B, 128>>>(d_tokens_, d_lens_, d_ks_, d_lnfinal_,
                                       d_option_pool_, d_pool_info_, d_pool_ok_,
                                       device_roles_, a1_pool_, config.decide_id,
                                       B, T, d, k_max);

        // Readout head: pooled probit quadrature aggregation (loop14 combo),
        // [DECIDE] -> W_head softmax fallback (unchanged). The logits buffer
        // holds logP_k for pooled examples.
        size_t smem_head = ((size_t)d + 6 * (size_t)k_max
                            + (size_t)k_max * (PROBIT_G + 1)) * sizeof(float);
        head_forward_kernel<<<B, 128, smem_head>>>(
            d_lnfinal_, d_tokens_, d_lens_, d_ks_, config.decide_id,
            d_params_ + off_head_, d_option_pool_, d_pool_ok_,
            d_params_ + off_mu_, d_params_ + off_tau_,
            d_targets_, config.brier_aux,
            d_logits_, d_probs_head_, d_decide_pos_, d_found_,
            d_dlogits_, d_ex_nll_, d_ex_brier_, B, T, d, k_max,
            train_mode ? 1 : 0);
    }

    // -------------------------------------------------------------------------
    // Option A LM head chunks (lm_mode=1 only). Chunk-sequential, stream-
    // ordered launches in ascending position order over the bounded
    // [kLmChunkPos, V] scratch; deterministic fixed-order reductions (no
    // atomicAdd). Requires the trunk forward to have run (d_lnfinal_ valid)
    // and the predicted-position list uploaded to d_lm_positions_.
    // -------------------------------------------------------------------------
    void forward_lm_head_chunks(int P) {
        if (config.lm_head_tiled) {
            forward_lm_head_chunks_tiled(P);
            return;
        }
        const int d = config.d_model, V = config.vocab_size;
        const float* W = d_params_ + off_lm_head_;
        for (int base = 0; base < P; base += kLmChunkPos) {
            const int chunk_len = std::min(kLmChunkPos, P - base);
            lm_forward_chunk_kernel<<<chunk_len, kLmBlock>>>(
                d_lnfinal_, d_tokens_, d_lm_positions_, P, base, W, d, V,
                config.pad_id, config.unk_id, d_lm_rows_, d_lm_lse_,
                d_lm_ce_, d_lm_err_);
        }
        lm_loss_reduce_kernel<<<1, kLmBlock>>>(d_lm_ce_, P, d_lm_out_);
    }

    // pod-throughput v1 Fix 1 (opt-in): tiled LM head forward chunks. See the
    // kernel block above for the bit-identity contract. Chunk-sequential,
    // stream-ordered launches in ascending position order over the bounded
    // [kLmTiledChunkPos, V] scratch (same bounded-scratch strategy as the
    // incumbent; never a batch-wide [P, V] materialization).
    void forward_lm_head_chunks_tiled(int P) {
        const int d = config.d_model, V = config.vocab_size;
        const float* W = d_params_ + off_lm_head_;
        const dim3 block_matmul(TILE, TILE);
        for (int base = 0; base < P; base += kLmTiledChunkPos) {
            const int chunk_len = std::min(kLmTiledChunkPos, P - base);
            lm_gather_rows_kernel<<<(chunk_len * d + 255) / 256, 256>>>(
                d_lnfinal_, d_lm_positions_, P, base, chunk_len,
                d_lm_gathered_, d);
            const dim3 grid_logits((V + TILE - 1) / TILE,
                                   (chunk_len + TILE - 1) / TILE);
            // FP32 path forced (use_bf16 must stay off here: bf16 WMMA would
            // change the numerics; compute_dtype fp32 runs take this path).
            matmul_kernel<<<grid_logits, block_matmul>>>(
                d_lm_gathered_, W, d_lm_rows_, chunk_len, d, V);
            lm_row_stats_kernel<<<chunk_len, 256>>>(
                d_lm_rows_, d_tokens_, d_lm_positions_, P, base, chunk_len,
                V, config.pad_id, config.unk_id, d_lm_lse_, d_lm_ce_,
                d_lm_err_);
        }
        lm_loss_reduce_kernel<<<1, kLmBlock>>>(d_lm_ce_, P, d_lm_out_);
    }

    // LM head backward: scaled softmax gradient g, hidden gradient dH into
    // d_g_lnfinal_ (consumed by the final RMSNorm backward in backward() —
    // the LM hidden gradient is accumulated BEFORE it runs), and dW_lm into
    // d_grads_ + off_lm_head_. The decision-head backward does NOT run in LM
    // mode. d_lnfinal_ is read here and is never written by the LM backward
    // or by backward()'s trunk section (lifetime documented on the kernels).
    void lm_head_backward_chunks(int P, float inv_m) {
        if (config.lm_head_tiled) {
            lm_head_backward_chunks_tiled(P, inv_m);
            return;
        }
        const int d = config.d_model, V = config.vocab_size;
        const float* W = d_params_ + off_lm_head_;
        float* dW = d_grads_ + off_lm_head_;
        for (int base = 0; base < P; base += kLmChunkPos) {
            const int chunk_len = std::min(kLmChunkPos, P - base);
            lm_backward_chunk_kernel<<<chunk_len, kLmBlock>>>(
                d_lnfinal_, d_tokens_, d_lm_positions_, P, base, W,
                d_lm_lse_, d, V, config.pad_id, config.unk_id, inv_m,
                d_lm_rows_, d_g_lnfinal_, d_lm_err_);
            const int dw_elems = d * V;
            lm_dw_chunk_kernel<<<(dw_elems + 255) / 256, 256>>>(
                d_lnfinal_, d_lm_positions_, P, base, chunk_len,
                d_lm_rows_, dW, d, V);
        }
    }

    // pod-throughput v1 Fix 1 (opt-in): tiled LM head backward chunks. Same
    // bit-identity contract as the forward; dW chunks remain separate
    // stream-ordered launches in ascending base (global position-ascending
    // accumulation, no atomicAdd), dH is scatter-assigned into the zeroed
    // d_g_lnfinal_ at unique positions before the final RMSNorm backward
    // consumes it (same lifetime as the incumbent).
    void lm_head_backward_chunks_tiled(int P, float inv_m) {
        const int d = config.d_model, V = config.vocab_size;
        const float* W = d_params_ + off_lm_head_;
        float* dW = d_grads_ + off_lm_head_;
        const dim3 block_matmul(TILE, TILE);
        for (int base = 0; base < P; base += kLmTiledChunkPos) {
            const int chunk_len = std::min(kLmTiledChunkPos, P - base);
            lm_gather_rows_kernel<<<(chunk_len * d + 255) / 256, 256>>>(
                d_lnfinal_, d_lm_positions_, P, base, chunk_len,
                d_lm_gathered_, d);
            const dim3 grid_logits((V + TILE - 1) / TILE,
                                   (chunk_len + TILE - 1) / TILE);
            // Recompute the logits row with the same kernel/order as the
            // forward (bit-identical recompute, as the incumbent does).
            matmul_kernel<<<grid_logits, block_matmul>>>(
                d_lm_gathered_, W, d_lm_rows_, chunk_len, d, V);
            lm_g_form_kernel<<<chunk_len, 256>>>(
                d_lm_rows_, d_tokens_, d_lm_positions_, P, base, chunk_len,
                d_lm_lse_, V, config.pad_id, config.unk_id, inv_m,
                d_lm_err_);
            const dim3 grid_dh((d + TILE - 1) / TILE,
                               (chunk_len + TILE - 1) / TILE);
            lm_dh_matmul_kernel<<<grid_dh, block_matmul>>>(
                d_lm_rows_, W, d_lm_dh_, chunk_len, d, V);
            lm_scatter_dh_kernel<<<(chunk_len * d + 255) / 256, 256>>>(
                d_lm_positions_, P, base, chunk_len, d_lm_dh_,
                d_g_lnfinal_, d);
            const dim3 grid_dw((V + TILE - 1) / TILE,
                               (d + TILE - 1) / TILE);
            lm_dw_matmul_kernel<<<grid_dw, block_matmul>>>(
                d_lm_gathered_, d_lm_rows_, dW, chunk_len, d, V);
        }
    }

    // -------------------------------------------------------------------------
    // Option A LM entry points (lm_mode=1 only; R2 separate fail-closed path,
    // distinct from the decision entry points). Host-side validation is
    // fail-closed (exit on any violation); the device re-validates labels
    // (defense in depth) and the host fails closed on the device error flag.
    // -------------------------------------------------------------------------

    // Host-side LM input validation + predicted-position list build.
    // Fail-closed on: lens range, token range (full batch incl. padding),
    // PAD-right structure, PAD/UNK/out-of-range labels at predicted
    // positions, zero-predicted batches (lm_data::build_lm_positions) —
    // unless config.lm_allow_zero_predicted=1 (explicit opt-in), where a
    // valid all-len<2 batch returns an EMPTY position list after every row
    // was still visited and validated here. Then
    // the narrow grammar gate (lm_data::lm_span_guard_row_allowed with
    // lm_mode_active=true) bypasses ONLY the decision-span grammar check —
    // validate_sequence_spans ignores its k argument (passed 0; no ks are
    // fabricated or read) — while every token/length/PAD-right/label check
    // above remains active. Does NOT read targets, outcomes, or [DECIDE].
    void validate_lm_inputs(const uint16_t* tokens, const int32_t* lens,
                            int B, int T, std::vector<int32_t>& positions) {
        if (!role_image_) {
            std::fprintf(stderr, "model error: missing initialized option role image\n");
            std::exit(1);
        }
        try {
            lm_data::build_lm_positions(tokens, lens, B, T, config.vocab_size,
                                        config.pad_id, config.unk_id, positions,
                                        /*allow_zero_predicted=*/
                                        config.lm_allow_zero_predicted != 0);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "model error: %s\n", e.what());
            std::exit(1);
        }
        for (int b = 0; b < B; b++) {
            std::string error;
            bool bypassed = false;
            if (!lm_data::lm_span_guard_row_allowed(
                    role_image_->view, tokens + (size_t)b * T, lens[b],
                    /*k=*/0, /*lm_mode_active=*/true, &error, &bypassed)) {
                std::fprintf(stderr,
                             "model error: example %d rejected by the LM span gate: %s\n",
                             b, error.c_str());
                std::exit(1);
            }
            if (bypassed && !lm_span_bypassed_warned_) {
                lm_span_bypassed_warned_ = true;
                std::fprintf(stderr,
                             "model diagnostic: LM mode bypasses ONLY the decision-span "
                             "grammar check for example %d (%s); token/length/PAD-right/"
                             "label checks remain active\n",
                             b, error.c_str());
            }
        }
    }

    // pod-throughput v1 Fix 3: host counting-sort CSR over the valid
    // positions (token -> ascending flat-position list). Lists are filled in
    // pos-ascending order, so the device accumulation order per (tok, i)
    // element is identical to the incumbent full-scan embed_backward_kernel
    // (which skips non-matching/padding positions without adding). Called only
    // after validate_lm_inputs, so every token is in [0, V).
    void build_embed_csr(const uint16_t* tokens, const int32_t* lens, int B,
                         int T) {
        const int V = config.vocab_size;
        const int bt = B * T;
        h_csr_offsets_.assign((size_t)V + 1, 0);
        h_csr_positions_.assign((size_t)bt, 0);
        int n_valid = 0;
        for (int b = 0; b < B; b++) {
            const int len = lens[b];
            for (int t = 0; t < len; t++) {
                const int tok = (int)tokens[(size_t)b * T + t];
                h_csr_offsets_[(size_t)tok + 1]++;
                n_valid++;
            }
        }
        for (int tok = 0; tok < V; tok++)
            h_csr_offsets_[(size_t)tok + 1] += h_csr_offsets_[(size_t)tok];
        h_csr_cursor_.assign(h_csr_offsets_.begin(), h_csr_offsets_.end() - 1);
        for (int b = 0; b < B; b++) {
            const int len = lens[b];
            for (int t = 0; t < len; t++) {
                const int pos = b * T + t;
                const int tok = (int)tokens[(size_t)pos];
                h_csr_positions_[h_csr_cursor_[(size_t)tok]++] = pos;
            }
        }
        h_csr_valid_ = n_valid;
    }

    // Common LM entry prologue: mode gate, host validation, capacity, input
    // + position uploads, error-flag reset, trunk forward. Returns P.
    // Opt-in zero-predicted batch (config.lm_allow_zero_predicted=1 only):
    // every row was visited and validated by validate_lm_inputs above, the
    // position list is legitimately empty, and the entry SKIPS capacity,
    // uploads, and the trunk forward entirely, returning P=0 so the caller
    // reports a zero contribution (loss 0 / predicted 0) without any
    // forward/backward work. Default-off: build_lm_positions already failed
    // closed on an empty list, so P==0 is unreachable without the opt-in
    // (defense-in-depth gate below fails closed if it ever happened).
    int lm_entry_prologue(const uint16_t* tokens, const int32_t* lens,
                          int B, int T, bool train_mode) {
        std::string gate_err;
        if (!lm_entry_allowed(lm_mode_, &gate_err)) {
            std::fprintf(stderr, "model error: %s\n", gate_err.c_str());
            std::exit(1);
        }
        if (config.role_row_fallback != 0) {
            std::fprintf(stderr,
                         "model error: %s is infer-only; the LM train entry "
                         "hard-rejects it\n",
                         kRoleRowFallbackFlag);
            std::exit(1);
        }
        std::vector<int32_t> positions;
        validate_lm_inputs(tokens, lens, B, T, positions);
        const int P = (int)positions.size();
        if (P == 0) {
            if (config.lm_allow_zero_predicted == 0) {
                std::fprintf(stderr,
                             "model error: zero predicted positions reached the "
                             "LM entry prologue without the "
                             "lm_allow_zero_predicted opt-in (fail closed)\n");
                std::exit(1);
            }
            return 0;
        }
        ensure_capacity(B, T);
        CUDA_CHECK(cudaMemcpyAsync(d_lm_positions_, positions.data(),
                                   (size_t)P * sizeof(int32_t),
                                   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemsetAsync(d_lm_err_, 0, sizeof(int32_t)));
        if (config.embed_bwd_csr) {
            // pod-throughput v1 Fix 3 (opt-in): build + upload the embed
            // backward CSR for this batch (consumed by backward()'s embed
            // scatter when lm_path=true).
            build_embed_csr(tokens, lens, B, T);
            CUDA_CHECK(cudaMemcpyAsync(d_csr_offsets_, h_csr_offsets_.data(),
                                       ((size_t)config.vocab_size + 1) *
                                           sizeof(int32_t),
                                       cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_csr_positions_, h_csr_positions_.data(),
                                       (size_t)h_csr_valid_ * sizeof(int32_t),
                                       cudaMemcpyHostToDevice));
        }
        forward(tokens, lens, nullptr, nullptr, B, T, train_mode,
                /*lm_path=*/true);
        return P;
    }

    // Common LM entry epilogue: loss reduce output + device error flag back
    // to host, synchronize, fail closed on the device flag. Callers run
    // forward_lm_head_chunks(P) before this (and backward() between the
    // chunks and this epilogue in the train entry).
    LmBatchResult lm_entry_epilogue(int P) {
        float h_sum = 0.0f;
        int32_t h_err = 0;
        CUDA_CHECK(cudaMemcpyAsync(&h_sum, d_lm_out_, sizeof(float),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(&h_err, d_lm_err_, sizeof(int32_t),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaDeviceSynchronize());
        if (h_err != 0) {
            std::fprintf(stderr,
                         "model error: device-side LM label validity check failed "
                         "(host pre-validation passed; fail closed)\n");
            std::exit(1);
        }
        LmBatchResult r;
        r.loss_sum = (double)h_sum;
        r.predicted = (int64_t)P;
        return r;
    }

    LmBatchResult train_lm_batch(const uint16_t* tokens, const int32_t* lens,
                                 int batch, int seq_len) override {
        const int B = batch, T = seq_len;
        const int P = lm_entry_prologue(tokens, lens, B, T, /*train_mode=*/true);
        if (P == 0) {
            // Opt-in zero-position draw: validated above, no forward/backward
            // ran; report the zero contribution (the driver counts the
            // scheduled step and skips the optimizer for this draw).
            return LmBatchResult{};
        }
        forward_lm_head_chunks(P);  // per-position lse/CE + batch loss reduce
        // Token-weighted gradient scale: inv_m = 1/M folded into g at
        // formation (predeclared device order; the host reference scales the
        // accumulated double sum once — difference inside the predeclared
        // probe tolerance). The LM head backward writes dH into d_g_lnfinal_
        // BEFORE the final RMSNorm backward inside backward().
        backward(B, T, /*lm_path=*/true, P, 1.0f / (float)P);
        return lm_entry_epilogue(P);
    }

    LmBatchResult eval_lm_nll(const uint16_t* tokens, const int32_t* lens,
                              int batch, int seq_len) override {
        const int B = batch, T = seq_len;
        const int P = lm_entry_prologue(tokens, lens, B, T, /*train_mode=*/false);
        if (P == 0) {
            // Opt-in zero-predicted batch: every row validated, zero
            // contribution to both the loss numerator and the denominator.
            return LmBatchResult{};
        }
        forward_lm_head_chunks(P);
        return lm_entry_epilogue(P);
    }

    // Gradient-accumulation entry points (lead assignment
    // private/lead-production-code-b42758c, Track A; see src/grad_accum.h for
    // the full derivation). Opt-in --grad-accum N>1 only; never called on the
    // default path.
    //
    // train_lm_batch_accum: identical prologue/forward/epilogue to
    // train_lm_batch, but backward() receives inv_m = 1.0f (raw unscaled
    // gradient sums) instead of 1.0f/P. Every d_grads_ writer already
    // accumulates with += semantics (single writer per element, deterministic
    // fixed order, no atomicAdd — see the contract on
    // matmul_backward_b_accum_kernel and the header comment at the top of
    // this file), so repeated calls between zero_grad() calls accumulate
    // across the window. The caller applies the token-weighted scale once via
    // scale_grads(1/P_total) before step().
    LmBatchResult train_lm_batch_accum(const uint16_t* tokens,
                                       const int32_t* lens,
                                       int batch, int seq_len) override {
        const int B = batch, T = seq_len;
        const int P = lm_entry_prologue(tokens, lens, B, T, /*train_mode=*/true);
        if (P == 0) {
            // Opt-in zero-position microbatch: validated above, no
            // forward/backward ran; report the zero contribution. The RNG
            // draw was already consumed by the driver before this call.
            return LmBatchResult{};
        }
        forward_lm_head_chunks(P);
        // Raw gradient accumulation: inv_m = 1.0f (NOT 1/P). The window
        // scale 1/P_total is applied once by the caller via scale_grads()
        // after all microbatches — see src/grad_accum.h.
        backward(B, T, /*lm_path=*/true, P, 1.0f);
        return lm_entry_epilogue(P);
    }

    // scale_grads: multiply every d_grads_ element by factor on device using
    // the existing scale_kernel (same kernel the Muon weight-decay path
    // uses). Called exactly once per accumulation window after all
    // microbatches and before step(). Synchronizes so the subsequent step()
    // reads the scaled values (stream-ordered anyway, but the host may read
    // ab_state_sha256("grads") between scale and step in A/B contexts).
    void scale_grads(float factor) override {
        scale_kernel<<<(num_params + 255) / 256, 256>>>(d_grads_, num_params,
                                                        factor);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    // -------------------------------------------------------------------------
    // Backward pass (device). All reductions deterministic (no atomicAdd).
    // lm_path=true (Option A, lm_mode=1 only) replaces the decision-head
    // backward with the LM head backward (g + dH into d_g_lnfinal_ before the
    // final RMSNorm backward, dW_lm into d_grads_ + off_lm_head_); the trunk
    // backward below is shared and unchanged. Default false is the unchanged
    // incumbent decision path.
    // -------------------------------------------------------------------------
    void backward(int B, int T, bool lm_path = false, int P = 0,
                  float inv_m = 0.0f) {
        int d = config.d_model, H = config.n_heads, dh = config.d_head();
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
        if (lm_path) {
            // Option A LM head backward (the decision-head backward does NOT
            // run in LM mode): scaled softmax gradient g, hidden gradient dH
            // ASSIGNED into the zeroed d_g_lnfinal_ at the unique predicted
            // positions (accumulated BEFORE the final RMSNorm backward below
            // consumes it), and dW_lm accumulated into d_grads_ +
            // off_lm_head_ with deterministic chunk-sequential fixed-order
            // reductions (no atomicAdd).
            lm_head_backward_chunks(P, inv_m);
        } else {
            head_backward_dh_kernel<<<(B * d + 255) / 256, block256>>>(
                d_params_ + off_head_, d_decide_pos_, d_pool_ok_, d_dlogits_,
                d_g_lnfinal_, B, T, d, k_max);
            head_backward_dw_kernel<<<(d * k_max + 255) / 256, block256>>>(
                d_lnfinal_, d_decide_pos_, d_pool_ok_, d_dlogits_,
                d_grads_ + off_head_, B, T, d, k_max);
            // Loop14 combo: pooled probit backward (stage 1: dmu/draw from
            // dlogits; stage 2: value-token scatter; stage 3: shared-map grads)
            size_t smem_probit_bwd = (6 * (size_t)k_max
                                      + 2 * (size_t)k_max * (PROBIT_G + 1)
                                      + (size_t)(PROBIT_G + 1)) * sizeof(float);
            probit_pool_backward_kernel<<<B, 128, smem_probit_bwd>>>(
                d_option_pool_, d_pool_ok_, d_ks_,
                d_params_ + off_mu_, d_params_ + off_tau_, d_dlogits_,
                d_dmu_, d_draw_, B, d, k_max);
            option_pool_backward_dh_kernel<<<(B * k_max * d + 255) / 256, block256>>>(
                d_tokens_, d_pool_ok_, d_ks_, d_pool_info_, d_dmu_, d_draw_,
                d_params_ + off_mu_, d_params_ + off_tau_, d_g_lnfinal_,
                device_roles_, a1_pool_, B, T, d, k_max);
            option_pool_backward_dw_kernel<<<(d + 255) / 256, block256>>>(
                d_option_pool_, d_pool_ok_, d_ks_, d_dmu_, d_draw_,
                d_grads_ + off_mu_, d_grads_ + off_tau_, B, d, k_max);
        }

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
            launch_matmul_backward_a(d_g_x_, d_params_ + off_down_[l], d_g_mlp_h_, bt, ff, d, grid_mba_ff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            // d_Wdown += mlp_h^T @ d_g_x_   (mbb: m=bt, k=ff, n=d)
            dim3 grid_mbb_down((d + TILE - 1) / TILE, (ff + TILE - 1) / TILE);
            launch_matmul_backward_b(d_mlp_h_, d_g_x_, d_grads_ + off_down_[l], bt, ff, d, grid_mbb_down, block_matmul, config.compute_dtype, config.matmul_rb == 1);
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
            launch_matmul_backward_a(d_g_gate_pre_, d_params_ + off_gate_[l], d_g_ln2_, bt, d, ff, grid_mba_d, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            launch_matmul_backward_a(d_g_up_out_, d_params_ + off_up_[l], d_g_ln2_b_, bt, d, ff, grid_mba_d, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln2_, d_g_ln2_b_,
                                                          d_g_ln2_, n_elements);
            // d_Wgate/d_Wup += ln2^T @ d_gate_pre / d_up_out  (mbb: m=bt,k=d,n=ff)
            dim3 grid_mbb_ff((ff + TILE - 1) / TILE, (d + TILE - 1) / TILE);
            launch_matmul_backward_b(d_saved_ln2_[l], d_g_gate_pre_, d_grads_ + off_gate_[l], bt, d, ff, grid_mbb_ff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            launch_matmul_backward_b(d_saved_ln2_[l], d_g_up_out_, d_grads_ + off_up_[l], bt, d, ff, grid_mbb_ff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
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
            launch_matmul_backward_a(d_g_xmid_, d_params_ + off_out_[l], d_g_attn_out_, bt, d, d, grid_mba_d, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            dim3 grid_mbb_dd((d + TILE - 1) / TILE, (d + TILE - 1) / TILE);
            launch_matmul_backward_b(d_saved_attn_out_[l], d_g_xmid_, d_grads_ + off_out_[l], bt, d, d, grid_mbb_dd, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            // Recompute this layer's probs (same kernels/inputs/shared mask as
            // forward -> bit-identical), then attention backward
            int window = layer_window(l);
            if (window == -1) {
            dim3 block_scores(16, 16);
            dim3 grid_scores((T + 15) / 16, (T + 15) / 16, B * H);
            attn_scores_kernel<<<grid_scores, block_scores,
                                 (size_t)2 * 16 * (dh + 1) * sizeof(float)>>>(
                d_saved_q_[l], d_saved_k_[l], d_scores_, d_lens_, B, T, H, dh, window,
                lm_path ? 1 : 0);
            dim3 grid_softmax(T, B * H);
            if (config.attn_softmax_par) {
                softmax_forward_par_kernel<<<grid_softmax, 256>>>(
                    d_scores_, d_probs_, d_lens_, B, T, H);
            } else {
                softmax_forward_kernel<<<grid_softmax, 1>>>(d_scores_, d_probs_, d_lens_,
                                                            B, T, H);
            }
            // P7: 16x16 tiled launch (see kernel comment); shared memory 2*16*(dh+1) floats.
            dim3 grid_dprobs((T + 15) / 16, (T + 15) / 16, B * H);
            dim3 block_dprobs(16, 16);
            attn_dprobs_kernel<<<grid_dprobs, block_dprobs,
                                 (size_t)2 * 16 * (dh + 1) * sizeof(float)>>>(
                d_g_attn_out_, d_saved_v_[l], d_g_probs_, B, T, H, dh);
            if (config.attn_softmax_par) {
                softmax_backward_par_kernel<<<grid_softmax, 256>>>(
                    d_probs_, d_g_probs_, d_g_scores_, B, T, H);
            } else {
                softmax_backward_kernel<<<grid_softmax, 1>>>(d_probs_, d_g_probs_,
                                                             d_g_scores_, B, T, H);
            }
            attn_dv_kernel<<<(n_elements + 255) / 256, block256>>>(
                d_probs_, d_g_attn_out_, d_g_v_, B, T, H, dh);
            attn_dk_kernel<<<(n_elements + 255) / 256, block256>>>(
                d_g_scores_, d_saved_q_[l], d_g_k_, B, T, H, dh, attn_scale);
            attn_dq_kernel<<<(n_elements + 255) / 256, block256>>>(
                d_g_scores_, d_saved_k_[l], d_g_q_, B, T, H, dh, attn_scale);
            // RoPE backward (inverse rotation) on d_q, d_k
            int rope_total = bt * d / 2;
            rope_kernel<<<(rope_total + 255) / 256, block256>>>(d_g_q_, d_g_k_, B, T,
                                                                H, dh, -1.0f);
            // d_ln1 = d_q @ Wq^T + d_k @ Wk^T + d_v @ Wv^T
            launch_matmul_backward_a(d_g_q_, d_params_ + off_q_[l], d_g_ln1_, bt, d, d, grid_mba_d, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            launch_matmul_backward_a(d_g_k_, d_params_ + off_k_[l], d_g_ln1_b_, bt, d, d, grid_mba_d, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln1_, d_g_ln1_b_,
                                                          d_g_ln1_, n_elements);
            launch_matmul_backward_a(d_g_v_, d_params_ + off_v_[l], d_g_ln1_b_, bt, d, d, grid_mba_d, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln1_, d_g_ln1_b_,
                                                          d_g_ln1_, n_elements);
            // d_Wq/d_Wk/d_Wv += ln1^T @ d_q/d_k/d_v
            launch_matmul_backward_b(d_saved_ln1_[l], d_g_q_, d_grads_ + off_q_[l], bt, d, d, grid_mbb_dd, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            launch_matmul_backward_b(d_saved_ln1_[l], d_g_k_, d_grads_ + off_k_[l], bt, d, d, grid_mbb_dd, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            launch_matmul_backward_b(d_saved_ln1_[l], d_g_v_, d_grads_ + off_v_[l], bt, d, d, grid_mbb_dd, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            } else {
                // Gem 4 frontier: SSM backward. Recompute coefficients from
                // saved ln1 (same matmuls as forward -> bit-identical), then
                // the reverse scan (writes d_x ASSIGNED into d_g_ln1_, plus
                // coefficient grads), then the matmul backward chain for the
                // shared low-rank maps and W_down.
                dim3 grid_z((SSM_R + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
                launch_matmul_forward(d_saved_ln1_[l],
                                                        d_params_ + off_ssm_wdown_,
                                                        d_ssm_z_, bt, d, SSM_R, grid_z, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                dim3 grid_coeff((d + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
                launch_matmul_forward(d_ssm_z_, d_params_ + off_ssm_Ud_,
                                                            d_ssm_dpre_, bt, SSM_R, d, grid_coeff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                launch_matmul_forward(d_ssm_z_, d_params_ + off_ssm_Ub_,
                                                            d_ssm_b_, bt, SSM_R, d, grid_coeff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                launch_matmul_forward(d_ssm_z_, d_params_ + off_ssm_Uc_,
                                                            d_ssm_c_, bt, SSM_R, d, grid_coeff, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                ssm_scan_backward_kernel<<<ssm_scan_launch_grid(B, d),
                                           kSsmScanBlockThreads>>>(
                    d_saved_ln1_[l], d_ssm_dpre_, d_ssm_b_, d_ssm_c_,
                    d_params_ + off_ssm_A_[l], d_params_ + off_ssm_D_[l],
                    d_g_attn_out_, d_ssm_h_[l], d_lens_,
                    d_g_ln1_, d_ssm_ddpre_, d_ssm_db_, d_ssm_dc_,
                    d_ssm_apart_, d_ssm_dpart_,
                    B, T, d);
                // Two-stage deterministic A/D reduction: per-example partials
                // (unique writer per slot) + single-block fixed-order reduce.
                ssm_ad_reduce_kernel<<<1, block256>>>(d_ssm_apart_,
                                                      d_grads_ + off_ssm_A_[l], B, d);
                ssm_ad_reduce_kernel<<<1, block256>>>(d_ssm_dpart_,
                                                      d_grads_ + off_ssm_D_[l], B, d);
                // d_z = d_Dpre @ U_D^T + d_b @ U_B^T + d_c @ U_C^T   [bt, r]
                dim3 grid_mba_r((SSM_R + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
                launch_matmul_backward_a(d_ssm_ddpre_, d_params_ + off_ssm_Ud_, d_ssm_dz_, bt, SSM_R, d, grid_mba_r, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                launch_matmul_backward_a(d_ssm_db_, d_params_ + off_ssm_Ub_, d_ssm_dzb_, bt, SSM_R, d, grid_mba_r, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                add_kernel<<<(bt * SSM_R + 255) / 256, 256>>>(d_ssm_dz_, d_ssm_dzb_,
                                                              d_ssm_dz_, bt * SSM_R);
                launch_matmul_backward_a(d_ssm_dc_, d_params_ + off_ssm_Uc_, d_ssm_dzb_, bt, SSM_R, d, grid_mba_r, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                add_kernel<<<(bt * SSM_R + 255) / 256, 256>>>(d_ssm_dz_, d_ssm_dzb_,
                                                              d_ssm_dz_, bt * SSM_R);
                // d_U_D/U_B/U_C += z^T @ d_Dpre/d_b/d_c (shared maps: +=
                // accumulates over the scan layers in fixed descending order)
                dim3 grid_mbb_rd((d + TILE - 1) / TILE, (SSM_R + TILE - 1) / TILE);
                launch_matmul_backward_b(d_ssm_z_, d_ssm_ddpre_, d_grads_ + off_ssm_Ud_, bt, SSM_R, d, grid_mbb_rd, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                launch_matmul_backward_b(d_ssm_z_, d_ssm_db_, d_grads_ + off_ssm_Ub_, bt, SSM_R, d, grid_mbb_rd, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                launch_matmul_backward_b(d_ssm_z_, d_ssm_dc_, d_grads_ + off_ssm_Uc_, bt, SSM_R, d, grid_mbb_rd, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                // d_x += d_z @ W_down^T (added into the scan-assigned d_g_ln1_)
                launch_matmul_backward_a(d_ssm_dz_, d_params_ + off_ssm_wdown_, d_g_ln1_b_, bt, d, SSM_R, grid_mba_d, block_matmul, config.compute_dtype, config.matmul_rb == 1);
                add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln1_, d_g_ln1_b_,
                                                              d_g_ln1_, n_elements);
                // d_W_down += x^T @ d_z
                dim3 grid_mbb_dr((SSM_R + TILE - 1) / TILE, (d + TILE - 1) / TILE);
                launch_matmul_backward_b(d_saved_ln1_[l], d_ssm_dz_, d_grads_ + off_ssm_wdown_, bt, d, SSM_R, grid_mbb_dr, block_matmul, config.compute_dtype, config.matmul_rb == 1);
            }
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
        if (config.embed_bwd_csr && lm_path) {
            // pod-throughput v1 Fix 3 (opt-in, LM path only): host-built CSR
            // (lm_entry_prologue); identical per-element accumulation order.
            embed_backward_csr_kernel<<<V, block256>>>(d_csr_offsets_,
                d_csr_positions_, d_g_x_, d_grads_ + off_tok_emb_, V, d);
        } else {
            embed_backward_kernel<<<V, block256>>>(d_tokens_, d_lens_, d_g_x_,
                                                   d_grads_ + off_tok_emb_, B, T, d, V);
        }
    }

    // -------------------------------------------------------------------------
    // v2 interface
    // -------------------------------------------------------------------------

    BatchResult train_batch(const uint16_t* tokens, const int32_t* lens,
                            const int32_t* ks, const float* targets,
                            int batch, int seq_len) override {
        int B = batch, T = seq_len;
        // Option A mode gate (R2): the decision entry point hard-rejects LM
        // mode (fail closed; the LM path uses train_lm_batch instead).
        std::string gate_err;
        if (!decision_entry_allowed(lm_mode_, &gate_err)) {
            std::fprintf(stderr, "model error: %s\n", gate_err.c_str());
            std::exit(1);
        }
        // Ruling condition 1: the opt-in is infer-only. train.cpp hard-rejects
        // the flag at parse time; this exit is defense in depth so the flag
        // can never reach a training launch even if set programmatically.
        if (config.role_row_fallback != 0) {
            std::fprintf(stderr,
                         "model error: %s is infer-only; train hard-rejects it\n",
                         kRoleRowFallbackFlag);
            std::exit(1);
        }
        validate_inputs(tokens, lens, ks, B, T);
        forward(tokens, lens, ks, targets, B, T, true);
        backward(B, T);

        // Per-example values -> host, summed in fixed order (deterministic).
        std::vector<float> h_nll(B), h_brier(B);
        std::vector<int32_t> h_found(B), h_pool_ok;
        CUDA_CHECK(cudaMemcpyAsync(h_nll.data(), d_ex_nll_, B * sizeof(float),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(h_brier.data(), d_ex_brier_, B * sizeof(float),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(h_found.data(), d_found_, B * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost));
        if (!train_pool_reported_) {
            h_pool_ok.resize(B);
            CUDA_CHECK(cudaMemcpyAsync(h_pool_ok.data(), d_pool_ok_, B * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!train_pool_reported_) {
            report_pool_ok(h_pool_ok.data(), B, true);
            train_pool_reported_ = true;
        }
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
        // Option A mode gate (R2): the decision entry point hard-rejects LM
        // mode (fail closed; the LM path uses eval_lm_nll instead).
        std::string gate_err;
        if (!decision_entry_allowed(lm_mode_, &gate_err)) {
            std::fprintf(stderr, "model error: %s\n", gate_err.c_str());
            std::exit(1);
        }
        validate_inputs(tokens, lens, ks, B, T);
        forward(tokens, lens, ks, nullptr, B, T, false);
        int k_max = config.k_max;
        // Mode-aware per-row pool_ok enforcement under the opt-in
        // (od-role-a1 v2; addresses od-review-4 ff6f156 ISSUES 1-2):
        // - default-off (opt-in 0): unchanged — pool_ok is copied for the
        //   first-batch marker only and no host check runs (bit-identical).
        // - canonical a1_pool=0 (incumbent ruling condition 4): pool_ok is
        //   copied and checked for EVERY row of EVERY batch; a bypassed row
        //   that the canonical device grammar nevertheless pools (pool_ok=1)
        //   hard-exits the run. Unchanged.
        // - a1_pool=1 (new mode): pool_ok, found, and the [DECIDE] position
        //   are copied and checked for EVERY row of EVERY batch (not just
        //   the first report), and a per-batch "eval_batch_pool_ok" diagnostic
        //   is emitted for EVERY batch (all-row GPU evidence; od-review-4
        //   ISSUE 2 / lead gap closure). pool_ok=1 (complete post-SEP A1
        //   grammar plus all host K/verbatim-span/role-image guards) takes
        //   the pooled readout, which is independent of the [DECIDE] position.
        //   Under the opt-in, a pool_ok=0 fallback row reads h at the FIRST
        //   [DECIDE], so it is allowed ONLY when that position is unambiguous
        //   — found=1 at valid_len-1; an early or missing [DECIDE] hard-exits
        //   fail-closed. (Without the opt-in the incumbent no-check behavior
        //   is unchanged; the collector's all-row marker check fails closed
        //   on any non-pooled row at a1_pool=1.)
        const bool role_row_opt_in = config.role_row_fallback != 0;
        const bool a1_mode = config.a1_pool != 0;
        const bool enforce_pool_ok_zero = role_row_opt_in && !a1_mode;
        std::vector<int32_t> h_found(B), h_pool_ok, h_decide_pos;
        CUDA_CHECK(cudaMemcpyAsync(out_probs, d_probs_head_,
                                   (size_t)B * k_max * sizeof(float),
                                   cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpyAsync(h_found.data(), d_found_, B * sizeof(int32_t),
                                   cudaMemcpyDeviceToHost));
        if (!eval_pool_reported_ || role_row_opt_in || a1_mode) {
            h_pool_ok.resize(B);
            CUDA_CHECK(cudaMemcpyAsync(h_pool_ok.data(), d_pool_ok_, B * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost));
            if (role_row_opt_in && a1_mode) {
                h_decide_pos.resize(B);
                CUDA_CHECK(cudaMemcpyAsync(h_decide_pos.data(), d_decide_pos_,
                                           B * sizeof(int32_t),
                                           cudaMemcpyDeviceToHost));
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());  // contract: sync before returning
        if (enforce_pool_ok_zero) {
            for (int b = 0; b < B; b++) {
                if (h_pool_ok[b] != 0) {
                    std::fprintf(stderr,
                                 "model error: %s requires pool_ok=0 for every row; "
                                 "example %d reported pool_ok=%d (ill-defined pooled "
                                 "readout on a bypassed row)\n",
                                 kRoleRowFallbackFlag, b, (int)h_pool_ok[b]);
                    std::exit(1);
                }
            }
        } else if (role_row_opt_in && a1_mode) {
            for (int b = 0; b < B; b++) {
                if (h_pool_ok[b] != 0) continue;  // pooled readout: complete A1 grammar
                // Fallback row: the readout uses h at the FIRST [DECIDE]; allow
                // it only when that position is the final valid token.
                if (h_found[b] != 1 || h_decide_pos[b] != lens[b] - 1) {
                    std::fprintf(stderr,
                                 "model error: %s a1_pool=1 fallback row requires an "
                                 "unambiguous final [DECIDE] at valid_len-1; example %d "
                                 "reported pool_ok=0 found=%d decide_pos=%d valid_len=%d "
                                 "(early or missing [DECIDE] would read the wrong "
                                 "position)\n",
                                 kRoleRowFallbackFlag, b, (int)h_found[b],
                                 (int)h_decide_pos[b], (int)lens[b]);
                    std::exit(1);
                }
            }
        }
        if (!eval_pool_reported_) {
            report_pool_ok(h_pool_ok.data(), B, false);
            eval_pool_reported_ = true;
        }
        // All-row per-batch pool_ok evidence under a1_pool=1 (every batch,
        // not just the first report; od-review-4 ISSUE 2 / lead gap closure).
        // The incumbent first-batch "eval_pool_ok" marker above is unchanged.
        if (a1_mode) {
            int pooled = 0;
            for (int b = 0; b < B; b++) if (h_pool_ok[b] != 0) pooled++;
            std::fprintf(stderr, "model diagnostic: eval_batch_pool_ok=%d/%d\n",
                         pooled, B);
        }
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
        // Fix4: register-blocked dispatch for the NS-5 matmul-pattern kernels.
        dim3 rb_block(RB_THREADS_X, RB_THREADS_Y);
        dim3 rb_grid_rr((r + RB_BN - 1) / RB_BN, (r + RB_BM - 1) / RB_BM);
        dim3 rb_grid_rc((c + RB_BN - 1) / RB_BN, (r + RB_BM - 1) / RB_BM);

        muon_momentum_kernel<<<(n + 255) / 256, 256>>>(B, G, n, momentum);
        ns_sumsq_kernel<<<1, 256>>>(B, d_ns_norm_, n);
        muon_normalize_kernel<<<(n + 255) / 256, 256>>>(B, d_ns_w1_, d_ns_norm_,
                                                         R, C, transposed);
        float* Wcur = d_ns_w1_;
        float* Wnext = d_ns_w2_;
        for (int it = 0; it < NS_STEPS; it++) {
            if (config.matmul_rb == 1) {
                ns_gram_kernel_rb<<<rb_grid_rr, rb_block>>>(Wcur, d_ns_a_, r, c);
                matmul_kernel_rb<<<rb_grid_rr, rb_block>>>(d_ns_a_, d_ns_a_, d_ns_a2_, r, r, r);
            } else {
                ns_gram_kernel<<<grid_rr, block>>>(Wcur, d_ns_a_, r, c);
                matmul_kernel<<<grid_rr, block>>>(d_ns_a_, d_ns_a_, d_ns_a2_, r, r, r);
            }
            ns_combine_kernel<<<(r * r + 255) / 256, 256>>>(d_ns_a_, d_ns_a2_, d_ns_b_,
                                                             r * r, NS_B, NS_C);
            if (config.matmul_rb == 1) {
                matmul_kernel_rb<<<rb_grid_rc, rb_block>>>(d_ns_b_, Wcur, d_ns_t_, r, r, c);
            } else {
                matmul_kernel<<<grid_rc, block>>>(d_ns_b_, Wcur, d_ns_t_, r, r, c);
            }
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
        // Runtime-only rate: the default ModelConfig value is the incumbent
        // 0.00125f, while train.cpp may schedule it without changing checkpoints.
        const float muon_lr = config.muon_lr;
        const float muon_momentum = 0.95f;
        for (int l = 0; l < L; l++) {
            if (off_q_[l] >= 0) {  // Gem 4: scan layers have no q/k/v (-1)
                muon_step_matrix(d_params_ + off_q_[l],    d_grads_ + off_q_[l],
                                 d_m_ + off_q_[l],    d,  d,  muon_lr, muon_momentum);
                muon_step_matrix(d_params_ + off_k_[l],    d_grads_ + off_k_[l],
                                 d_m_ + off_k_[l],    d,  d,  muon_lr, muon_momentum);
                muon_step_matrix(d_params_ + off_v_[l],    d_grads_ + off_v_[l],
                                 d_m_ + off_v_[l],    d,  d,  muon_lr, muon_momentum);
            }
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
        adamw_seg(off_ln_final_, num_params - off_ln_final_);  // ln_final + head + mu + tau (loop14) + Gem4 SSM params (appended)

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void save(const std::string& path) const override {
        std::vector<float> host_params(num_params);
        const size_t payload_bytes = option_roles_detail::checked_array_bytes(
            num_params, sizeof(float), "checkpoint save");
        CUDA_CHECK(cudaMemcpy(host_params.data(), d_params_, payload_bytes,
                              cudaMemcpyDeviceToHost));
        const auto bytes = option_roles_detail::encode_checkpoint(
            checkpoint_context_from_config(config, num_params),
            host_params.data(), payload_bytes);
        write_bytes(path, bytes.data(), bytes.size());
    }

    void load(const std::string& path) override {
        auto data = read_bytes(path);
        const auto payload = option_roles_detail::decode_checkpoint(
            data, checkpoint_context_from_config(config, num_params,
                                                 config.vocab_size == 162));
        CUDA_CHECK(cudaMemcpy(d_params_, payload.data, payload.size,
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
