// model.cu — EDITABLE. This is the file the research loop modifies.
// CUDA implementation of the decision model: architecture, kernels, optimizer.
// Everything in this file is fair game for experimentation.
//
// Baseline: GPT-style transformer with learned position embeddings, RMSNorm,
// causal self-attention, SwiGLU MLP, AdamW optimizer. Simple kernels,
// not optimized. The research loop makes it faster and better.

#include "model.h"
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                     cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

// ---------------------------------------------------------------------------
// CUDA kernels — forward pass
// ---------------------------------------------------------------------------

// Embedding: out[i,d] = tok_emb[token[i],d] + pos_emb[pos[i],d]
__global__ void embed_forward_kernel(const uint8_t* tokens, const int32_t* lens,
                                     const float* tok_emb, const float* pos_emb,
                                     float* out, int B, int T, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over B*T
    int i = blockIdx.y;  // over d
    if (idx >= B * T || i >= d) return;
    int b = idx / T;
    int t = idx % T;
    if (t >= lens[b]) {
        out[idx * d + i] = 0.0f;
        return;
    }
    int tok = tokens[idx];
    out[idx * d + i] = tok_emb[tok * d + i] + pos_emb[t * d + i];
}

// RMSNorm: y[r,i] = x[r,i] / rms(x[r,:]) * w[i]
__global__ void rmsnorm_forward_kernel(const float* x, const float* w, float* y,
                                        int rows, int d) {
    int r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ float smem[];
    float* row = &smem[0];  // d floats
    const float* xr = &x[r * d];
    float* yr = &y[r * d];
    // Load row and compute sum of squares
    float ss = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        row[i] = xr[i];
        ss += xr[i] * xr[i];
    }
    // Block-wide reduction for ss
    __shared__ float ss_shared[256];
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

// Matmul: C[m,n] = A[m,k] @ B[k,n]. Simple tiled version.
#define TILE 16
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

// Attention scores: scores[b,h,t1,t2] = q[b,t1,h,:] @ k[b,t2,h,:]^T / sqrt(dh)
// With causal mask (t2 > t1 → -inf) and padding mask (t >= len → -inf)
__global__ void attn_scores_kernel(const float* q, const float* k, float* scores,
                                    const int32_t* lens, int B, int T, int H, int dh) {
    int t2 = blockIdx.x * blockDim.x + threadIdx.x;
    int t1 = blockIdx.y * blockDim.y + threadIdx.y;
    int bh = blockIdx.z;  // b * H + h
    if (t1 >= T || t2 >= T) return;
    int b = bh / H;
    int h = bh % H;
    int d = H * dh;
    int len = lens[b];
    float* s = &scores[bh * T * T];
    if (t2 > t1 || t1 >= len || t2 >= len) {
        s[t1 * T + t2] = -INFINITY;
        return;
    }
    float sum = 0.0f;
    for (int i = 0; i < dh; i++) {
        sum += q[(b * T + t1) * d + h * dh + i] * k[(b * T + t2) * d + h * dh + i];
    }
    s[t1 * T + t2] = sum / sqrtf((float)dh);
}

// Causal softmax over rows of scores[bh, T, T] → probs[bh, T, T]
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
    // Find max (only over valid causal positions)
    float maxv = -INFINITY;
    for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
        maxv = fmaxf(maxv, s[t2]);
    }
    // Exp and sum
    float sum = 0.0f;
    for (int t2 = 0; t2 < T; t2++) {
        if (t2 > t1 || t2 >= len) {
            p[t2] = 0.0f;
        } else {
            p[t2] = expf(s[t2] - maxv);
            sum += p[t2];
        }
    }
    // Normalize
    if (sum > 0.0f) {
        float inv = 1.0f / sum;
        for (int t2 = 0; t2 < T; t2++) p[t2] *= inv;
    }
}

// Attention output: out[b,t1,h,i] = sum_t2 probs[b,h,t1,t2] * v[b,t2,h,i]
__global__ void attn_out_kernel(const float* probs, const float* v, float* out,
                                 const int32_t* lens, int B, int T, int H, int dh) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;  // over dh
    int t1 = blockIdx.y;  // over T
    int bh = blockIdx.z;  // over B*H
    if (i >= dh || t1 >= T || bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int d = H * dh;
    int len = lens[b];
    if (t1 >= len) {
        out[(b * T + t1) * d + h * dh + i] = 0.0f;
        return;
    }
    const float* p = &probs[bh * T * T + t1 * T];
    float sum = 0.0f;
    for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
        sum += p[t2] * v[(b * T + t2) * d + h * dh + i];
    }
    out[(b * T + t1) * d + h * dh + i] = sum;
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

// Cross-entropy with next-token shift. Computes loss and dlogits.
// logits[b,t,:] predicts tokens[b,t+1]. Mask selects action tokens.
// Returns per-batch sums via atomicAdd.
__global__ void cross_entropy_kernel(const float* logits, const uint8_t* tokens,
                                      const uint8_t* mask, const int32_t* lens,
                                      float* dlogits, float* loss_all_sum,
                                      float* loss_action_sum, int* count_all,
                                      int* count_action, int* correct_action,
                                      int B, int T, int V) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (b >= B || t >= T - 1) return;
    int len = lens[b];
    if (t + 1 >= len) return;  // target is padding

    int target = tokens[b * T + t + 1];
    int is_action = mask[b * T + t + 1];
    const float* lg = &logits[(b * T + t) * V];
    float* dlg = &dlogits[(b * T + t) * V];

    // Softmax
    float maxv = lg[0];
    for (int v = 1; v < V; v++) maxv = fmaxf(maxv, lg[v]);
    float sum = 0.0f;
    for (int v = 0; v < V; v++) sum += expf(lg[v] - maxv);
    float log_sum = logf(sum) + maxv;
    float loss = log_sum - lg[target];

    // Gradient: softmax - onehot
    float inv_sum = 1.0f / sum;
    for (int v = 0; v < V; v++) {
        dlg[v] = expf(lg[v] - maxv) * inv_sum;
    }
    dlg[target] -= 1.0f;

    atomicAdd(loss_all_sum, loss);
    atomicAdd(count_all, 1);
    if (is_action) {
        atomicAdd(loss_action_sum, loss);
        atomicAdd(count_action, 1);
        // Accuracy
        int argmax = 0;
        for (int v = 1; v < V; v++) {
            if (lg[v] > lg[argmax]) argmax = v;
        }
        if (argmax == target) atomicAdd(correct_action, 1);
    }
}

// ---------------------------------------------------------------------------
// CUDA kernels — backward pass
// ---------------------------------------------------------------------------

// RMSNorm backward.
// dx[r,i] = rstd * (dy[r,i] * w[i] - x[r,i] * rstd^2/d * sum_j(dy[r,j]*w[j]*x[r,j]))
// dw[i] += sum_r dy[r,i] * x[r,i] * rstd
__global__ void rmsnorm_backward_kernel(const float* x, const float* w, const float* dy,
                                         float* dx, float* dw, int rows, int d) {
    int r = blockIdx.x;
    if (r >= rows) return;
    extern __shared__ float smem[];
    float* xr = &smem[0];       // d floats
    float* dyr = &smem[d];      // d floats
    __shared__ float ss_shared[256];
    __shared__ float dot_shared[256];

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

    // dot = sum_i dy[i] * w[i] * x[i]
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
        atomicAdd(&dw[i], dyr[i] * xr[i] * rstd);
    }
}

// Matmul backward A: dA[m,k] = dC[m,n] @ B[k,n]^T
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
        // B is [k,n]. Tile it as Bs[k-local][n-local] so that for this
        // thread's col (= blockIdx.x*TILE + threadIdx.x) we get
        // Bs[threadIdx.x][i] = B[col, t*TILE + i].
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

// Matmul backward B: dB[k,n] = A[m,k]^T @ dC[m,n]
__global__ void matmul_backward_b_kernel(const float* A, const float* dC, float* dB,
                                          int m, int k, int n) {
    __shared__ float As[TILE][TILE];
    __shared__ float dCs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;  // over k
    int col = blockIdx.x * TILE + threadIdx.x;  // over n
    float sum = 0.0f;
    for (int t = 0; t < (m + TILE - 1) / TILE; t++) {
        int a_row = t * TILE + threadIdx.y;
        int dc_row = t * TILE + threadIdx.y;
        // A is [m,k]. Tile it as As[m-local][k-local] so that for this
        // thread's row (= blockIdx.y*TILE + threadIdx.y) we get
        // As[i][threadIdx.y] = A[t*TILE + i, row].
        int a_col = blockIdx.y * TILE + threadIdx.x;  // k index
        As[threadIdx.y][threadIdx.x] = (a_row < m && a_col < k) ? A[a_row * k + a_col] : 0.0f;
        dCs[threadIdx.y][threadIdx.x] = (dc_row < m && col < n) ? dC[dc_row * n + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE; i++) {
            sum += As[i][threadIdx.y] * dCs[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < k && col < n) dB[row * n + col] = sum;
}

// ---------------------------------------------------------------------------
// FP16 tensor-core matmuls (nvcuda::wmma, sm_70+): FP16 inputs, FP32 accumulate.
// All parameters / activations / gradients stay FP32 in global memory; each
// block converts its A/B tiles to __half in shared memory inside the kernel,
// so the optimizer and every other kernel are untouched.
//
// Generic operation:  C[M,N] = A[M,R] @ B[R,N]
//   A global layout: row-major [M,R]        (TRANS_A = false)
//                    row-major [R,M] (A^T)  (TRANS_A = true)
//   B global layout: row-major [R,N]        (TRANS_B = false)
//                    row-major [N,R] (B^T)  (TRANS_B = true)
//   C global layout: row-major [M,N] (always)
// Tiles are staged through shared memory in the *generic* orientation, so all
// WMMA fragment loads are row_major regardless of the global layout. Edge
// tiles (M/N/R not multiples of the tile size) are zero-padded on load and
// bounds-checked on store, so arbitrary shapes are correct. On archs below
// sm_70 (no tensor cores) the kernel compiles to an FP32 fallback with the
// same math.
// ---------------------------------------------------------------------------
#define WM_STR_HELPER(x) #x
#define WM_STR(x) WM_STR_HELPER(x)
#if defined(__CUDA_ARCH__)
#pragma message("model.cu device pass compiled for sm_" WM_STR(__CUDA_ARCH__))
#if (__CUDA_ARCH__ >= 700)
#pragma message("model.cu: WMMA FP16 tensor-core path ENABLED for sm_" WM_STR(__CUDA_ARCH__))
#else
#pragma message("model.cu: WMMA FP16 tensor-core path DISABLED (needs sm_70+; rebuild with -DCMAKE_CUDA_ARCHITECTURES=75)")
#endif
#endif

// Host-side result of the arch probe (set in init()). Selects at runtime
// whether the hidden-layer matmuls launch the WMMA tensor-core kernel
// (compiled arch >= sm_70) or the original FP32 baseline kernels. Defaults to
// 0 (safe FP32 path) until init() probes.
static int g_compiled_sm = 0;

constexpr int WM_BM = 64;          // block tile along M
constexpr int WM_BN = 32;          // block tile along N
constexpr int WM_BK = 16;          // reduction step (WMMA k-dim)
constexpr int WM_SA = WM_BK + 8;   // As row stride, halves (multiple of 8)
constexpr int WM_SB = WM_BN + 8;   // Bs row stride, halves (multiple of 8)

// Shared storage: A/B half tiles during the k-loop; C float staging aliases
// them afterwards (only used once the k-loop and its final syncthreads done).
union WmmaSharedStorage {
    struct { __half a[WM_BM * WM_SA]; __half b[WM_BK * WM_SB]; } t;
    float c[WM_BM * WM_BN];
};

template <bool TRANS_A, bool TRANS_B>
__global__ void wmma_gemm_kernel(const float* __restrict__ A,
                                 const float* __restrict__ B,
                                 float* __restrict__ C,
                                 int M, int N, int R) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    // ---- tensor-core path (sm_70+) ----
    __shared__ __align__(32) WmmaSharedStorage smem;
    __half* As = smem.t.a;  // generic A tile [BM x BK], row-major, stride WM_SA
    __half* Bs = smem.t.b;  // generic B tile [BK x BN], row-major, stride WM_SB
    float* Cs = smem.c;     // C staging (aliases As/Bs; used only post-k-loop)

    const int warp = threadIdx.x >> 5;   // 0..7 (256 threads = 8 warps)
    const int warp_m = warp & 3;         // 4 warps along M (4*16 = 64 = BM)
    const int warp_n = warp >> 2;        // 2 warps along N (2*16 = 32 = BN)
    const int M0 = blockIdx.y * WM_BM;
    const int N0 = blockIdx.x * WM_BN;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
    nvcuda::wmma::fill_fragment(acc, 0.0f);

    for (int R0 = 0; R0 < R; R0 += WM_BK) {
        // Load A tile: As[i*WM_SA + j] = A_generic(M0+i, R0+j), zero-padded.
        if constexpr (!TRANS_A) {
            // global A row-major [M,R]: consecutive j are consecutive in memory
            for (int idx = threadIdx.x; idx < WM_BM * WM_BK; idx += blockDim.x) {
                int i = idx / WM_BK, j = idx % WM_BK;
                int gm = M0 + i, gr = R0 + j;
                float v = (gm < M && gr < R) ? A[(size_t)gm * R + gr] : 0.0f;
                As[i * WM_SA + j] = __float2half_rn(v);
            }
        } else {
            // global A row-major [R,M]: consecutive i are consecutive in memory
            for (int idx = threadIdx.x; idx < WM_BM * WM_BK; idx += blockDim.x) {
                int i = idx % WM_BM, j = idx / WM_BM;
                int gr = R0 + j, gm = M0 + i;
                float v = (gr < R && gm < M) ? A[(size_t)gr * M + gm] : 0.0f;
                As[i * WM_SA + j] = __float2half_rn(v);
            }
        }
        // Load B tile: Bs[i*WM_SB + j] = B_generic(R0+i, N0+j), zero-padded.
        if constexpr (!TRANS_B) {
            // global B row-major [R,N]: consecutive j are consecutive in memory
            for (int idx = threadIdx.x; idx < WM_BK * WM_BN; idx += blockDim.x) {
                int i = idx / WM_BN, j = idx % WM_BN;
                int gr = R0 + i, gn = N0 + j;
                float v = (gr < R && gn < N) ? B[(size_t)gr * N + gn] : 0.0f;
                Bs[i * WM_SB + j] = __float2half_rn(v);
            }
        } else {
            // global B row-major [N,R]: consecutive i are consecutive in memory
            for (int idx = threadIdx.x; idx < WM_BK * WM_BN; idx += blockDim.x) {
                int i = idx % WM_BK, j = idx / WM_BK;
                int gn = N0 + j, gr = R0 + i;
                float v = (gn < N && gr < R) ? B[(size_t)gn * R + gr] : 0.0f;
                Bs[i * WM_SB + j] = __float2half_rn(v);
            }
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half,
                               nvcuda::wmma::row_major> a_frag;
        nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half,
                               nvcuda::wmma::row_major> b_frag;
        nvcuda::wmma::load_matrix_sync(a_frag, As + (warp_m * 16) * WM_SA, WM_SA);
        nvcuda::wmma::load_matrix_sync(b_frag, Bs + warp_n * 16, WM_SB);
        nvcuda::wmma::mma_sync(acc, a_frag, b_frag, acc);
        __syncthreads();
    }

    const int gm0 = M0 + warp_m * 16;
    const int gn0 = N0 + warp_n * 16;
    if (M0 + WM_BM <= M && N0 + WM_BN <= N && (N & 3) == 0) {
        // Fast path: full block tile in bounds, ldm multiple of 4 -> direct store.
        nvcuda::wmma::store_matrix_sync(C + (size_t)gm0 * N + gn0, acc, N,
                                        nvcuda::wmma::mem_row_major);
    } else {
        // Edge path: stage through shared memory, then bounds-checked write.
        nvcuda::wmma::store_matrix_sync(Cs + (warp_m * 16) * WM_BN + warp_n * 16,
                                        acc, WM_BN, nvcuda::wmma::mem_row_major);
        __syncthreads();
        for (int idx = threadIdx.x; idx < WM_BM * WM_BN; idx += blockDim.x) {
            int i = idx / WM_BN, j = idx % WM_BN;
            int gm = M0 + i, gn = N0 + j;
            if (gm < M && gn < N) C[(size_t)gm * N + gn] = Cs[i * WM_BN + j];
        }
    }
#else
    // ---- FP32 fallback (pre-sm_70): identical math, no tensor cores ----
    int tid = (blockIdx.y * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
    int nthreads = gridDim.x * gridDim.y * blockDim.x;
    for (int idx = tid; idx < M * N; idx += nthreads) {
        int i = idx / N, j = idx % N;
        float sum = 0.0f;
        for (int r = 0; r < R; r++) {
            float av = TRANS_A ? A[(size_t)r * M + i] : A[(size_t)i * R + r];
            float bv = TRANS_B ? B[(size_t)j * R + r] : B[(size_t)r * N + j];
            sum += av * bv;
        }
        C[(size_t)i * N + j] = sum;
    }
#endif
}

// Launch helpers (256 threads = 8 warps; 64x32 block tile). Each dispatches at
// runtime on the probed compile arch: WMMA tensor-core kernel when the binary
// was built for sm_70+, otherwise the original FP32 baseline kernel with its
// original launch config (exact baseline behavior on pre-sm_70 builds).
// Forward: C[m,n] = A[m,k] @ B[k,n]
static inline void matmul_wmma(const float* A, const float* B, float* C,
                               int m, int k, int n) {
    if (g_compiled_sm >= 700) {
        dim3 grid((n + WM_BN - 1) / WM_BN, (m + WM_BM - 1) / WM_BM);
        wmma_gemm_kernel<false, false><<<grid, 256>>>(A, B, C, m, n, k);
    } else {
        dim3 grid((n + TILE - 1) / TILE, (m + TILE - 1) / TILE);
        matmul_kernel<<<grid, dim3(TILE, TILE)>>>(A, B, C, m, k, n);
    }
}
// Backward A: dA[m,k] = dC[m,n] @ B[k,n]^T  (B global is [k,n] = [N,R])
static inline void matmul_backward_a_wmma(const float* dC, const float* B, float* dA,
                                          int m, int k, int n) {
    if (g_compiled_sm >= 700) {
        dim3 grid((k + WM_BN - 1) / WM_BN, (m + WM_BM - 1) / WM_BM);
        wmma_gemm_kernel<false, true><<<grid, 256>>>(dC, B, dA, m, k, n);
    } else {
        dim3 grid((k + TILE - 1) / TILE, (m + TILE - 1) / TILE);
        matmul_backward_a_kernel<<<grid, dim3(TILE, TILE)>>>(dC, B, dA, m, k, n);
    }
}
// Backward B: dB[k,n] = A[m,k]^T @ dC[m,n]  (A global is [m,k] = [R,M])
static inline void matmul_backward_b_wmma(const float* A, const float* dC, float* dB,
                                          int m, int k, int n) {
    if (g_compiled_sm >= 700) {
        dim3 grid((n + WM_BN - 1) / WM_BN, (k + WM_BM - 1) / WM_BM);
        wmma_gemm_kernel<true, false><<<grid, 256>>>(A, dC, dB, k, n, m);
    } else {
        dim3 grid((n + TILE - 1) / TILE, (k + TILE - 1) / TILE);
        matmul_backward_b_kernel<<<grid, dim3(TILE, TILE)>>>(A, dC, dB, m, k, n);
    }
}

// Reports the device-pass __CUDA_ARCH__ this binary was compiled for, so the
// training log shows whether the WMMA tensor-core path is actually active.
__global__ void arch_probe_kernel(int* out) {
#if defined(__CUDA_ARCH__)
    *out = (int)__CUDA_ARCH__;
#else
    *out = 0;
#endif
}

// SiLU backward: dx[i] = dy[i] * silu'(x[i])
__global__ void silu_backward_kernel(const float* x, const float* dy, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = 1.0f / (1.0f + expf(-x[i]));
    dx[i] = dy[i] * s * (1.0f + x[i] * (1.0f - s));
}

// Softmax backward: d_scores = probs * (d_probs - sum(d_probs * probs))
__global__ void softmax_backward_kernel(const float* probs, const float* d_probs,
                                         float* d_scores, const int32_t* lens,
                                         int B, int T, int H) {
    int t1 = blockIdx.x;
    int bh = blockIdx.y;
    if (t1 >= T || bh >= B * H) return;
    int b = bh / H;
    int len = lens[b];
    if (t1 >= len) return;
    const float* p = &probs[bh * T * T + t1 * T];
    const float* dp = &d_probs[bh * T * T + t1 * T];
    float* ds = &d_scores[bh * T * T + t1 * T];
    float dot = 0.0f;
    for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
        dot += dp[t2] * p[t2];
    }
    for (int t2 = 0; t2 < T; t2++) {
        if (t2 > t1 || t2 >= len) {
            ds[t2] = 0.0f;
        } else {
            ds[t2] = p[t2] * (dp[t2] - dot);
        }
    }
}

// Attention backward: compute d_q, d_k, d_v from d_attn_out.
// Uses saved probs and q, k, v from forward pass.
__global__ void attn_backward_kernel(const float* probs, const float* q, const float* k,
                                      const float* v, const float* d_attn_out,
                                      float* d_q, float* d_k, float* d_v,
                                      const int32_t* lens, int B, int T, int H, int dh) {
    // One block per (b, h, t1). Threads over dh.
    int t1 = blockIdx.x;
    int bh = blockIdx.y;
    if (t1 >= T || bh >= B * H) return;
    int b = bh / H;
    int h = bh % H;
    int d = H * dh;
    int len = lens[b];
    if (t1 >= len) return;

    const float* p = &probs[bh * T * T + t1 * T];

    // Step 1: d_probs[t2] = sum_i d_attn_out[b,t1,h,i] * v[b,t2,h,i]
    //         d_v[b,t2,h,i] += probs[t2] * d_attn_out[b,t1,h,i]
    extern __shared__ float smem[];
    float* d_probs = &smem[0];  // T floats
    for (int t2 = threadIdx.x; t2 < T; t2 += blockDim.x) {
        d_probs[t2] = 0.0f;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        float do_val = d_attn_out[(b * T + t1) * d + h * dh + i];
        for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
            atomicAdd(&d_probs[t2], do_val * v[(b * T + t2) * d + h * dh + i]);
            atomicAdd(&d_v[(b * T + t2) * d + h * dh + i], p[t2] * do_val);
        }
    }
    __syncthreads();

    // Step 2: softmax backward → d_scores[t2] = p[t2] * (d_probs[t2] - dot)
    __shared__ float dot_shared[256];
    float dot = 0.0f;
    for (int t2 = threadIdx.x; t2 <= t1 && t2 < len; t2 += blockDim.x) {
        dot += d_probs[t2] * p[t2];
    }
    dot_shared[threadIdx.x] = dot;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) dot_shared[threadIdx.x] += dot_shared[threadIdx.x + s];
        __syncthreads();
    }
    float dot_total = dot_shared[0];

    // Step 3: d_q[b,t1,h,i] = sum_t2 d_scores[t2] * k[b,t2,h,i] / sqrt(dh)
    //         d_k[b,t2,h,i] += d_scores[t2] * q[b,t1,h,i] / sqrt(dh)
    float scale = 1.0f / sqrtf((float)dh);
    for (int i = threadIdx.x; i < dh; i += blockDim.x) {
        float dq_sum = 0.0f;
        float q_val = q[(b * T + t1) * d + h * dh + i];
        for (int t2 = 0; t2 <= t1 && t2 < len; t2++) {
            float ds = p[t2] * (d_probs[t2] - dot_total) * scale;
            dq_sum += ds * k[(b * T + t2) * d + h * dh + i];
            atomicAdd(&d_k[(b * T + t2) * d + h * dh + i], ds * q_val);
        }
        d_q[(b * T + t1) * d + h * dh + i] = dq_sum;
    }
}

// Embedding backward: scatter-add gradients into tok_emb and pos_emb.
__global__ void embed_backward_kernel(const uint8_t* tokens, const int32_t* lens,
                                       const float* dx, float* d_tok_emb, float* d_pos_emb,
                                       int B, int T, int d) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y;
    if (idx >= B * T || i >= d) return;
    int b = idx / T;
    int t = idx % T;
    if (t >= lens[b]) return;
    int tok = tokens[idx];
    float g = dx[idx * d + i];
    atomicAdd(&d_tok_emb[tok * d + i], g);
    atomicAdd(&d_pos_emb[t * d + i], g);
}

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

// ---------------------------------------------------------------------------
// CUDA Model implementation
// ---------------------------------------------------------------------------

class CudaModel : public Model {
public:
    // Device buffers
    float* d_params_ = nullptr;
    float* d_grads_ = nullptr;
    float* d_m_ = nullptr;
    float* d_v_ = nullptr;
    int adam_step_ = 0;

    // Parameter offsets (host-side, same layout as CPU)
    int off_tok_emb_, off_pos_emb_;
    std::vector<int> off_ln1_, off_q_, off_k_, off_v_, off_out_;
    std::vector<int> off_ln2_, off_gate_, off_up_, off_down_;
    int off_ln_final_, off_lm_head_;

    // Activation buffers (device)
    int max_bt_ = 0;
    int max_T_ = 0;
    float *d_embed_ = nullptr, *d_x_ = nullptr, *d_ln1_ = nullptr, *d_q_ = nullptr, *d_k_ = nullptr, *d_v_act_ = nullptr;
    float *d_scores_ = nullptr, *d_probs_ = nullptr, *d_attn_out_ = nullptr, *d_proj_ = nullptr, *d_xmid_ = nullptr, *d_ln2_ = nullptr;
    float *d_gate_pre_ = nullptr, *d_gate_act_ = nullptr, *d_up_out_ = nullptr, *d_mlp_h_ = nullptr, *d_mlp_out_ = nullptr, *d_xout_ = nullptr;
    float *d_lnfinal_ = nullptr, *d_logits_ = nullptr, *d_dlogits_ = nullptr;
    float *d_g_embed_ = nullptr, *d_g_ln1_ = nullptr, *d_g_q_ = nullptr, *d_g_k_ = nullptr, *d_g_v_ = nullptr, *d_g_scores_ = nullptr, *d_g_probs_ = nullptr;
    float *d_g_attn_out_ = nullptr, *d_g_proj_ = nullptr, *d_g_xmid_ = nullptr, *d_g_ln2_ = nullptr, *d_g_gate_pre_ = nullptr;
    float *d_g_gate_act_ = nullptr, *d_g_up_out_ = nullptr, *d_g_mlp_h_ = nullptr, *d_g_mlp_out_ = nullptr, *d_g_xout_ = nullptr, *d_g_lnfinal_ = nullptr;
    // Saved activations per layer for backward
    std::vector<float*> d_saved_x_in_, d_saved_x_mid_;
    // Loss accumulators
    float *d_loss_all_ = nullptr, *d_loss_action_ = nullptr;
    int *d_count_all_ = nullptr, *d_count_action_ = nullptr, *d_correct_action_ = nullptr;
    // Input buffers (device copy of tokens/mask/lens)
    uint8_t *d_tokens_ = nullptr, *d_mask_ = nullptr;
    int32_t *d_lens_ = nullptr;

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
        free_buf(d_embed_); free_buf(d_x_); free_buf(d_ln1_); free_buf(d_q_);
        free_buf(d_k_); free_buf(d_v_act_); free_buf(d_scores_); free_buf(d_probs_);
        free_buf(d_attn_out_); free_buf(d_proj_); free_buf(d_xmid_); free_buf(d_ln2_);
        free_buf(d_gate_pre_); free_buf(d_gate_act_); free_buf(d_up_out_);
        free_buf(d_mlp_h_); free_buf(d_mlp_out_); free_buf(d_xout_); free_buf(d_lnfinal_);
        free_buf(d_logits_); free_buf(d_dlogits_);
        free_buf(d_g_embed_); free_buf(d_g_ln1_); free_buf(d_g_q_); free_buf(d_g_k_);
        free_buf(d_g_v_); free_buf(d_g_scores_); free_buf(d_g_probs_);
        free_buf(d_g_attn_out_); free_buf(d_g_proj_); free_buf(d_g_xmid_);
        free_buf(d_g_ln2_); free_buf(d_g_gate_pre_); free_buf(d_g_gate_act_);
        free_buf(d_g_up_out_); free_buf(d_g_mlp_h_); free_buf(d_g_mlp_out_);
        free_buf(d_g_xout_); free_buf(d_g_lnfinal_);
        free_buf(d_g_x_); free_buf(d_g_ln1_b_); free_buf(d_g_ln2_b_);
        free_buf(d_g_xmid_from_ln_); free_buf(d_g_xin_from_ln_);
        free_buf(d_loss_all_); free_buf(d_loss_action_);
        for (auto p : d_saved_x_in_) cudaFree(p);
        for (auto p : d_saved_x_mid_) cudaFree(p);
        d_saved_x_in_.clear(); d_saved_x_mid_.clear();
        if (d_count_all_) { cudaFree(d_count_all_); d_count_all_ = nullptr; }
        if (d_count_action_) { cudaFree(d_count_action_); d_count_action_ = nullptr; }
        if (d_correct_action_) { cudaFree(d_correct_action_); d_correct_action_ = nullptr; }
        if (d_tokens_) { cudaFree(d_tokens_); d_tokens_ = nullptr; }
        if (d_mask_) { cudaFree(d_mask_); d_mask_ = nullptr; }
        if (d_lens_) { cudaFree(d_lens_); d_lens_ = nullptr; }
    }

    void allocate_buffer(float*& buf, size_t n) {
        if (buf) cudaFree(buf);
        CUDA_CHECK(cudaMalloc(&buf, n * sizeof(float)));
    }

    void init(const ModelConfig& cfg, uint64_t seed) override {
        config = cfg;
        num_params = cfg.num_params();
        int d = cfg.d_model, ff = cfg.d_ff, V = cfg.vocab_size;
        int T = cfg.max_seq_len, L = cfg.n_layers;

        // Compute offsets (same layout as CPU)
        int off = 0;
        off_tok_emb_ = off; off += V * d;
        off_pos_emb_ = off; off += T * d;
        off_ln1_.resize(L); off_q_.resize(L); off_k_.resize(L); off_v_.resize(L);
        off_out_.resize(L); off_ln2_.resize(L); off_gate_.resize(L);
        off_up_.resize(L); off_down_.resize(L);
        for (int l = 0; l < L; l++) {
            off_ln1_[l] = off; off += d;
            off_q_[l] = off; off += d * d;
            off_k_[l] = off; off += d * d;
            off_v_[l] = off; off += d * d;
            off_out_[l] = off; off += d * d;
            off_ln2_[l] = off; off += d;
            off_gate_[l] = off; off += d * ff;
            off_up_[l] = off; off += d * ff;
            off_down_[l] = off; off += ff * d;
        }
        off_ln_final_ = off; off += d;
        off_lm_head_ = off; off += d * V;

        // Initialize parameters on host, then copy to device
        std::vector<float> host_params(num_params);
        Rng rng(seed);
        float emb_std = 0.02f;
        for (int i = 0; i < V * d; i++) host_params[off_tok_emb_ + i] = rng.next_normal() * emb_std;
        for (int i = 0; i < T * d; i++) host_params[off_pos_emb_ + i] = rng.next_normal() * emb_std;
        for (int l = 0; l < L; l++) {
            for (int i = 0; i < d; i++) host_params[off_ln1_[l] + i] = 1.0f;
            float proj_std = 1.0f / std::sqrt((float)d);
            for (int i = 0; i < d * d; i++) {
                host_params[off_q_[l] + i] = rng.next_normal() * proj_std;
                host_params[off_k_[l] + i] = rng.next_normal() * proj_std;
                host_params[off_v_[l] + i] = rng.next_normal() * proj_std;
                host_params[off_out_[l] + i] = rng.next_normal() * proj_std;
            }
            for (int i = 0; i < d; i++) host_params[off_ln2_[l] + i] = 1.0f;
            float ff_std = 1.0f / std::sqrt((float)d);
            for (int i = 0; i < d * ff; i++) {
                host_params[off_gate_[l] + i] = rng.next_normal() * ff_std;
                host_params[off_up_[l] + i] = rng.next_normal() * ff_std;
            }
            for (int i = 0; i < ff * d; i++) host_params[off_down_[l] + i] = rng.next_normal() * ff_std;
        }
        for (int i = 0; i < d; i++) host_params[off_ln_final_ + i] = 1.0f;
        for (int i = 0; i < d * V; i++) host_params[off_lm_head_ + i] = rng.next_normal() * emb_std;

        allocate_buffer(d_params_, num_params);
        allocate_buffer(d_grads_, num_params);
        allocate_buffer(d_m_, num_params);
        allocate_buffer(d_v_, num_params);
        CUDA_CHECK(cudaMemcpy(d_params_, host_params.data(), num_params * sizeof(float),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_grads_, 0, num_params * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_m_, 0, num_params * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_v_, 0, num_params * sizeof(float)));

        // Allocate activation buffers
        max_bt_ = 64 * T;
        max_T_ = T;
        allocate_buffers(max_bt_, T);

        // Loss accumulators
        allocate_buffer(d_loss_all_, 1);
        allocate_buffer(d_loss_action_, 1);
        CUDA_CHECK(cudaMalloc(&d_count_all_, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_count_action_, sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_correct_action_, sizeof(int)));

        // Input buffers
        CUDA_CHECK(cudaMalloc(&d_tokens_, max_bt_ * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_mask_, max_bt_ * sizeof(uint8_t)));
        CUDA_CHECK(cudaMalloc(&d_lens_, 64 * sizeof(int32_t)));

        // Diagnostic: report the device arch this binary was compiled for and
        // which matmul path the runtime dispatch will take.
        {
            int* d_arch = nullptr;
            int h_arch = 0;
            CUDA_CHECK(cudaMalloc(&d_arch, sizeof(int)));
            arch_probe_kernel<<<1, 1>>>(d_arch);
            CUDA_CHECK(cudaMemcpy(&h_arch, d_arch, sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(d_arch));
            g_compiled_sm = h_arch;
            std::printf("[model.cu] compiled for sm_%d: hidden-layer matmuls use %s\n",
                        h_arch,
                        h_arch >= 700
                            ? "FP16 WMMA tensor cores (FP32 accumulate)"
                            : "FP32 baseline kernels (tensor cores need sm_70+; "
                              "rebuild with -DCMAKE_CUDA_ARCHITECTURES=75)");
        }
    }

    void allocate_buffers(int bt, int T) {
        int d = config.d_model, ff = config.d_ff, V = config.vocab_size;
        int H = config.n_heads, L = config.n_layers;

        allocate_buffer(d_embed_, bt * d);
        allocate_buffer(d_x_, bt * d);
        allocate_buffer(d_ln1_, bt * d);
        allocate_buffer(d_q_, bt * d);
        allocate_buffer(d_k_, bt * d);
        allocate_buffer(d_v_act_, bt * d);
        allocate_buffer(d_scores_, (size_t)bt * H * T);
        allocate_buffer(d_probs_, (size_t)bt * H * T);
        allocate_buffer(d_attn_out_, bt * d);
        allocate_buffer(d_proj_, bt * d);
        allocate_buffer(d_xmid_, bt * d);
        allocate_buffer(d_ln2_, bt * d);
        allocate_buffer(d_gate_pre_, bt * ff);
        allocate_buffer(d_gate_act_, bt * ff);
        allocate_buffer(d_up_out_, bt * ff);
        allocate_buffer(d_mlp_h_, bt * ff);
        allocate_buffer(d_mlp_out_, bt * d);
        allocate_buffer(d_xout_, bt * d);
        allocate_buffer(d_lnfinal_, bt * d);
        allocate_buffer(d_logits_, (size_t)bt * V);
        allocate_buffer(d_dlogits_, (size_t)bt * V);

        allocate_buffer(d_g_embed_, bt * d);
        allocate_buffer(d_g_ln1_, bt * d);
        allocate_buffer(d_g_q_, bt * d);
        allocate_buffer(d_g_k_, bt * d);
        allocate_buffer(d_g_v_, bt * d);
        allocate_buffer(d_g_scores_, (size_t)bt * H * T);
        allocate_buffer(d_g_probs_, (size_t)bt * H * T);
        allocate_buffer(d_g_attn_out_, bt * d);
        allocate_buffer(d_g_proj_, bt * d);
        allocate_buffer(d_g_xmid_, bt * d);
        allocate_buffer(d_g_ln2_, bt * d);
        allocate_buffer(d_g_gate_pre_, bt * ff);
        allocate_buffer(d_g_gate_act_, bt * ff);
        allocate_buffer(d_g_up_out_, bt * ff);
        allocate_buffer(d_g_mlp_h_, bt * ff);
        allocate_buffer(d_g_mlp_out_, bt * d);
        allocate_buffer(d_g_xout_, bt * d);
        allocate_buffer(d_g_lnfinal_, bt * d);
        allocate_buffer(d_g_x_, bt * d);
        allocate_buffer(d_g_ln1_b_, bt * d);
        allocate_buffer(d_g_ln2_b_, bt * d);
        allocate_buffer(d_g_xmid_from_ln_, bt * d);
        allocate_buffer(d_g_xin_from_ln_, bt * d);

        for (auto p : d_saved_x_in_) cudaFree(p);
        for (auto p : d_saved_x_mid_) cudaFree(p);
        d_saved_x_in_.resize(L);
        d_saved_x_mid_.resize(L);
        for (int l = 0; l < L; l++) {
            CUDA_CHECK(cudaMalloc(&d_saved_x_in_[l], (size_t)bt * d * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_saved_x_mid_[l], (size_t)bt * d * sizeof(float)));
        }
    }

    void zero_grad() override {
        CUDA_CHECK(cudaMemset(d_grads_, 0, num_params * sizeof(float)));
    }

    // -------------------------------------------------------------------------
    // Forward pass (device). Returns metrics.
    // -------------------------------------------------------------------------
    BatchResult forward(const uint8_t* tokens, const uint8_t* mask,
                        const int32_t* lens, int B, int T, bool need_backward) {
        int d = config.d_model, H = config.n_heads, dh = config.d_head();
        int V = config.vocab_size, L = config.n_layers, ff = config.d_ff;
        int bt = B * T;

        if (bt > max_bt_ || T > max_T_) {
            max_bt_ = std::max(max_bt_, bt);
            max_T_ = std::max(max_T_, T);
            allocate_buffers(max_bt_, max_T_);
        }

        // Copy inputs to device
        CUDA_CHECK(cudaMemcpy(d_tokens_, tokens, bt * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mask_, mask, bt * sizeof(uint8_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_lens_, lens, B * sizeof(int32_t), cudaMemcpyHostToDevice));

        dim3 block256(256);
        dim3 grid_embed((bt + 255) / 256, d);
        embed_forward_kernel<<<grid_embed, block256>>>(d_tokens_, d_lens_,
            d_params_ + off_tok_emb_, d_params_ + off_pos_emb_, d_embed_, B, T, d);

        // x = embed
        CUDA_CHECK(cudaMemcpy(d_x_, d_embed_, bt * d * sizeof(float), cudaMemcpyDeviceToDevice));

        dim3 grid_rmsnorm(bt);
        dim3 block_rmsnorm(256);
        size_t smem_rmsnorm = 2 * d * sizeof(float);

        dim3 grid_matmul;
        dim3 block_matmul(TILE, TILE);

        for (int l = 0; l < L; l++) {
            // Save input for backward
            if (need_backward) {
                CUDA_CHECK(cudaMemcpy(d_saved_x_in_[l], d_x_, bt * d * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
            }

            // RMSNorm 1
            rmsnorm_forward_kernel<<<grid_rmsnorm, block_rmsnorm, d * sizeof(float)>>>(
                d_x_, d_params_ + off_ln1_[l], d_ln1_, bt, d);

            // Q, K, V projections (FP16 tensor-core matmuls, FP32 accumulate)
            matmul_wmma(d_ln1_, d_params_ + off_q_[l], d_q_, bt, d, d);
            matmul_wmma(d_ln1_, d_params_ + off_k_[l], d_k_, bt, d, d);
            matmul_wmma(d_ln1_, d_params_ + off_v_[l], d_v_act_, bt, d, d);

            // Attention scores
            dim3 block_scores(16, 16);
            dim3 grid_scores((T + 15) / 16, (T + 15) / 16, B * H);
            attn_scores_kernel<<<grid_scores, block_scores>>>(d_q_, d_k_, d_scores_,
                                                                d_lens_, B, T, H, dh);

            // Softmax
            dim3 grid_softmax(T, B * H);
            softmax_forward_kernel<<<grid_softmax, 1>>>(d_scores_, d_probs_, d_lens_, B, T, H);

            // Attention output
            dim3 block_attnout(64);
            dim3 grid_attnout((dh + 63) / 64, T, B * H);
            attn_out_kernel<<<grid_attnout, block_attnout>>>(d_probs_, d_v_act_, d_attn_out_,
                                                               d_lens_, B, T, H, dh);

            // Output projection (FP16 tensor-core)
            matmul_wmma(d_attn_out_, d_params_ + off_out_[l], d_proj_, bt, d, d);

            // Residual: x_mid = x + proj
            int n_elements = bt * d;
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_x_, d_proj_, d_xmid_, n_elements);

            if (need_backward) {
                CUDA_CHECK(cudaMemcpy(d_saved_x_mid_[l], d_xmid_, bt * d * sizeof(float),
                                      cudaMemcpyDeviceToDevice));
            }

            // RMSNorm 2
            rmsnorm_forward_kernel<<<grid_rmsnorm, block_rmsnorm, d * sizeof(float)>>>(
                d_xmid_, d_params_ + off_ln2_[l], d_ln2_, bt, d);

            // SwiGLU MLP (FP16 tensor-core matmuls)
            matmul_wmma(d_ln2_, d_params_ + off_gate_[l], d_gate_pre_, bt, d, ff);
            matmul_wmma(d_ln2_, d_params_ + off_up_[l], d_up_out_, bt, d, ff);

            int n_ff = bt * ff;
            silu_forward_kernel<<<(n_ff + 255) / 256, 256>>>(d_gate_pre_, d_gate_act_, n_ff);
            mul_kernel<<<(n_ff + 255) / 256, 256>>>(d_gate_act_, d_up_out_, d_mlp_h_, n_ff);

            matmul_wmma(d_mlp_h_, d_params_ + off_down_[l], d_mlp_out_, bt, ff, d);

            // Residual: x = x_mid + mlp_out
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_xmid_, d_mlp_out_, d_x_, n_elements);
        }

        // Final RMSNorm
        rmsnorm_forward_kernel<<<grid_rmsnorm, block_rmsnorm, d * sizeof(float)>>>(
            d_x_, d_params_ + off_ln_final_, d_lnfinal_, bt, d);

        // Save x before ln_final for backward
        if (need_backward) {
            CUDA_CHECK(cudaMemcpy(d_xout_, d_x_, bt * d * sizeof(float),
                                  cudaMemcpyDeviceToDevice));
        }

        // LM head — deliberately kept on the FP32 kernel: logits feed the
        // cross-entropy directly and are the most precision-sensitive matmul.
        grid_matmul = dim3((V + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
        matmul_kernel<<<grid_matmul, block_matmul>>>(d_lnfinal_, d_params_ + off_lm_head_,
                                                      d_logits_, bt, d, V);

        // Cross-entropy loss
        CUDA_CHECK(cudaMemset(d_loss_all_, 0, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_loss_action_, 0, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_count_all_, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_count_action_, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_correct_action_, 0, sizeof(int)));
        CUDA_CHECK(cudaMemset(d_dlogits_, 0, (size_t)bt * V * sizeof(float)));

        dim3 block_ce(64);
        dim3 grid_ce((T + 63) / 64, B);
        cross_entropy_kernel<<<grid_ce, block_ce>>>(d_logits_, d_tokens_, d_mask_, d_lens_,
                                                     d_dlogits_, d_loss_all_, d_loss_action_,
                                                     d_count_all_, d_count_action_,
                                                     d_correct_action_, B, T, V);

        // Copy results back to host
        float h_loss_all, h_loss_action;
        int h_count_all, h_count_action, h_correct;
        CUDA_CHECK(cudaMemcpy(&h_loss_all, d_loss_all_, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_loss_action, d_loss_action_, sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_count_all, d_count_all_, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_count_action, d_count_action_, sizeof(int), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&h_correct, d_correct_action_, sizeof(int), cudaMemcpyDeviceToHost));

        // Normalize dlogits by count_all
        if (h_count_all > 0) {
            float scale = 1.0f / h_count_all;
            // Scale dlogits in-place on device
            int n = bt * V;
            // Use a simple scaling kernel via adamw-style approach
            // For simplicity, scale on host after copying... actually let's add a scale kernel
            scale_kernel<<<(n + 255) / 256, 256>>>(d_dlogits_, n, scale);
        }

        BatchResult result;
        result.loss_all = h_count_all > 0 ? h_loss_all / h_count_all : 0.0f;
        result.loss_action = h_count_action > 0 ? h_loss_action / h_count_action : 0.0f;
        result.accuracy = h_count_action > 0 ? (float)h_correct / h_count_action : 0.0f;
        result.num_tokens_all = h_count_all;
        result.num_tokens_action = h_count_action;
        result.num_correct_action = h_correct;

        CUDA_CHECK(cudaDeviceSynchronize());
        return result;
    }

    // Scale kernel (added above, defined here for clarity)
    // Actually define it before use. Let me add it with the other kernels.

    void backward(const uint8_t* tokens, const int32_t* lens, int B, int T) {
        int d = config.d_model, H = config.n_heads, dh = config.d_head();
        int V = config.vocab_size, L = config.n_layers, ff = config.d_ff;
        int bt = B * T;
        int n_elements = bt * d;

        dim3 block256(256);
        dim3 block_matmul(TILE, TILE);
        dim3 grid_rmsnorm(bt);
        dim3 block_rmsnorm(256);

        // --- LM head backward (kept in FP32 together with the LM head forward) ---
        // d_lnfinal = d_logits @ lm_head^T  → matmul_backward_a(d_logits, lm_head, d_lnfinal, bt, d, V)
        dim3 grid_mba((d + TILE - 1) / TILE, (bt + TILE - 1) / TILE);
        matmul_backward_a_kernel<<<grid_mba, block_matmul>>>(d_dlogits_, d_params_ + off_lm_head_,
                                                               d_g_lnfinal_, bt, d, V);
        // d_lm_head = lnfinal^T @ d_logits → matmul_backward_b(lnfinal, d_logits, d_lm_head, bt, d, V)
        dim3 grid_mbb((V + TILE - 1) / TILE, (d + TILE - 1) / TILE);
        matmul_backward_b_kernel<<<grid_mbb, block_matmul>>>(d_lnfinal_, d_dlogits_,
                                                               d_grads_ + off_lm_head_, bt, d, V);

        // --- Final RMSNorm backward ---
        rmsnorm_backward_kernel<<<grid_rmsnorm, block_rmsnorm, 2 * d * sizeof(float)>>>(
            d_xout_, d_params_ + off_ln_final_, d_g_lnfinal_, d_g_xout_,
            d_grads_ + off_ln_final_, bt, d);

        // dx = d_g_xout_ (gradient w.r.t. final layer output)
        CUDA_CHECK(cudaMemcpy(d_g_x_, d_g_xout_, bt * d * sizeof(float), cudaMemcpyDeviceToDevice));

        // --- Backward through layers ---
        for (int l = L - 1; l >= 0; l--) {
            // dx is gradient w.r.t. x_out = x_mid + mlp_out

            // --- MLP backward (FP16 tensor-core matmuls) ---
            // d_mlp_h = dx @ down^T → matmul_backward_a(dx, down, d_mlp_h, bt, ff, d)
            matmul_backward_a_wmma(d_g_x_, d_params_ + off_down_[l], d_g_mlp_h_, bt, ff, d);
            // d_down = mlp_h^T @ dx → matmul_backward_b(mlp_h, dx, d_down, bt, ff, d)
            matmul_backward_b_wmma(d_mlp_h_, d_g_x_, d_grads_ + off_down_[l], bt, ff, d);

            // d_gate_act = d_mlp_h * up_out, d_up_out = d_mlp_h * gate_act
            int n_ff = bt * ff;
            mul_kernel<<<(n_ff + 255) / 256, 256>>>(d_g_mlp_h_, d_up_out_, d_g_gate_act_, n_ff);
            mul_kernel<<<(n_ff + 255) / 256, 256>>>(d_g_mlp_h_, d_gate_act_, d_g_up_out_, n_ff);

            // d_gate_pre = d_gate_act * silu'(gate_pre)
            silu_backward_kernel<<<(n_ff + 255) / 256, 256>>>(d_gate_pre_, d_g_gate_act_,
                                                                d_g_gate_pre_, n_ff);

            // d_ln2 = d_gate_pre @ gate^T + d_up_out @ up^T
            matmul_backward_a_wmma(d_g_gate_pre_, d_params_ + off_gate_[l], d_g_ln2_, bt, d, ff);
            // Add d_up_out @ up^T to d_ln2 (accumulate)
            matmul_backward_a_wmma(d_g_up_out_, d_params_ + off_up_[l], d_g_ln2_b_, bt, d, ff);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln2_, d_g_ln2_b_, d_g_ln2_, n_elements);

            // d_gate = ln2^T @ d_gate_pre, d_up = ln2^T @ d_up_out
            matmul_backward_b_wmma(d_ln2_, d_g_gate_pre_, d_grads_ + off_gate_[l], bt, d, ff);
            matmul_backward_b_wmma(d_ln2_, d_g_up_out_, d_grads_ + off_up_[l], bt, d, ff);

            // RMSNorm 2 backward: input was d_xmid_ (saved)
            rmsnorm_backward_kernel<<<grid_rmsnorm, block_rmsnorm, 2 * d * sizeof(float)>>>(
                d_saved_x_mid_[l], d_params_ + off_ln2_[l], d_g_ln2_,
                d_g_xmid_from_ln_, d_grads_ + off_ln2_[l], bt, d);

            // d_xmid = dx (residual) + d_xmid_from_ln
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_x_, d_g_xmid_from_ln_,
                                                            d_g_xmid_, n_elements);

            // --- Attention backward ---
            // d_attn_out = d_xmid @ out_proj^T
            matmul_backward_a_wmma(d_g_xmid_, d_params_ + off_out_[l], d_g_attn_out_, bt, d, d);
            // d_out_proj = attn_out^T @ d_xmid
            matmul_backward_b_wmma(d_attn_out_, d_g_xmid_, d_grads_ + off_out_[l], bt, d, d);

            // Attention backward: d_q, d_k, d_v from d_attn_out
            CUDA_CHECK(cudaMemset(d_g_q_, 0, bt * d * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_g_k_, 0, bt * d * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_g_v_, 0, bt * d * sizeof(float)));

            dim3 grid_attn_bwd(T, B * H);
            size_t smem_attn = T * sizeof(float);
            attn_backward_kernel<<<grid_attn_bwd, 256, smem_attn>>>(
                d_probs_, d_q_, d_k_, d_v_act_, d_g_attn_out_,
                d_g_q_, d_g_k_, d_g_v_, d_lens_, B, T, H, dh);

            // d_ln1 = d_q @ q_proj^T + d_k @ k_proj^T + d_v @ v_proj^T
            matmul_backward_a_wmma(d_g_q_, d_params_ + off_q_[l], d_g_ln1_, bt, d, d);
            matmul_backward_a_wmma(d_g_k_, d_params_ + off_k_[l], d_g_ln1_b_, bt, d, d);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln1_, d_g_ln1_b_, d_g_ln1_, n_elements);
            matmul_backward_a_wmma(d_g_v_, d_params_ + off_v_[l], d_g_ln1_b_, bt, d, d);
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_ln1_, d_g_ln1_b_, d_g_ln1_, n_elements);

            // d_q_proj = ln1^T @ d_q, etc.
            matmul_backward_b_wmma(d_ln1_, d_g_q_, d_grads_ + off_q_[l], bt, d, d);
            matmul_backward_b_wmma(d_ln1_, d_g_k_, d_grads_ + off_k_[l], bt, d, d);
            matmul_backward_b_wmma(d_ln1_, d_g_v_, d_grads_ + off_v_[l], bt, d, d);

            // RMSNorm 1 backward
            rmsnorm_backward_kernel<<<grid_rmsnorm, block_rmsnorm, 2 * d * sizeof(float)>>>(
                d_saved_x_in_[l], d_params_ + off_ln1_[l], d_g_ln1_,
                d_g_xin_from_ln_, d_grads_ + off_ln1_[l], bt, d);

            // dx = d_xmid (residual) + d_xin_from_ln
            add_kernel<<<(n_elements + 255) / 256, 256>>>(d_g_xmid_, d_g_xin_from_ln_,
                                                            d_g_x_, n_elements);
        }

        // --- Embedding backward ---
        CUDA_CHECK(cudaMemset(d_grads_ + off_tok_emb_, 0,
                              config.vocab_size * d * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_grads_ + off_pos_emb_, 0,
                              config.max_seq_len * d * sizeof(float)));
        dim3 grid_embed_bwd((bt + 255) / 256, d);
        embed_backward_kernel<<<grid_embed_bwd, block256>>>(d_tokens_, d_lens_, d_g_x_,
                                                             d_grads_ + off_tok_emb_,
                                                             d_grads_ + off_pos_emb_, B, T, d);

        CUDA_CHECK(cudaDeviceSynchronize());
    }

    BatchResult train_batch(const uint8_t* tokens, const uint8_t* mask,
                            const int32_t* lens, int batch, int seq_len) override {
        BatchResult r = forward(tokens, mask, lens, batch, seq_len, true);
        backward(tokens, lens, batch, seq_len);
        return r;
    }

    BatchResult eval_batch(const uint8_t* tokens, const uint8_t* mask,
                           const int32_t* lens, int batch, int seq_len) override {
        return forward(tokens, mask, lens, batch, seq_len, false);
    }

    void step(float lr) override {
        adam_step_++;
        const float beta1 = 0.9f, beta2 = 0.95f, eps = 1e-8f, wd = 0.1f;
        float bc1 = 1.0f - std::pow(beta1, adam_step_);
        float bc2 = 1.0f - std::pow(beta2, adam_step_);
        int n = num_params;
        adamw_kernel<<<(n + 255) / 256, 256>>>(d_params_, d_grads_, d_m_, d_v_, n,
                                                lr, beta1, beta2, eps, wd, bc1, bc2);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void save(const std::string& path) const override {
        std::vector<float> host_params(num_params);
        CUDA_CHECK(cudaMemcpy(host_params.data(), d_params_, num_params * sizeof(float),
                              cudaMemcpyDeviceToHost));
        write_bytes(path, host_params.data(), num_params * sizeof(float));
    }

    void load(const std::string& path) override {
        auto data = read_bytes(path);
        if (data.size() != (size_t)num_params * sizeof(float)) {
            throw std::runtime_error("checkpoint size mismatch");
        }
        CUDA_CHECK(cudaMemcpy(d_params_, data.data(), data.size(), cudaMemcpyHostToDevice));
    }

private:
    // Additional buffers needed for backward (declared here to keep the
    // public section cleaner)
    float* d_g_x_ = nullptr;
    float* d_g_ln1_b_ = nullptr;
    float* d_g_ln2_b_ = nullptr;
    float* d_g_xmid_from_ln_ = nullptr;
    float* d_g_xin_from_ln_ = nullptr;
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
