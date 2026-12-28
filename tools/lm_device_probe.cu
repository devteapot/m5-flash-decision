// lm_device_probe.cu — test-only NL1 LM device probe: DEVICE phase (CUDACC TU).
//
// Seat pod-nl1-lm-probe-prep, lead assignment
// private/lead-nl1-lm-probe-prep-v1/ASSIGNMENT.md, base
// 142a908282753beca60e74be446b4606c334c748 (reviewed production LM kernels;
// independent review PASS private/reviewer-nl1-lm-device-evidence/REVIEW.md
// SHA256 800697745b5ade98afdd0f6707c3e9e528b15982bc5e94ac393834a88cb4d380).
//
// This TU launches the EXISTING production LM kernels from src/model.cu via
// extern cross-TU declarations (the same pattern as
// tools/ssm_scan_parallel_test.cu) and replays the EXACT reviewed launch
// sequence and reduction orders of CudaModel::forward_lm_head_chunks and
// CudaModel::lm_head_backward_chunks on deterministic synthetic inputs:
//   - 32-position sequential chunks (kLmChunkPos), stream-ordered, ascending
//   - 256-thread loss tree reduce (lm_loss_reduce_kernel, single block)
//   - zeroed dH/dW (mirrors the driver's zero_grad() before train_lm_batch
//     and backward()'s cudaMemsetAsync(d_g_lnfinal_) in LM mode)
//   - per-chunk backward then dW (lm_backward_chunk_kernel then
//     lm_dw_chunk_kernel per chunk, same stream)
//   - inv_m = 1.0f/P folded into g at formation (float)
//   - no atomicAdd anywhere (the production kernels contain none)
// No production kernel is reimplemented in this file; a signature mismatch
// with src/model.cu fails the device link.
//
// Built ONLY by the opt-in probe delegate (tools/lm_device_probe_run.py,
// dispatched from colab_run.py --lm-device-probe) with the production flags
// (-O3 --use_fast_math, separable compilation). Never part of the default
// train/infer build; CMakeLists.txt is untouched.

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "tools/lm_device_probe_common.h"

// ---------------------------------------------------------------------------
// Production kernels (src/model.cu) — extern cross-TU declarations. The
// signatures below must match src/model.cu EXACTLY; the device link fails on
// any mismatch (that failure mode is itself a probe integrity check).
// ---------------------------------------------------------------------------
__global__ void lm_forward_chunk_kernel(const float* lnfinal,
                                        const uint16_t* tokens,
                                        const int32_t* positions, int P,
                                        int gi_base, const float* W,
                                        int d, int V, int pad_id, int unk_id,
                                        float* rows, float* lse_out,
                                        float* ce_out, int32_t* err);
__global__ void lm_loss_reduce_kernel(const float* ce, int P, float* out);
__global__ void lm_backward_chunk_kernel(const float* lnfinal,
                                         const uint16_t* tokens,
                                         const int32_t* positions, int P,
                                         int gi_base, const float* W,
                                         const float* lse_in,
                                         int d, int V, int pad_id, int unk_id,
                                         float inv_m, float* rows,
                                         float* d_g_lnfinal, int32_t* err);
__global__ void lm_dw_chunk_kernel(const float* lnfinal,
                                   const int32_t* positions, int P,
                                   int gi_base, int chunk_len,
                                   const float* rows, float* dW,
                                   int d, int V);

namespace lm_probe {
namespace {

void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

bool check_cuda(cudaError_t status, const char* what, std::string* err) {
    if (status == cudaSuccess) return true;
    set_err(err, std::string(what) + ": " + cudaGetErrorString(status));
    return false;
}

// RAII device-buffer bag (the tools/ssm_scan_parallel_test.cu pattern).
struct DeviceBag {
    std::vector<void*> pointers;
    ~DeviceBag() {
        for (void* p : pointers) cudaFree(p);
    }
    void* alloc(size_t bytes, std::string* err) {
        void* p = nullptr;
        if (!check_cuda(cudaMalloc(&p, bytes), "cudaMalloc", err)) return nullptr;
        pointers.push_back(p);
        return p;
    }
};

template <typename T>
T* upload(DeviceBag& bag, const T* host, size_t count, std::string* err) {
    T* dev = static_cast<T*>(bag.alloc(count * sizeof(T), err));
    if (!dev) return nullptr;
    if (!check_cuda(cudaMemcpy(dev, host, count * sizeof(T),
                               cudaMemcpyHostToDevice), "upload", err))
        return nullptr;
    return dev;
}

}  // namespace

bool run_device_case(const CaseInputs& in, DeviceOutputs& out, std::string* err) {
    // ---- Fail-closed input validation -------------------------------------
    if (in.B < 1 || in.T < 1 || in.d < 1 || in.V < 1 || in.P < 1) {
        set_err(err, "bad dims (B/T/d/V/P must be positive)");
        return false;
    }
    if (!in.H || !in.W || !in.tokens || !in.lens || !in.positions) {
        set_err(err, "null input pointer");
        return false;
    }
    const int64_t bt = (int64_t)in.B * in.T;
    // Capacity check mirroring CudaModel::validate_capacity's LM branch:
    // bounded chunk scratch [kLmChunkPos, V] within the explicit byte cap and
    // signed-int kernel indexing bounds; fail closed on overflow.
    const int64_t lm_rows = (int64_t)kLmChunkPos * in.V;
    const int64_t lm_bytes = lm_rows * (int64_t)sizeof(float);
    const int64_t index_limit = (int64_t)0x7FFFFFFF;
    if (lm_rows > index_limit || bt > index_limit ||
        (int64_t)in.d * in.V > index_limit) {
        set_err(err, "LM capacity exceeds signed-int kernel indexing bounds");
        return false;
    }
    if (lm_bytes > (int64_t)kLmMaxScratchBytes) {
        set_err(err, "LM chunk scratch exceeds kLmMaxScratchBytes (fail closed)");
        return false;
    }

    DeviceBag bag;
    // Device buffers standing in for the CudaModel members the production
    // sequence consumes: d_lnfinal_ (H), d_tokens_, d_lm_positions_,
    // d_lm_rows_ [kLmChunkPos, V] scratch, d_lm_lse_ / d_lm_ce_ [P],
    // d_lm_out_ [1], d_lm_err_ [1], d_g_lnfinal_ (dH) [B*T*d], dW tail [d*V].
    float* d_lnfinal = upload(bag, in.H, (size_t)bt * in.d, err);
    float* d_W = upload(bag, in.W, (size_t)in.d * in.V, err);
    uint16_t* d_tokens = upload(bag, in.tokens, (size_t)bt, err);
    int32_t* d_positions = upload(bag, in.positions, (size_t)in.P, err);
    float* d_rows = static_cast<float*>(bag.alloc((size_t)lm_rows * sizeof(float), err));
    float* d_lse = static_cast<float*>(bag.alloc((size_t)in.P * sizeof(float), err));
    float* d_ce = static_cast<float*>(bag.alloc((size_t)in.P * sizeof(float), err));
    float* d_out = static_cast<float*>(bag.alloc(sizeof(float), err));
    int32_t* d_err = static_cast<int32_t*>(bag.alloc(sizeof(int32_t), err));
    float* d_dH = static_cast<float*>(bag.alloc((size_t)bt * in.d * sizeof(float), err));
    float* d_dW = static_cast<float*>(bag.alloc((size_t)in.d * in.V * sizeof(float), err));
    if (!d_lnfinal || !d_W || !d_tokens || !d_positions || !d_rows || !d_lse ||
        !d_ce || !d_out || !d_err || !d_dH || !d_dW) {
        if (err && err->empty()) set_err(err, "device allocation failed");
        return false;
    }

    // Error-flag reset (mirrors lm_entry_prologue's cudaMemsetAsync(d_lm_err_)).
    if (!check_cuda(cudaMemsetAsync(d_err, 0, sizeof(int32_t)), "memset err", err))
        return false;
    // dW zeroed (mirrors the driver's zero_grad() before train_lm_batch; the
    // probe zeroes exactly the dW_lm tail the LM backward accumulates into).
    if (!check_cuda(cudaMemsetAsync(d_dW, 0, (size_t)in.d * in.V * sizeof(float)),
                    "memset dW", err))
        return false;

    // ---- FORWARD: exact replay of CudaModel::forward_lm_head_chunks(P) -----
    // 32-position sequential chunks, stream-ordered, ascending; then the
    // single-block 256-thread loss tree reduce.
    for (int base = 0; base < in.P; base += kLmChunkPos) {
        const int chunk_len =
            (in.P - base < kLmChunkPos) ? (in.P - base) : kLmChunkPos;
        lm_forward_chunk_kernel<<<chunk_len, kLmBlock>>>(
            d_lnfinal, d_tokens, d_positions, in.P, base, d_W, in.d, in.V,
            in.pad_id, in.unk_id, d_rows, d_lse, d_ce, d_err);
        if (!check_cuda(cudaGetLastError(), "lm_forward_chunk_kernel launch", err))
            return false;
    }
    lm_loss_reduce_kernel<<<1, kLmBlock>>>(d_ce, in.P, d_out);
    if (!check_cuda(cudaGetLastError(), "lm_loss_reduce_kernel launch", err))
        return false;

    // ---- BACKWARD: exact replay of backward()'s LM branch ------------------
    // dH zeroed here (mirrors backward()'s cudaMemsetAsync(d_g_lnfinal_) as the
    // first step of the LM-path backward), then lm_head_backward_chunks(P,
    // inv_m): per chunk, lm_backward_chunk_kernel then lm_dw_chunk_kernel,
    // inv_m = 1.0f/P folded into g at formation (float).
    if (!check_cuda(cudaMemsetAsync(d_dH, 0, (size_t)bt * in.d * sizeof(float)),
                    "memset dH", err))
        return false;
    const float inv_m = 1.0f / (float)in.P;
    for (int base = 0; base < in.P; base += kLmChunkPos) {
        const int chunk_len =
            (in.P - base < kLmChunkPos) ? (in.P - base) : kLmChunkPos;
        lm_backward_chunk_kernel<<<chunk_len, kLmBlock>>>(
            d_lnfinal, d_tokens, d_positions, in.P, base, d_W, d_lse, in.d,
            in.V, in.pad_id, in.unk_id, inv_m, d_rows, d_dH, d_err);
        if (!check_cuda(cudaGetLastError(), "lm_backward_chunk_kernel launch", err))
            return false;
        const int dw_elems = in.d * in.V;
        lm_dw_chunk_kernel<<<(dw_elems + 255) / 256, 256>>>(
            d_lnfinal, d_positions, in.P, base, chunk_len, d_rows, d_dW,
            in.d, in.V);
        if (!check_cuda(cudaGetLastError(), "lm_dw_chunk_kernel launch", err))
            return false;
    }

    // ---- Epilogue (mirrors lm_entry_epilogue): sync, fail closed on the ----
    // device-side label-validity flag, download loss sum + dW + dH.
    float h_sum = 0.0f;
    int32_t h_err = 0;
    if (!check_cuda(cudaMemcpyAsync(&h_sum, d_out, sizeof(float),
                                    cudaMemcpyDeviceToHost), "download loss", err))
        return false;
    if (!check_cuda(cudaMemcpyAsync(&h_err, d_err, sizeof(int32_t),
                                    cudaMemcpyDeviceToHost), "download err", err))
        return false;
    if (!check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize", err))
        return false;
    if (h_err != 0) {
        set_err(err, "device-side LM label validity check failed (fail closed)");
        return false;
    }
    out.loss_sum = h_sum;
    out.predicted = (int64_t)in.P;
    out.dW.resize((size_t)in.d * in.V);
    out.dH.resize((size_t)bt * in.d);
    if (!check_cuda(cudaMemcpy(out.dW.data(), d_dW,
                               (size_t)in.d * in.V * sizeof(float),
                               cudaMemcpyDeviceToHost), "download dW", err))
        return false;
    if (!check_cuda(cudaMemcpy(out.dH.data(), d_dH,
                               (size_t)bt * in.d * sizeof(float),
                               cudaMemcpyDeviceToHost), "download dH", err))
        return false;
    if (!check_cuda(cudaDeviceSynchronize(), "final sync", err)) return false;
    return true;
}

}  // namespace lm_probe
