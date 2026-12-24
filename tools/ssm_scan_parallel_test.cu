// Same-process CUDA A/B test for the channel-parallel SSM scan.
//
// The reference kernels below are the incumbent one-block-per-example launch.
// The production kernels are linked from src/model.cu and launched with one
// warp per channel tile. Correctness requires bit-identical forward state,
// padding, and every backward output. Timing alternates reference/parallel
// order on one stream and one GPU; it is not a cross-job comparison.
//
// Built only by the explicit ssm_scan_parallel_test CMake target.

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

__global__ void ssm_scan_kernel(const float* x, const float* Dpre,
                                const float* b, const float* c,
                                const float* A, const float* D, float* y,
                                float* hsave, const int32_t* lens,
                                int B, int T, int d);
__global__ void ssm_scan_backward_kernel(const float* x, const float* Dpre,
                                         const float* b, const float* c,
                                         const float* A, const float* D,
                                         const float* d_y, const float* hsave,
                                         const int32_t* lens,
                                         float* d_x, float* d_dpre,
                                         float* d_b, float* d_c,
                                         float* d_Ap, float* d_Dp,
                                         int B, int T, int d);

namespace {

constexpr int kParallelBlockThreads = 32;
constexpr float kSentinel = 987654.0f;
int comparisons = 0;

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL: %s: %s\n", what,
                     cudaGetErrorString(status));
        std::exit(1);
    }
}

__device__ __forceinline__ float reference_softplus(float x) {
    return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

// Incumbent forward: grid B, block 128, strided channel loop.
__global__ void reference_ssm_scan_kernel(const float* x, const float* Dpre,
                                const float* b, const float* c,
                                const float* A, const float* D, float* y,
                                float* hsave, const int32_t* lens,
                                int B, int T, int d) {
    int ex = blockIdx.x;
    if (ex >= B) return;
    int len = lens[ex];
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float h = 0.0f;
        float Ai = A[i], Di = D[i];
        for (int t = 0; t < len; t++) {
            int idx = (ex * T + t) * d + i;
            float s = reference_softplus(Dpre[idx]);
            float a = expf(s * Ai);
            float xi = x[idx];
            h = a * h + b[idx] * xi;
            y[idx] = c[idx] * h + Di * xi;
            if (hsave) hsave[idx] = h;
        }
        for (int t = len; t < T; t++) y[(ex * T + t) * d + i] = 0.0f;
    }
}

// Incumbent backward: grid B, block 128, strided channel loop.
__global__ void reference_ssm_scan_backward_kernel(
                                         const float* x, const float* Dpre,
                                         const float* b, const float* c,
                                         const float* A, const float* D,
                                         const float* d_y, const float* hsave,
                                         const int32_t* lens,
                                         float* d_x, float* d_dpre,
                                         float* d_b, float* d_c,
                                         float* d_Ap, float* d_Dp,
                                         int B, int T, int d) {
    int ex = blockIdx.x;
    if (ex >= B) return;
    int len = lens[ex];
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float Ai = A[i], Di = D[i];
        float carry = 0.0f, accA = 0.0f, accD = 0.0f;
        for (int t = len - 1; t >= 0; t--) {
            int idx = (ex * T + t) * d + i;
            float dpre = Dpre[idx];
            float s = reference_softplus(dpre);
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
            d_dpre[idx] = d_a * (a * Ai) / (1.0f + expf(-dpre));
            accA += d_a * s * a;
            carry = g * a;
        }
        for (int t = len; t < T; t++) {
            int idx = (ex * T + t) * d + i;
            d_x[idx] = 0.0f; d_dpre[idx] = 0.0f;
            d_b[idx] = 0.0f; d_c[idx] = 0.0f;
        }
        d_Ap[ex * d + i] = accA;
        d_Dp[ex * d + i] = accD;
    }
}

struct DeviceAllocations {
    std::vector<void*> pointers;
    ~DeviceAllocations() {
        for (void* pointer : pointers) cudaFree(pointer);
    }
    void* allocate(size_t bytes) {
        void* pointer = nullptr;
        check_cuda(cudaMalloc(&pointer, bytes), "cudaMalloc");
        pointers.push_back(pointer);
        return pointer;
    }
};

template <typename T>
T* upload(DeviceAllocations& allocations, const std::vector<T>& host) {
    T* device = static_cast<T*>(allocations.allocate(host.size() * sizeof(T)));
    check_cuda(cudaMemcpy(device, host.data(), host.size() * sizeof(T),
                          cudaMemcpyHostToDevice), "upload");
    return device;
}

template <typename T>
T* allocate_filled(DeviceAllocations& allocations, size_t count, T value) {
    return upload(allocations, std::vector<T>(count, value));
}

template <typename T>
std::vector<T> download(const T* device, size_t count) {
    std::vector<T> host(count);
    check_cuda(cudaMemcpy(host.data(), device, count * sizeof(T),
                          cudaMemcpyDeviceToHost), "download");
    return host;
}

void expect_bits(const std::string& label, const float* left, const float* right,
                 size_t count) {
    comparisons++;
    if (std::memcmp(left, right, count * sizeof(float)) == 0) return;
    for (size_t i = 0; i < count; i++) {
        if (std::memcmp(left + i, right + i, sizeof(float)) != 0) {
            uint32_t a = 0, b = 0;
            std::memcpy(&a, left + i, sizeof(float));
            std::memcpy(&b, right + i, sizeof(float));
            std::fprintf(stderr,
                         "MISMATCH %s index=%zu left=%a (%08x) right=%a (%08x)\n",
                         label.c_str(), i, left[i], a, right[i], b);
            break;
        }
    }
    std::exit(1);
}

void expect_device_bits(const std::string& label, const float* left,
                        const float* right, size_t count) {
    std::vector<float> a = download(left, count);
    std::vector<float> b = download(right, count);
    expect_bits(label, a.data(), b.data(), count);
}

uint32_t random_state = 1;
float random_float(float low, float high) {
    random_state = random_state * 1664525U + 1013904223U;
    float unit = static_cast<float>(random_state >> 8) /
                 static_cast<float>(1U << 24);
    return low + (high - low) * unit;
}

dim3 parallel_grid(int B, int d, int block_threads = kParallelBlockThreads) {
    return dim3(static_cast<unsigned>(B),
                static_cast<unsigned>((d + block_threads - 1) / block_threads));
}

void launch_forward(bool parallel, const float* x, const float* Dpre,
                    const float* b, const float* c, const float* A,
                    const float* D, float* y, float* hsave,
                    const int32_t* lens, int B, int T, int d,
                    int block_threads = kParallelBlockThreads) {
    if (parallel) {
        ssm_scan_kernel<<<parallel_grid(B, d, block_threads), block_threads>>>(
            x, Dpre, b, c, A, D, y, hsave, lens, B, T, d);
    } else {
        reference_ssm_scan_kernel<<<B, 128>>>(
            x, Dpre, b, c, A, D, y, hsave, lens, B, T, d);
    }
    check_cuda(cudaGetLastError(), "forward launch");
}

void launch_backward(bool parallel, const float* x, const float* Dpre,
                     const float* b, const float* c, const float* A,
                     const float* D, const float* d_y, const float* hsave,
                     const int32_t* lens, float* d_x, float* d_dpre,
                     float* d_b, float* d_c, float* d_Ap, float* d_Dp,
                     int B, int T, int d,
                     int block_threads = kParallelBlockThreads) {
    if (parallel) {
        ssm_scan_backward_kernel<<<parallel_grid(B, d, block_threads), block_threads>>>(
            x, Dpre, b, c, A, D, d_y, hsave, lens, d_x, d_dpre, d_b, d_c,
            d_Ap, d_Dp, B, T, d);
    } else {
        reference_ssm_scan_backward_kernel<<<B, 128>>>(
            x, Dpre, b, c, A, D, d_y, hsave, lens, d_x, d_dpre, d_b, d_c,
            d_Ap, d_Dp, B, T, d);
    }
    check_cuda(cudaGetLastError(), "backward launch");
}

template <typename F>
double measure_ms(F&& launch, int iterations) {
    cudaEvent_t start = nullptr, stop = nullptr;
    check_cuda(cudaEventCreate(&start), "event create start");
    check_cuda(cudaEventCreate(&stop), "event create stop");
    check_cuda(cudaEventRecord(start), "event record start");
    for (int i = 0; i < iterations; i++) launch();
    check_cuda(cudaEventRecord(stop), "event record stop");
    check_cuda(cudaEventSynchronize(stop), "event synchronize");
    check_cuda(cudaGetLastError(), "timed launch");
    float elapsed = 0.0f;
    check_cuda(cudaEventElapsedTime(&elapsed, start, stop), "event elapsed");
    check_cuda(cudaEventDestroy(start), "event destroy start");
    check_cuda(cudaEventDestroy(stop), "event destroy stop");
    return elapsed / iterations;
}

template <typename FRef, typename FPar>
void benchmark_pair(const std::string& label, FRef&& reference, FPar&& parallel,
                    int iterations) {
    reference();
    parallel();
    check_cuda(cudaDeviceSynchronize(), "benchmark warmup");
    double reference_total = 0.0, parallel_total = 0.0;
    constexpr int kRounds = 6;
    for (int round = 0; round < kRounds; round++) {
        if (round % 2 == 0) {
            reference_total += measure_ms(reference, iterations);
            parallel_total += measure_ms(parallel, iterations);
        } else {
            parallel_total += measure_ms(parallel, iterations);
            reference_total += measure_ms(reference, iterations);
        }
    }
    double reference_ms = reference_total / kRounds;
    double parallel_ms = parallel_total / kRounds;
    std::printf("BENCH %s reference_ms=%.6f parallel_ms=%.6f speedup=%.3fx "
                "rounds=%d iterations=%d order=alternating\n",
                label.c_str(), reference_ms, parallel_ms,
                reference_ms / parallel_ms, kRounds, iterations);
}

void run_case(int B, int T, int d, const std::vector<int32_t>& lens,
              bool benchmark) {
    if (static_cast<int>(lens.size()) != B) std::exit(2);
    random_state = static_cast<uint32_t>(B * 1000003 + T * 1009 + d * 17 + 42);
    const size_t count = static_cast<size_t>(B) * T * d;
    std::vector<float> x(count), Dpre(count), b(count), c(count), d_y(count);
    std::vector<float> A(d), D(d);
    for (size_t i = 0; i < count; i++) {
        x[i] = random_float(-0.7f, 0.7f);
        Dpre[i] = random_float(-0.4f, 0.4f);
        b[i] = random_float(-0.6f, 0.6f);
        c[i] = random_float(-0.6f, 0.6f);
        d_y[i] = random_float(-0.8f, 0.8f);
    }
    for (int i = 0; i < d; i++) {
        A[i] = random_float(-2.0f, -0.1f);
        D[i] = random_float(0.5f, 1.5f);
    }

    DeviceAllocations allocations;
    float* dx = upload(allocations, x);
    float* dDpre = upload(allocations, Dpre);
    float* db = upload(allocations, b);
    float* dc = upload(allocations, c);
    float* dA = upload(allocations, A);
    float* dD = upload(allocations, D);
    float* ddy = upload(allocations, d_y);
    int32_t* dlens = upload(allocations, lens);
    float* y_ref = allocate_filled(allocations, count, kSentinel);
    float* y_parallel = allocate_filled(allocations, count, kSentinel);
    float* h_ref = allocate_filled(allocations, count, kSentinel);
    float* h_parallel = allocate_filled(allocations, count, kSentinel);

    launch_forward(false, dx, dDpre, db, dc, dA, dD, y_ref, h_ref,
                   dlens, B, T, d);
    launch_forward(true, dx, dDpre, db, dc, dA, dD, y_parallel, h_parallel,
                   dlens, B, T, d);
    check_cuda(cudaDeviceSynchronize(), "forward correctness");
    expect_device_bits("forward y", y_ref, y_parallel, count);
    expect_device_bits("forward hsave", h_ref, h_parallel, count);

    float* dx_ref = allocate_filled(allocations, count, kSentinel);
    float* dx_parallel = allocate_filled(allocations, count, kSentinel);
    float* ddpre_ref = allocate_filled(allocations, count, kSentinel);
    float* ddpre_parallel = allocate_filled(allocations, count, kSentinel);
    float* db_ref = allocate_filled(allocations, count, kSentinel);
    float* db_parallel = allocate_filled(allocations, count, kSentinel);
    float* dc_ref = allocate_filled(allocations, count, kSentinel);
    float* dc_parallel = allocate_filled(allocations, count, kSentinel);
    float* dAp_ref = allocate_filled(allocations, B * d, kSentinel);
    float* dAp_parallel = allocate_filled(allocations, B * d, kSentinel);
    float* dDp_ref = allocate_filled(allocations, B * d, kSentinel);
    float* dDp_parallel = allocate_filled(allocations, B * d, kSentinel);

    // Both backward passes consume the same reference forward state.
    launch_backward(false, dx, dDpre, db, dc, dA, dD, ddy, h_ref, dlens,
                    dx_ref, ddpre_ref, db_ref, dc_ref, dAp_ref, dDp_ref,
                    B, T, d);
    launch_backward(true, dx, dDpre, db, dc, dA, dD, ddy, h_ref, dlens,
                    dx_parallel, ddpre_parallel, db_parallel, dc_parallel,
                    dAp_parallel, dDp_parallel, B, T, d);
    check_cuda(cudaDeviceSynchronize(), "backward correctness");
    expect_device_bits("backward d_x", dx_ref, dx_parallel, count);
    expect_device_bits("backward d_Dpre", ddpre_ref, ddpre_parallel, count);
    expect_device_bits("backward d_b", db_ref, db_parallel, count);
    expect_device_bits("backward d_c", dc_ref, dc_parallel, count);
    expect_device_bits("backward d_Ap", dAp_ref, dAp_parallel, B * d);
    expect_device_bits("backward d_Dp", dDp_ref, dDp_parallel, B * d);

    std::printf("PASS B=%d T=%d d=%d tiles=%d bit_identical=forward+backward\n",
                B, T, d, (d + kParallelBlockThreads - 1) / kParallelBlockThreads);

    if (benchmark) {
        for (int block_threads : {32, 64, 128, 256}) {
            const std::string shape = "B" + std::to_string(B) + " T" +
                std::to_string(T) + " d" + std::to_string(d) + " block" +
                std::to_string(block_threads);
            benchmark_pair("forward " + shape,
                [&] { launch_forward(false, dx, dDpre, db, dc, dA, dD, y_ref,
                                     h_ref, dlens, B, T, d); },
                [&, block_threads] {
                    launch_forward(true, dx, dDpre, db, dc, dA, dD, y_parallel,
                                   h_parallel, dlens, B, T, d, block_threads);
                }, 20);
            benchmark_pair("backward " + shape,
                [&] { launch_backward(false, dx, dDpre, db, dc, dA, dD, ddy, h_ref,
                                      dlens, dx_ref, ddpre_ref, db_ref, dc_ref,
                                      dAp_ref, dDp_ref, B, T, d); },
                [&, block_threads] {
                    launch_backward(true, dx, dDpre, db, dc, dA, dD, ddy, h_ref,
                                    dlens, dx_parallel, ddpre_parallel, db_parallel,
                                    dc_parallel, dAp_parallel, dDp_parallel,
                                    B, T, d, block_threads);
                }, 10);
        }
    }
}

}  // namespace

int main() {
    run_case(1, 17, 1, {17}, false);
    run_case(1, 17, 31, {5}, false);
    run_case(2, 19, 32, {19, 7}, false);
    run_case(2, 19, 33, {19, 7}, false);
    run_case(1, 33, 128, {33}, false);
    run_case(2, 19, 129, {19, 7}, false);
    run_case(3, 11, 257, {11, 1, 6}, false);
    run_case(2, 65, 1024, {65, 23}, false);
    run_case(1, 1024, 128, {1024}, true);
    run_case(2, 1024, 256, {1024, 777}, true);
    std::printf("SSM_SCAN_PARALLEL_CUDA_TEST_OK cases=10 comparisons=%d\n",
                comparisons);
    return 0;
}
