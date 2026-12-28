#pragma once
// Minimal toolkit-free declaration for the pod-t4-fp16 Clang syntax pass only.
// This is not a CUDA implementation and is never linked or executed.
// Mirrors tools/bf16_stage0/include/cuda_bf16.h for the __half type used by
// the sm_75 FP16 WMMA kernel in src/model.cu.
#include <cstdint>

struct __half_raw {
    uint16_t __x;
};

struct __half : __half_raw {
    __host__ __device__ __half() = default;
    __host__ __device__ __half(const __half_raw& raw) : __half_raw(raw) {}
};

static_assert(sizeof(__half) == sizeof(uint16_t), "FP16 stub size");
