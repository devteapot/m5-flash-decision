#pragma once
// Minimal toolkit-free declaration for the Stage 0 Clang syntax pass only.
// This is not a CUDA implementation and is never linked or executed.
#include <cstdint>

struct __nv_bfloat16_raw {
    uint16_t __x;
};

struct __nv_bfloat16 : __nv_bfloat16_raw {
    __host__ __device__ __nv_bfloat16() = default;
    __host__ __device__ __nv_bfloat16(const __nv_bfloat16_raw& raw)
        : __nv_bfloat16_raw(raw) {}
};

static_assert(sizeof(__nv_bfloat16) == sizeof(uint16_t), "BF16 stub size");
