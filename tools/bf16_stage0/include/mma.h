#pragma once
// Minimal toolkit-free WMMA declarations for the Stage 0 Clang syntax pass.
// This is not a CUDA implementation and is never linked or executed.

namespace nvcuda {
namespace wmma {

struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
struct col_major {};
struct mem_row_major_t {};
constexpr mem_row_major_t mem_row_major{};

template <typename Use, int M, int N, int K, typename T, typename... Layout>
struct fragment {};

template <typename Fragment, typename T>
__host__ __device__ void fill_fragment(Fragment&, T) {}

template <typename Fragment, typename T>
__host__ __device__ void load_matrix_sync(Fragment&, const T*, int) {}

template <typename C, typename A, typename B, typename D>
__host__ __device__ void mma_sync(C&, const A&, const B&, const D&) {}

template <typename T, typename Fragment, typename Layout>
__host__ __device__ void store_matrix_sync(T*, const Fragment&, int, Layout) {}

}  // namespace wmma
}  // namespace nvcuda
