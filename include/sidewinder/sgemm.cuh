#pragma once

#include <sidewinder/config.cuh>
#include <cuda_runtime.h>
#include <cstdint>

namespace sidewinder {

enum class SgemmVariant {
    Naive,
    Tiled2D,
    Vec4Coarsened,
};

// =============================================================================
// Track A: Progressive FP32 SGEMM Kernels (src/sgemm.cu)
// =============================================================================
__global__ void sgemm_naive_kernel(SgemmParams params);

__global__ void sgemm_tiled_2d_kernel(SgemmParams params);

__global__ void sgemm_vec4_coarsened_kernel(SgemmParams params);

[[nodiscard]] cudaError_t launch_sgemm(
    SgemmVariant variant,
    const SgemmParams& params,
    cudaStream_t stream = nullptr
);

// =============================================================================
// Off-Hot-Path cuBLAS Baseline Wrapper (src/cublas_baseline.cu)
// =============================================================================
[[nodiscard]] cudaError_t launch_cublas_sgemm(
    const SgemmParams& params,
    cudaStream_t stream = nullptr
);

// =============================================================================
// Off-Hot-Path CPU FP32 Golden Reference (src/reference_cpu.cc)
// =============================================================================
void sgemm_reference_cpu_fp32(
    const float* a_host,
    const float* b_host,
    float* c_ref_host,
    int32_t m,
    int32_t n,
    int32_t k,
    float alpha = 1.0f,
    float beta = 0.0f
);

} // namespace sidewinder
