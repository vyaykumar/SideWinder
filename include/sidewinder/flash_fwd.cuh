#pragma once

#include <sidewinder/config.cuh>
#include <cuda_runtime.h>
#include <cstdint>

namespace sidewinder {

// =============================================================================
// Track B: Fused Shared-Memory FP32 FlashAttention Forward (src/flash_fwd.cu)
// =============================================================================
template <typename Config>
__global__ void flash_attn_fwd_kernel(FlashAttnParams params);

[[nodiscard]] cudaError_t launch_flash_attn_fwd(
    const FlashAttnParams& params,
    cudaStream_t stream = nullptr
);

// =============================================================================
// Off-Hot-Path CPU FP32 Golden Reference (src/reference_cpu.cc)
// =============================================================================
void flash_attn_reference_cpu_fp32(
    const float* q_host,
    const float* k_host,
    const float* v_host,
    float* o_ref_fp32,
    int32_t batch_size,
    int32_t num_heads,
    int32_t seq_len,
    int32_t head_dim,
    bool is_causal = false
);

} // namespace sidewinder
