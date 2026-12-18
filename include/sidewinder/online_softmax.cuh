#pragma once

#include <sidewinder/config.cuh>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace sidewinder {

// =============================================================================
// Portable Warp-Shuffle Online Softmax Primitives (CUDA C++ / HIP-Compatible)
// =============================================================================
//
// Q: Why do we use `__shfl_xor_sync` (butterfly reduction) instead of shared
//    memory for row-wise max and sum reductions inside a warp?
// A: Register-to-register warp shuffles avoid shared memory traffic and CTA-wide
//    `__syncthreads()` barriers, keeping the inner attention loop in registers.
//
// Q: What changes when porting these primitives to AMD ROCm / HIP?
// A: AMD CDNA (MI250/MI300) and RDNA (default wave64) use 64-lane wavefronts
//    instead of 32-lane warps, so the butterfly loop starts at `offset = warpSize / 2`
//    and uses HIP's `__shfl_xor(val, offset)` (no active-lane mask argument).
//
// Q: What happens in `expf(m_old - m_new)` on the very first K/V tile when
//    `m_old == -INFINITY` and a row is completely masked (`m_new == -INFINITY`)?
// A: `(-INFINITY) - (-INFINITY)` produces `NaN`! Guarding `m_old == -INFINITY`
//    or `m_new == -INFINITY` prevents `NaN` propagation into `O_i` and `l_i`.

struct OnlineSoftmaxState {
    float row_max{-INFINITY};
    float row_sum{0.0f};
};

// Warp-wide butterfly max reduction across `kWarpSize` lanes.
__device__ __forceinline__ float warp_allreduce_max(float val) noexcept {
    // TODO [Track B.1a]: Implement butterfly max reduction using `__shfl_xor_sync`.
    // Q: What initial offset and loop halving sequence covers all `kWarpSize` lanes?
    return val;
}

// Warp-wide butterfly sum reduction across `kWarpSize` lanes.
__device__ __forceinline__ float warp_allreduce_sum(float val) noexcept {
    // TODO [Track B.1b]: Implement butterfly sum reduction using `__shfl_xor_sync`.
    return val;
}

// Given a row's local tile max `tile_max` and tile sum `tile_sum` (already
// reduced across the warp or row), compute the rescaling factor `alpha` for
// the previous running numerator `O_i` and update `state` in place.
__device__ __forceinline__ float update_online_softmax_state(
    OnlineSoftmaxState& state,
    float tile_max,
    float tile_sum
) noexcept {
    // TODO [Track B.1c]:
    //   1. Compute `m_new = fmaxf(state.row_max, tile_max)`.
    //   2. Compute `alpha` safely (handle `state.row_max == -INFINITY`).
    //   3. Update `state.row_sum` and `state.row_max`.
    //   4. Return `alpha` so the caller can rescale `O_i` before adding `P_ij @ V_j`.
    [[maybe_unused]] const float unused_m = tile_max;
    [[maybe_unused]] const float unused_s = tile_sum;
    return 1.0f;
}

} // namespace sidewinder
