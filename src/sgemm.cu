#include <sidewinder/sgemm.cuh>

namespace sidewinder {

// =============================================================================
// Track A.1: Naive Global-Memory FP32 SGEMM (Coalescing Baseline)
// C[M, N] = alpha * A[M, K] * B[K, N] + beta * C[M, N]  (all row-major)
// =============================================================================
//
// Memory Layout (Row-Major):
//   A[row, kk] -> a_ptr[row * K + kk]
//   B[kk, col] -> b_ptr[kk * N + col]
//   C[row, col]-> c_ptr[row * N + col]
//
// Q: Should `threadIdx.x` map to `row` (M) or `col` (N)?
// A: Think about which dimension is contiguous in `B[kk, col]` and `C[row, col]`
//    when adjacent threads `threadIdx.x, threadIdx.x + 1` execute in lockstep!
//
__global__ void sgemm_naive_kernel(SgemmParams params) {
    // TODO [Track A.1]:
    //   1. Compute global `(row, col)` from `blockIdx`, `blockDim`, `threadIdx`.
    //   2. Guard bounds `(row < params.m && col < params.n)`.
    //   3. Accumulate dot product over `kk in [0, params.k)` into a register `acc`.
    //   4. Write `alpha * acc + beta * C[row, col]` (avoid reading C when `beta == 0.0f`).
    const int32_t row = blockIdx.y * blockDim.y + threadIdx.y;
    const int32_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= params.m or col >= params.n) return;

    float acc = 0.0f;

    for (int32_t kk {0}; kk < params.k; ++kk)
        acc += params.a_ptr[row * params.k + kk] *
               params.b_ptr[kk * params.n + col];

    if (params.beta == 0)
        params.c_ptr[row * params.n + col] = params.alpha * acc;
    else
        params.c_ptr[row * params.n + col] = params.alpha * acc + params.beta * params.c_ptr[row * params.n + col];
}

// =============================================================================
// Track A.2: 2D Shared-Memory Tiled FP32 SGEMM
// =============================================================================
//
// ASCII Tiling Diagram (TILE = SgemmTiledConfig::kBlockDim = 16):
//
//           |<-- TILE -->|
//         +--------------+  ---
//         |   B_tile     |   ^
//         |  [TILE][TILE]|  TILE (along K)
//         +--------------+  ---
//   A_tile      C_tile
//  [TILE][TILE] [TILE][TILE]
//
// Q: Why are TWO `__syncthreads()` barriers required inside the `k_tile` loop?
// A: One prevents a Read-After-Write (RAW) hazard before computing on the tile;
//    the other prevents a Write-After-Read (WAR) hazard before the next tile
//    overwrites shared memory.
//
__global__ void sgemm_tiled_2d_kernel(SgemmParams params) {
    // TODO [Track A.2]:
    //   1. Declare `__shared__ float As[kTile][kTile]` and `Bs[kTile][kTile]`.
    //   2. Loop `t` over `ceil_div(params.k, kTile)` tiles:
    //      - Cooperatively load `As[ty][tx]` and `Bs[ty][tx]` with zero-padding
    //        for out-of-bounds `K` or `M/N` coordinates.
    //      - Synchronize, accumulate `kTile` FMAs into `acc`, synchronize again.
    //   3. Bounds-check and write `C[row, col]`.
    int32_t tx = threadIdx.x;
    int32_t ty = threadIdx.y;

    constexpr int32_t kTile = SgemmTiledConfig::kBlockDim;

    int32_t row = blockIdx.y * kTile + ty;
    int32_t col = blockIdx.x * kTile + tx;

    __shared__ float As[kTile][kTile];
    __shared__ float Bs[kTile][kTile];
    float acc = 0.0f;

    for (int32_t t {}; t < ceil_div(params.k, kTile); ++t) {

        int32_t a_col = t*kTile + tx; As[ty][tx] = 0.0f;
        if (row < params.m and a_col < params.k)
            As[ty][tx] = params.a_ptr[row*params.k + a_col];

        int32_t b_row = t*kTile + ty; Bs[ty][tx] = 0.0f;
        if (b_row < params.k and col < params.n)
            Bs[ty][tx] = params.b_ptr[b_row * params.n + col];

        __syncthreads();
        for (int32_t kk {}; kk < kTile; ++kk)
            acc += As[ty][kk] * Bs[kk][tx];
        __syncthreads();
    }
    if (row < params.m and col < params.n) {
        if (params.beta == 0)
            params.c_ptr[row * params.n + col] = params.alpha * acc;
        else
            params.c_ptr[row * params.n + col] = params.alpha * acc + params.beta * params.c_ptr[row * params.n + col];
    }
}

// =============================================================================
// Track A.3: Bank-Conflict-Free Padded + Thread-Coarsened + `float4` SGEMM
// =============================================================================
//
// Configuration: `SgemmVec4Config` (BM=64, BN=64, BK=16, TM=4, TN=4, 256 threads)
//   - Shared Memory A (transposed): `float As[kBK][kBM + kSmemPad]` (kSmemPad = 4)
//   - Shared Memory B             : `float Bs[kBK][kBN + kSmemPad]` (kSmemPad = 4)
//
// Q: Why do we store `As` transposed as `[BK][BM + 4]` instead of `[BM][BK]`?
// A: When computing the outer product `As[kk][row] * Bs[kk][col]`, both `As` and `Bs`
//    are indexed contiguously along `row` / `col`, enabling vectorized `float4`
//    shared-memory loads (`LDS.128`) and eliminating bank conflicts!
//
// Q: Why is `kSmemPad = 4` (16 bytes) instead of `1`?
// A: A padding of `4` floats keeps every row of `As` and `Bs` 16-byte aligned for
//    `float4` accesses while shifting the 32-bank stride!
//
__global__ void sgemm_vec4_coarsened_kernel(SgemmParams params) {
    // TODO [Track A.3]:
    //   1. Declare `As[kBK][kAsStride]` and `Bs[kBK][kBsStride]` in `__shared__`.
    //   2. Allocate register micro-tile `float acc[kTM][kTN]{}` and staging regs
    //      `reg_a[kTM]`, `reg_b[kTN]`.
    //   3. For each K-tile:
    //      - Cooperatively load A and B into `As` (transposed) and `Bs`.
    //        (Use `reinterpret_cast<const float4*>` when M, N, K are multiples of 4,
    //        with a clean scalar fallback for unaligned edge dimensions.)
    //      - `__syncthreads()`
    //      - Inner loop `kk in [0, kBK)`: load `reg_a[0..3]` and `reg_b[0..3]`,
    //        compute 4x4 outer-product FMAs into `acc[tm][tn]`.
    //      - `__syncthreads()`
    //   4. Write the `kTM x kTN` register micro-tile back to `C` (vectorized
    //      `float4` store when aligned, scalar fallback otherwise).
    [[maybe_unused]] const int32_t k = params.k;
}

// =============================================================================
// Off-Hot-Path Host Launcher (`launch_sgemm`)
// =============================================================================
cudaError_t launch_sgemm(
    SgemmVariant variant,
    const SgemmParams& params,
    cudaStream_t stream
) {
    if (variant == SgemmVariant::Naive) {
        constexpr int kBlock = 16;
        const dim3 block(kBlock, kBlock, 1);
        const dim3 grid(ceil_div(params.n, kBlock), ceil_div(params.m, kBlock), 1);
        sgemm_naive_kernel<<<grid, block, 0, stream>>>(params);
    } else if (variant == SgemmVariant::Tiled2D) {
        constexpr int kBlock = SgemmTiledConfig::kBlockDim;
        const dim3 block(kBlock, kBlock, 1);
        const dim3 grid(ceil_div(params.n, kBlock), ceil_div(params.m, kBlock), 1);
        sgemm_tiled_2d_kernel<<<grid, block, 0, stream>>>(params);
    } else if (variant == SgemmVariant::Vec4Coarsened) {
        const dim3 block(SgemmVec4Config::kBlockThreads, 1, 1);
        const dim3 grid(
            ceil_div(params.n, SgemmVec4Config::kBN),
            ceil_div(params.m, SgemmVec4Config::kBM),
            1
        );
        sgemm_vec4_coarsened_kernel<<<grid, block, 0, stream>>>(params);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

} // namespace sidewinder
