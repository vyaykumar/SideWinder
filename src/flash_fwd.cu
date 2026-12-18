#include <sidewinder/flash_fwd.cuh>
#include <sidewinder/online_softmax.cuh>

namespace sidewinder {

// =============================================================================
// Track B: Fused Shared-Memory FP32 FlashAttention Forward Kernel
// Portable CUDA C++ (HIP-compatible, zero inline PTX)
// =============================================================================
// Grid Geometry:
//   - blockIdx.x : Query row-tile index `q_tile` in [0, ceil_div(seq_len, kBr))
//   - blockIdx.y : Attention head index `head`   in [0, num_heads)
//   - blockIdx.z : Batch index `batch`           in [0, batch_size)
// Block Geometry:
//   - threadIdx.x: Thread index `tid` in [0, Config::kBlockThreads) (4 warps = 128 threads)
//
// Shared Memory Layout (`extern __shared__ float smem[]`):
//   +------------------------+-------------------------------+
//   | smem_Q [Br][d + pad]   | Stationary query tile         |
//   | smem_K [Bc][d + pad]   | Streamed key tile             |
//   | smem_V [Bc][d + pad]   | Streamed value tile           |
//   | smem_S [Br][Bc + pad]  | On-chip attention score/prob  |
//   +------------------------+-------------------------------+
//   Total for Br=32, Bc=32, d=64, pad=4: ~30.5 KB (fits 48 KB default SMEM).
//
// Q: Why does keeping `S_ij` in `__shared__` SRAM instead of HBM yield a
//    major speedup even without Tensor Cores?
// A: Standard attention writes & reads an O(N^2) matrix in HBM. Here, `S_ij`
//    and `P_ij` live strictly in on-chip SRAM; only `Q, K, V, O` touch HBM!
//
// Q: How should each warp (or thread) map to rows of `Q_i` (`Br = 32`) during
//    `S_ij = Q_i @ K_j^T`, online softmax, and `O_i += P_ij @ V_j`?
// A: With 4 warps and `Br = 32`, each warp can own `Br / 4 = 8` rows (or 1 warp
//    per row-group) — or 1 thread per row / 1 warp per row with warp-shuffle
//    reductions across `Bc`! Design your row-to-warp mapping cleanly so
//    `warp_allreduce_max` / `warp_allreduce_sum` in `online_softmax.cuh` map 1:1.
//
template <typename Config>
__global__ void flash_attn_fwd_kernel(FlashAttnParams params) {
    constexpr int kBr      = Config::kBr;
    constexpr int kBc      = Config::kBc;
    constexpr int kDHead   = Config::kDHead;
    constexpr int kStrideD = Config::kStrideD;
    constexpr int kStrideBc = Config::kStrideBc;

    const int tid       = static_cast<int>(threadIdx.x);
    const int q_tile    = static_cast<int>(blockIdx.x);
    const int head_idx  = static_cast<int>(blockIdx.y);
    const int batch_idx = static_cast<int>(blockIdx.z);

    const int64_t bh_offset =
        (static_cast<int64_t>(batch_idx) * params.num_heads + head_idx) *
        static_cast<int64_t>(params.seq_len) * params.head_dim;

    const float* __restrict__ gQ = params.q_ptr + bh_offset;
    const float* __restrict__ gK = params.k_ptr + bh_offset;
    const float* __restrict__ gV = params.v_ptr + bh_offset;
    float* __restrict__       gO = params.o_ptr + bh_offset;

    extern __shared__ float smem_raw[];
    float* smem_Q = smem_raw;
    float* smem_K = smem_Q + Config::kSmemElemsQ;
    float* smem_V = smem_K + Config::kSmemElemsK;
    float* smem_S = smem_V + Config::kSmemElemsV;

    // TODO [Track B.2]:
    //   1. Cooperatively load `Q_i` rows `[q_tile * kBr, (q_tile + 1) * kBr)` into `smem_Q`
    //      (zero-pad rows >= `params.seq_len`).
    //   2. Initialize per-row `OnlineSoftmaxState` (`row_max = -INFINITY`, `row_sum = 0.0f`)
    //      and per-row output accumulator `O_i` (in registers or shared memory).
    //   3. Loop `kv_tile` over `[0, max_kv_tiles)` (respecting `params.is_causal`):
    //        a. Cooperatively load `K_j` and `V_j` into `smem_K` and `smem_V`; `__syncthreads()`.
    //        b. Compute `S_ij = (Q_i @ K_j^T) * params.softmax_scale` into `smem_S`,
    //           setting out-of-bounds (`col >= seq_len`) and causal (`col > row`) to `-INFINITY`.
    //        c. `__syncthreads()`.
    //        d. Compute row-wise `tile_max` and `P_ij = expf(S_ij - m_new)`, rescale `O_i` via
    //           `update_online_softmax_state`, and accumulate `O_i += P_ij @ V_j`.
    //        e. `__syncthreads()` before next `kv_tile` overwrites `smem_K` / `smem_V`.
    //   4. Epilogue: divide `O_i` by `row_sum` (guarding `row_sum == 0.0f`) and write to `gO`.

    [[maybe_unused]] const int unused_vars =
        tid + q_tile + kBr + kBc + kDHead + kStrideD + kStrideBc;
    if (tid == -1) {
        gO[0] = gQ[0] + gK[0] + gV[0] + smem_S[0];
    }
}

// =============================================================================
// Off-Hot-Path Host Kernel Launcher (`launch_flash_attn_fwd`)
// =============================================================================
namespace {

template <typename Config>
cudaError_t launch_flash_attn_fwd_impl(
    const FlashAttnParams& params,
    cudaStream_t stream
) {
    constexpr size_t kSmemBytes = Config::kSmemBytes;
    auto kernel_fn = flash_attn_fwd_kernel<Config>;

    if constexpr (kSmemBytes > 48 * 1024) {
        cudaError_t attr_err = cudaFuncSetAttribute(
            kernel_fn,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmemBytes)
        );
        if (attr_err != cudaSuccess) {
            return attr_err;
        }
    }

    const dim3 grid(
        static_cast<unsigned int>(ceil_div(params.seq_len, Config::kBr)),
        static_cast<unsigned int>(params.num_heads),
        static_cast<unsigned int>(params.batch_size)
    );
    const dim3 block(static_cast<unsigned int>(Config::kBlockThreads), 1, 1);

    kernel_fn<<<grid, block, kSmemBytes, stream>>>(params);
    return cudaGetLastError();
}

} // namespace

cudaError_t launch_flash_attn_fwd(
    const FlashAttnParams& params,
    cudaStream_t stream
) {
    if (params.head_dim == 64) {
        return launch_flash_attn_fwd_impl<DefaultFlashConfigD64>(params, stream);
    } else if (params.head_dim == 128) {
        return launch_flash_attn_fwd_impl<DefaultFlashConfigD128>(params, stream);
    }
    return cudaErrorInvalidValue;
}

} // namespace sidewinder
