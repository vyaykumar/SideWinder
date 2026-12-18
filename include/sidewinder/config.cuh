#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace sidewinder {

// =============================================================================
// Error Checking & Portable Indexing Helpers
// =============================================================================
#define SW_CUDA_CHECK(expr)                                                      \
    do {                                                                         \
        cudaError_t err__ = (expr);                                              \
        if (err__ != cudaSuccess) {                                              \
            std::fprintf(stderr, "[CUDA ERROR] %s:%d: %s (%s)\n",                \
                         __FILE__, __LINE__, #expr, cudaGetErrorString(err__));  \
            std::exit(EXIT_FAILURE);                                             \
        }                                                                        \
    } while (0)

[[nodiscard]] constexpr int ceil_div(int a, int b) noexcept {
    return (a + b - 1) / b;
}

// =============================================================================
// Portable GPU Architecture Constants (CUDA -> AMD ROCm/HIP Mapping)
// =============================================================================
// CUDA: 32-thread warp (mask = 0xffffffffu), 32 x 4B shared-memory banks.
// AMD CDNA/RDNA (HIP): 64-lane wavefront (or 32 in RDNA wave32), 64 KB LDS.
// Keeping warp size parameterized makes `__shfl_xor_sync` / `__shfl_down_sync`
// trivial to port to HIP's `__shfl_xor` / `__shfl_down`.
inline constexpr int kWarpSize = 32;
inline constexpr uint32_t kFullWarpMask = 0xffffffffu;
inline constexpr int kSmemBanks = 32;
inline constexpr int kVec4Elems = 4; // 128-bit float4 = 4 x FP32 = 16 bytes

// =============================================================================
// Track A: FP32 SGEMM Tile Configurations (C[M, N] = A[M, K] * B[K, N])
// =============================================================================
struct SgemmTiledConfig {
    static constexpr int kTile = 32; // 32x32 thread block = 1024 threads (or 16x16 = 256)
    static constexpr int kBlockDim = 16; // 16x16 = 256 threads/block
};

struct SgemmVec4Config {
    // Block tile output dimensions: BM x BN, K-slice: BK
    // Each thread computes a TM x TN register micro-tile.
    static constexpr int kBM = 64;
    static constexpr int kBN = 64;
    static constexpr int kBK = 16;
    static constexpr int kTM = 4;
    static constexpr int kTN = 4;
    static constexpr int kThreadsM = kBM / kTM; // 16
    static constexpr int kThreadsN = kBN / kTN; // 16
    static constexpr int kBlockThreads = kThreadsM * kThreadsN; // 256 threads

    // Bank-conflict-free padding (+4 floats = 16 bytes keeps float4 alignment!)
    static constexpr int kSmemPad = 4;
    static constexpr int kAsStride = kBM + kSmemPad; // Transposed A: [BK][BM + pad]
    static constexpr int kBsStride = kBN + kSmemPad; // B: [BK][BN + pad]
};

struct SgemmParams {
    const float* __restrict__ a_ptr{nullptr};
    const float* __restrict__ b_ptr{nullptr};
    float* __restrict__ c_ptr{nullptr};
    int32_t m{1024};
    int32_t n{1024};
    int32_t k{1024};
    float alpha{1.0f};
    float beta{0.0f};
};

// =============================================================================
// Track B: FP32 Fused FlashAttention Forward Configuration
// =============================================================================
// Layout: [Batch, NumHeads, SeqLen, HeadDim] contiguous row-major in HBM.
//
// SMEM Budget Check (T4 sm_75 = 48 KB default / 64 KB max; L4 sm_89 = 100 KB):
//   Q_i [Br, d] + K_j [Bc, d] + V_j [Bc, d] + S_ij [Br, Bc] (in FP32, 4B/elem)
//   For Br = 32, Bc = 32, d_head = 64:
//     (32*64 + 32*64 + 32*64 + 32*32) * 4B = 7168 * 4B = 28,672 B (28 KB).
//     Fits inside 48 KB default SMEM with 0 dynamic-SMEM opt-in needed!
template <int Br_, int Bc_, int DHead_, int NumWarps_ = 4>
struct FlashTileConfig {
    static constexpr int kBr = Br_;
    static constexpr int kBc = Bc_;
    static constexpr int kDHead = DHead_;
    static constexpr int kNumWarps = NumWarps_;
    static constexpr int kBlockThreads = kNumWarps * kWarpSize;

    // +4 floats padding on K/V/S rows avoids 32-bank conflicts while preserving float4 alignment
    static constexpr int kSmemPad = 4;
    static constexpr int kStrideD = kDHead + kSmemPad;
    static constexpr int kStrideBc = kBc + kSmemPad;

    static constexpr size_t kSmemElemsQ = static_cast<size_t>(kBr) * kStrideD;
    static constexpr size_t kSmemElemsK = static_cast<size_t>(kBc) * kStrideD;
    static constexpr size_t kSmemElemsV = static_cast<size_t>(kBc) * kStrideD;
    static constexpr size_t kSmemElemsS = static_cast<size_t>(kBr) * kStrideBc;
    static constexpr size_t kSmemTotalElems =
        kSmemElemsQ + kSmemElemsK + kSmemElemsV + kSmemElemsS;
    static constexpr size_t kSmemBytes = kSmemTotalElems * sizeof(float);
};

using DefaultFlashConfigD64  = FlashTileConfig<32, 32, 64, 4>;
using DefaultFlashConfigD128 = FlashTileConfig<16, 16, 128, 4>;

struct FlashAttnParams {
    const float* __restrict__ q_ptr{nullptr};
    const float* __restrict__ k_ptr{nullptr};
    const float* __restrict__ v_ptr{nullptr};
    float* __restrict__ o_ptr{nullptr};

    int32_t batch_size{1};
    int32_t num_heads{1};
    int32_t seq_len{1024};
    int32_t head_dim{64};

    float softmax_scale{0.125f}; // 1.0f / sqrtf(head_dim)
    bool is_causal{false};
};

// =============================================================================
// Roofline FLOPs & Compulsory HBM Traffic Formulas (FP32 = 4 bytes/elem)
// =============================================================================
[[nodiscard]] constexpr double compute_sgemm_flops(
    int64_t m,
    int64_t n,
    int64_t k
) noexcept {
    return 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
}

[[nodiscard]] constexpr double compute_sgemm_compulsory_bytes(
    int64_t m,
    int64_t n,
    int64_t k
) noexcept {
    return static_cast<double>(m * k + k * n + m * n) * static_cast<double>(sizeof(float));
}

[[nodiscard]] constexpr double compute_flash_fwd_flops(
    int64_t batch,
    int64_t heads,
    int64_t seq_len,
    int64_t head_dim,
    bool is_causal = false
) noexcept {
    const double full_flops = 4.0 * static_cast<double>(batch)
                                  * static_cast<double>(heads)
                                  * static_cast<double>(seq_len)
                                  * static_cast<double>(seq_len)
                                  * static_cast<double>(head_dim);
    return is_causal ? (0.5 * full_flops) : full_flops;
}

[[nodiscard]] constexpr double compute_flash_compulsory_hbm_bytes(
    int64_t batch,
    int64_t heads,
    int64_t seq_len,
    int64_t head_dim
) noexcept {
    return 4.0 * static_cast<double>(batch)
               * static_cast<double>(heads)
               * static_cast<double>(seq_len)
               * static_cast<double>(head_dim)
               * static_cast<double>(sizeof(float));
}

struct ValidationMetrics {
    double max_abs_err{0.0};
    double max_rel_err{0.0};
    double mean_abs_err{0.0};
    double rmse{0.0};
    bool passed{false};
};

[[nodiscard]] ValidationMetrics compare_against_reference_fp32(
    const float* got_host,
    const float* ref_host,
    size_t total_elements,
    double abs_tol = 1.0e-4,
    double rel_tol = 1.0e-4
);

} // namespace sidewinder
