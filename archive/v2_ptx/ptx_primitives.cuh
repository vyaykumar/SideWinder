#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sidewinder::ptx {

// =============================================================================
// 1. Asynchronous Global-to-Shared Copy Primitives (`cp.async` — SM80+)
// Goal: Issue non-blocking 16-byte (128-bit = 8 x FP16) DMA transfers directly
// from HBM/L2 into SM Shared Memory without consuming RF staging registers.
// =============================================================================
//
// Q: What is the difference between `cp.async.ca.shared.global` and
//    `cp.async.cg.shared.global`?
// A: `.ca` (cache at all levels, L1 + L2) supports 4, 8, and 16-byte copies.
//    `.cg` (cache at global L2 only, bypassing L1 data cache tag lookup) ONLY
//    supports 16-byte copies and avoids polluting L1 with streaming K/V tiles!
//    Either `.ca` or `.cg` with a 16-byte transfer size bypasses the thread's
//    general-purpose registers completely.
//
// Q: What does `cp.async.wait_group N` guarantee?
// A: It stalls the executing warp until at most `N` previously committed
//    `cp.async` groups (`cp.async.commit_group`) remain pending in flight.
//    - `cp_async_wait<1>()`: Used in a 2-stage double-buffered loop when the next
//      stage (`stage ^ 1`) has just been committed, ensuring the current stage
//      (the older group) has landed in shared memory.
//    - `cp_async_wait<0>()`: Drains all pending groups (used before the final loop
//      epilogue or right after prologue Q_i + K_0 + V_0 load if not pipelined).
//    - Remember: `cp.async.wait_group` only orders the CALLING warp's own async
//      copies. You MUST follow it with `__syncthreads()` before warps read rows
//      loaded by OTHER warps in the CTA!

__device__ __forceinline__ void cp_async_16B(
    uint32_t smem_dst_u32,
    const void* gmem_src_ptr
) noexcept {
    // -------------------------------------------------------------------------
    // TODO [Step 2a]: Emit inline PTX for 16-byte asynchronous global->shared copy
    // -------------------------------------------------------------------------
    // PTX Syntax:
    //   asm volatile(
    //       "cp.async.cg.shared.global [%0], [%1], 16;\n"
    //       :: "r"(smem_dst_u32), "l"(gmem_src_ptr)
    //       : "memory"
    //   );
    // Note: `"r"` binds a 32-bit `.u32` shared address; `"l"` binds a 64-bit
    // generic/global `.u64` pointer.
    [[maybe_unused]] const uint32_t dst = smem_dst_u32;
    [[maybe_unused]] const void* src = gmem_src_ptr;
}

__device__ __forceinline__ void cp_async_commit() noexcept {
    // -------------------------------------------------------------------------
    // TODO [Step 2b]: Seal all prior uncommitted `cp.async` ops into a new group
    // -------------------------------------------------------------------------
    // PTX Syntax:
    //   asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int MaxPendingGroups = 0>
__device__ __forceinline__ void cp_async_wait() noexcept {
    static_assert(MaxPendingGroups >= 0 && MaxPendingGroups <= 7,
                  "cp.async.wait_group immediate must be in [0, 7].");
    // -------------------------------------------------------------------------
    // TODO [Step 2c]: Wait until at most `MaxPendingGroups` commit groups remain
    // -------------------------------------------------------------------------
    // PTX Syntax:
    //   asm volatile("cp.async.wait_group %0;\n" :: "n"(MaxPendingGroups) : "memory");
}

// =============================================================================
// 2. Warp-Level Shared-to-Register Matrix Load (`ldmatrix` — SM75+)
// Goal: Cooperatively load four 8x8 FP16 matrices (16x16 tile) or two transposed
// 8x8 FP16 matrices (16x8 tile) from shared memory into warp register fragments
// matching the exact lane layout expected by `mma.sync.aligned.m16n8k16`.
// =============================================================================
//
// Q: How do the 32 threads in a warp supply addresses to `ldmatrix.sync.aligned.m8n8.x4.shared.b16`?
// A: An `.x4` load fetches four 8x8 FP16 sub-matrices:
//      - Matrix 0 (top-left     8x8, rows 0..7,  cols 0..7)  : addresses from lanes 0..7
//      - Matrix 1 (bottom-left  8x8, rows 8..15, cols 0..7)  : addresses from lanes 8..15
//      - Matrix 2 (top-right    8x8, rows 0..7,  cols 8..15) : addresses from lanes 16..23
//      - Matrix 3 (bottom-right 8x8, rows 8..15, cols 8..15) : addresses from lanes 24..31
//    For lane `t` in [0, 31]:
//      `row_in_16x16 = (t & 0x7) + ((t & 0x8) != 0 ? 8 : 0)`  (Wait: carefully check whether
//      Matrix 1 is bottom-left (rows 8..15, cols 0..7) or top-right (rows 0..7, cols 8..15)
//      for your fragment order `a[0..3]`! See `docs/man/01_mma_register_layout_and_xor_swizzling.md`
//      Section 2 for the exact `m16n8k16` A-fragment vs B-fragment ordering!)
//
// Q: Why do we need `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16` for `V_j`?
// A: In $S_{ij} = Q_i K_j^T$, $K_j$ is stored row-major as $[B_c, d]$ in shared memory,
//    so $K_j^T$ has $K$-dimension along the contiguous $d$ rows — non-transposed
//    `ldmatrix` directly loads the columns of $K_j^T$!
//    However, in $O_i \mathrel{+}= P_{ij} V_j$, the B-operand of `mma.sync` is $V_j$
//    of shape $[B_c, d]$, where the reduction dimension $K = B_c$ runs Vertically
//    down the rows of $V_j$ while $d$ runs Horizontally! Because `mma.sync.m16n8k16.row.col`
//    requires the B-operand to be column-major (contiguous along the $K$ reduction axis),
//    `.trans` transposes each 8x8 FP16 sub-matrix in hardware on the fly as it moves
//    from shared memory into registers!

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t (&reg_dst)[4],
    uint32_t smem_row_addr_u32
) noexcept {
    // -------------------------------------------------------------------------
    // TODO [Step 2d]: Emit `ldmatrix.sync.aligned.m8n8.x4.shared.b16`
    // -------------------------------------------------------------------------
    // PTX Syntax:
    //   asm volatile(
    //       "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
    //       : "=r"(reg_dst[0]), "=r"(reg_dst[1]), "=r"(reg_dst[2]), "=r"(reg_dst[3])
    //       : "r"(smem_row_addr_u32)
    //   );
    reg_dst[0] = 0u;
    reg_dst[1] = 0u;
    reg_dst[2] = 0u;
    reg_dst[3] = 0u;
    [[maybe_unused]] const uint32_t addr = smem_row_addr_u32;
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t (&reg_dst)[2],
    uint32_t smem_row_addr_u32
) noexcept {
    // -------------------------------------------------------------------------
    // TODO [Step 2e]: Emit `ldmatrix.sync.aligned.m8n8.x2.shared.b16`
    // (Used when loading an 8x16 B-operand tile of K_j^T for m16n8k16)
    // -------------------------------------------------------------------------
    // PTX Syntax:
    //   asm volatile(
    //       "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
    //       : "=r"(reg_dst[0]), "=r"(reg_dst[1])
    //       : "r"(smem_row_addr_u32)
    //   );
    reg_dst[0] = 0u;
    reg_dst[1] = 0u;
    [[maybe_unused]] const uint32_t addr = smem_row_addr_u32;
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t (&reg_dst)[2],
    uint32_t smem_row_addr_u32
) noexcept {
    // -------------------------------------------------------------------------
    // TODO [Step 2f]: Emit `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16`
    // (Used when loading a 16x8 tile of V_j and transposing 8x8 blocks in hardware)
    // -------------------------------------------------------------------------
    // PTX Syntax:
    //   asm volatile(
    //       "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
    //       : "=r"(reg_dst[0]), "=r"(reg_dst[1])
    //       : "r"(smem_row_addr_u32)
    //   );
    reg_dst[0] = 0u;
    reg_dst[1] = 0u;
    [[maybe_unused]] const uint32_t addr = smem_row_addr_u32;
}

// =============================================================================
// 3. Tensor Core Matrix Multiply-Accumulate (`mma.sync.aligned.m16n8k16`)
// Goal: Compute D (16x8 FP32) = A (16x16 FP16, row-major) * B (16x8 FP16, col-major)
//                             + C (16x8 FP32) across 32 threads in a warp.
// =============================================================================
//
// Q: How many registers per thread does `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
//    require for A, B, and C/D?
// A: Across 32 lanes:
//    - Fragment A (16 * 16 = 256 FP16 elements) -> 8 FP16s/thread = cuatro 32-bit `.b32` regs (`a[4]`)
//    - Fragment B (16 * 8  = 128 FP16 elements) -> 4 FP16s/thread = two   32-bit `.b32` regs (`b[2]`)
//    - Fragment C/D (16 * 8 = 128 FP32 elements) -> 4 FP32s/thread = four  32-bit `.f32` regs (`d[4]`)

__device__ __forceinline__ void mma_sync_m16n8k16_f32_f16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2],
    const float (&c)[4]
) noexcept {
    // -------------------------------------------------------------------------
    // TODO [Step 2g]: Emit `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`
    // -------------------------------------------------------------------------
    // PTX Syntax:
    //   asm volatile(
    //       "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    //       "{%0, %1, %2, %3}, "
    //       "{%4, %5, %6, %7}, "
    //       "{%8, %9}, "
    //       "{%10, %11, %12, %13};\n"
    //       : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
    //       : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
    //         "r"(b[0]), "r"(b[1]),
    //         "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    //   );
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    [[maybe_unused]] const uint32_t a0 = a[0] ^ b[0];
}

// Packs two FP32 values into a single 32-bit register containing `half2` (`.b32`)
// for converting rescaled FP32 probabilities P_ij into FP16 A-fragments for `P_ij @ V_j`.
__device__ __forceinline__ uint32_t pack_fp32x2_to_half2_b32(float x, float y) noexcept {
    const __half2 h2 = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

} // namespace sidewinder::ptx
