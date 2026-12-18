#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace sidewinder {

// =============================================================================
// Shared-Memory XOR Swizzling for Zero-Bank-Conflict 128-bit Accesses
// Goal: Map logical 2D tile coordinates (row, col_vec128) in a shared memory
// tile of shape [Rows, Cols] (where Cols is in __half elements, e.g. 64 or 128)
// to a swizzled physical byte/element offset that eliminates 8-way and 16-way
// bank conflicts on both `cp.async.ca.shared.global` (16B) and
// `ldmatrix.sync.aligned.m8n8.x4.shared.b16` (16B per thread across 8 threads/phase).
// =============================================================================
//
// Q: Why does a naive row-major shared memory tile `smem[row][col]` suffer 8-way
//    bank conflicts during `ldmatrix.sync.aligned.m8n8.x4.shared.b16`?
// A: Shared memory has 32 banks, each 4 bytes (32 bits) wide, wrapping every
//    32 * 4 = 128 bytes (= 64 __half elements).
//    In one phase of `ldmatrix`, 8 threads (e.g., lanes 0..7) simultaneously
//    load eight 16-byte (128-bit = 4-bank-wide) vectors from rows 0..7 at the
//    SAME logical column `col_vec = 0`.
//    For a tile with stride `Cols = 64` __half elements (128 bytes per row):
//      ByteOffset(row, col=0) = row * 128
//      BankIndex(row, col=0)  = (row * 128 / 4) % 32 = (row * 32) % 32 = 0!
//    All 8 threads hit Banks {0, 1, 2, 3} simultaneously -> 8-way bank conflict!
//
// Q: How does XOR swizzling `col_vec_phys = col_vec ^ (row & 0x7)` eliminate
//    both `cp.async` write conflicts and `ldmatrix` read conflicts?
// A: 1. Fixed row, varying `col_vec` in {0..7} (`cp.async` coalesced warp write):
//       XORing with a constant `(row & 0x7)` is a bijection on {0..7}, so 8
//       consecutive threads loading 8 vectors in the same row still map to 8
//       disjoint 4-bank groups covering all 32 banks!
//    2. Fixed `col_vec`, varying `row` in {0..7} (`ldmatrix` 8-row column read):
//       As `row` ranges over 0..7, `col_vec ^ (row & 0x7)` visits every vector
//       slot 0..7 exactly once, spreading the 8 threads across all 32 banks
//       with ZERO bank conflicts!
//
// See `docs/man/01_mma_register_layout_and_xor_swizzling.md` for the full 8x8
// bank table proof.

template <int ColsFp16 = 64>
struct Swizzle128B {
    static_assert(ColsFp16 % 8 == 0, "ColsFp16 must be a multiple of 8 FP16 elements (16 bytes).");
    static constexpr int kVecsPerRow = ColsFp16 / 8;

    // -------------------------------------------------------------------------
    // TODO [Step 1a]: Compute swizzled __half element offset from (row, col_fp16)
    // -------------------------------------------------------------------------
    // Given:
    //   - `row`      : row index within the shared-memory tile (0 <= row < Br or Bc)
    //   - `col_fp16` : logical column index in __half elements (must be a multiple of 8
    //                  for 16-byte aligned `cp.async` and `ldmatrix` pointers)
    // Formula:
    //   1. Convert `col_fp16` to a 128-bit vector index: `vec_col = col_fp16 >> 3`
    //   2. Compute the XOR swizzle mask from `row`:
    //      For `ColsFp16 == 64` (8 vectors/row = 128B/row):
    //        `swizzled_vec_col = vec_col ^ (row & 0x7)`
    //      For `ColsFp16 == 32` (4 vectors/row = 64B/row, 2 rows per 128B bank cycle):
    //        `swizzled_vec_col = vec_col ^ ((row >> 1) & 0x3)`
    //   3. Return `(row * ColsFp16) + (swizzled_vec_col << 3) + (col_fp16 & 0x7)`.
    __device__ __forceinline__ static constexpr int offset(int row, int col_fp16) noexcept {
        // TODO [Step 1a]: Replace identity mapping below with XOR-swizzled offset!
        return row * ColsFp16 + col_fp16;
    }
};

// Convenience wrapper around a raw shared-memory `__half*` base pointer
template <int Rows, int Cols>
struct SwizzledSmemTile {
    __half* base_ptr;

    __device__ __forceinline__ explicit SwizzledSmemTile(__half* ptr) noexcept
        : base_ptr(ptr) {}

    // Returns pointer to the 16-byte aligned vector at logical (row, col_fp16)
    __device__ __forceinline__ __half* ptr(int row, int col_fp16) const noexcept {
        return base_ptr + Swizzle128B<Cols>::offset(row, col_fp16);
    }

    // Converts a generic/shared C++ pointer `__half*` to a 32-bit shared memory
    // byte address required by inline PTX `cp.async` and `ldmatrix` instructions.
    //
    // Q: Why do PTX instructions `cp.async.ca.shared.global` and `ldmatrix` take
    //    a 32-bit `"r"` register for shared memory instead of a 64-bit `"l"` pointer?
    // A: Shared memory resides in a dedicated 32-bit state space (`.shared`) on the SM.
    //    `__cvta_generic_to_shared(ptr)` strips the upper generic virtual address tag
    //    in 0 cycles and yields the 32-bit `.shared` offset directly.
    __device__ __forceinline__ uint32_t smem_u32_addr(int row, int col_fp16) const noexcept {
        return static_cast<uint32_t>(__cvta_generic_to_shared(ptr(row, col_fp16)));
    }
};

} // namespace sidewinder
