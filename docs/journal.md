# Sidewinder v1.0 — Live Engineering Journal

> Format: `Entry -> Hypothesis -> Kernel Design -> PTXAS / Sanitizer / GFLOPS / NCU Result -> Root Cause & AMD HIP Note`

---

## Day 1 (Dec 18, 2026) — Repo Pivot, Hygiene & Plumbing Smoke Test

- **Pivot**: Scoped `Sidewinder v1.0` to portable **FP32 CUDA C++** (zero inline PTX, zero PyTorch/LibTorch, HIP-compatible) covering Track A (Progressive SGEMM vs `cuBLAS`) and Track B (Fused Shared-Memory FlashAttention Forward vs CPU reference).
- **v2.0 Archive**: Moved `ptx_primitives.cuh`, `swizzle.cuh`, `01_mma_register_layout_and_xor_swizzling.md`, `02_cp_async_and_online_softmax_math.md` (Section 1), and `validate_pytorch.py` into `archive/v2_ptx/`.
- **Build Discipline**: Configured `CMakePresets.json` with `release` (`-O3 -DNDEBUG -lineinfo -Xptxas=-v,-warn-lmem-usage,-warn-spills`) and `debug` (`-O0 -g -G` for `cuda-gdb` only).
- **Next**: Initialize Git (`Commit 0`), run Colab T4 (`sm_75`) `Release` build + `cublasSgemm` baseline, and begin Track A.1 (`sgemm_naive_kernel`).
- **AMD ROCm / HIP Note**: All `v1.0` kernels avoid NVIDIA-only PTX, so `hipify-perl` / `hipify-clang` maps `cuda*` runtime calls 1:1 to `hip*` and `__shfl_xor_sync` to `__shfl_xor` (adjusting `kWarpSize` for 64-lane CDNA wavefronts).
