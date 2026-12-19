# Sidewinder v1.0 — Live Engineering Journal

> Format: `Entry -> Hypothesis -> Kernel Design -> PTXAS / Sanitizer / GFLOPS / NCU Result -> Root Cause & AMD HIP Note`

---

## Day 1 (Dec 18, 2026) — Repo Pivot, Hygiene & Plumbing Smoke Test

- **Pivot**: Scoped `Sidewinder v1.0` to portable **FP32 CUDA C++** (zero inline PTX, zero PyTorch/LibTorch, HIP-compatible) covering Track A (Progressive SGEMM vs `cuBLAS`) and Track B (Fused Shared-Memory FlashAttention Forward vs CPU reference).
- **v2.0 Archive**: Moved `ptx_primitives.cuh`, `swizzle.cuh`, `01_mma_register_layout_and_xor_swizzling.md`, `02_cp_async_and_online_softmax_math.md` (Section 1), and `validate_pytorch.py` into `archive/v2_ptx/`.
- **Build Discipline**: Configured `CMakePresets.json` with `release` (`-O3 -DNDEBUG -lineinfo -Xptxas=-v,-warn-lmem-usage,-warn-spills`) and `debug` (`-O0 -g -G` for `cuda-gdb` only).
- **Next**: Initialize Git (`Commit 0`), run Colab T4 (`sm_75`) `Release` build + `cublasSgemm` baseline, and begin Track A.1 (`sgemm_naive_kernel`).
- **AMD ROCm / HIP Note**: All `v1.0` kernels avoid NVIDIA-only PTX, so `hipify-perl` / `hipify-clang` maps `cuda*` runtime calls 1:1 to `hip*` and `__shfl_xor_sync` to `__shfl_xor` (adjusting `kWarpSize` for 64-lane CDNA wavefronts).

---

## Day 2 (Dec 19, 2026) — Track A.1 (`sgemm_naive_kernel`)

- **Hypothesis**: Coalesced global-memory baseline (`threadIdx.x -> col`, `threadIdx.y -> row`), zero shared memory, zero barriers. Memory-bandwidth bound on large matrices (`long_scoreboard`).
- **Kernel Design**: 16×16 thread blocks, `grid(ceil_div(N, 16), ceil_div(M, 16))`, scalar register accumulator `acc`, branch on `beta == 0.0f` to avoid unnecessary HBM read of `C`.
- **PTXAS / Sanitizer / Correctness (`Tesla_T4`, `sm_75`, CUDA 13.0, `130×131×67`)**:
  - `ptxas`: `sm_75`: 52 regs, 0 barriers, `400 B cmem[0]`, **0 B spill** (`sm_80`: 32 regs; `sm_86/89`: 40 regs).
  - Correctness (`--check`): **PASS** (`max_abs = 3.34e-06`, `max_rel = 2.18e-03`).
  - `compute-sanitizer`: `memcheck` = **0 errors**, `racecheck` = **0 hazards (0 errors, 0 warnings)**.
  - Timing (`130×131×67`): `p50 = 0.0146 ms` (`156.4 GFLOPS`, `1.9%` FP32 peak). *(Tiny matrix dominated by `cuBLAS` launch overhead; true throughput comparison at `M=N=K >= 1024`.)*
- **AMD ROCm / HIP Note**: `sgemm_naive_kernel` translates 1:1 via `hipify-perl` with zero changes.
