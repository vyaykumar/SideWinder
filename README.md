# `sidewinder` v1.0 — Portable FP32 CUDA C++ Kernel Suite

Portable CUDA C++20 GPU kernel suite (HIP-compatible design) progressing from shared-memory tiled and `float4`-vectorized FP32 SGEMM to a fused tiled FP32 FlashAttention forward kernel using warp-shuffle online softmax.

---

## 1. Architecture & Scope (`v1.0`)

- **Track A — Progressive FP32 SGEMM (`src/sgemm.cu`)**:
  1. `sgemm_naive_kernel`: Global-memory coalescing baseline.
  2. `sgemm_tiled_2d_kernel`: 2D `__shared__` memory tiling.
  3. `sgemm_vec4_coarsened_kernel`: Bank-conflict-free padded (`+4` floats), 2D thread-coarsened (`4x4` register micro-tile), `float4`-vectorized SGEMM.
  - Verified against CPU reference & `cublasSgemm`; benchmarked for GFLOPS and `% cuBLAS` parity.
- **Track B — Fused Shared-Memory FP32 FlashAttention Forward (`src/flash_fwd.cu`, `include/sidewinder/online_softmax.cuh`)**:
  - Tiles `Q, K, V` in `__shared__` SRAM without materializing the $N \times N$ score matrix in HBM.
  - Uses warp-shuffle online softmax (`warp_allreduce_max`, `warp_allreduce_sum`, `O_i` rescaling) verified against `src/reference_cpu.cc`.
- **Verification & Profiling**:
  - `compute-sanitizer --tool memcheck` and `--tool racecheck` (`0` errors).
  - `-Xptxas=-v,-warn-lmem-usage,-warn-spills` (`0 B` local memory spill).
  - Nsight Compute (`ncu`) Compute vs. Memory SOL%, Shared Memory Bank Conflicts, Achieved Occupancy, and Warp Stall breakdown.

---

## 2. Two-Preset Build Discipline

Never pass `-G` to optimized or `ncu`-profiled builds; use `-lineinfo` in `Release` for zero-overhead source attribution.

```bash
# 1. Release (Daily Driver, Benchmarks, Sanitizer & ncu Profiling -> build/)
cmake --preset release
cmake --build --preset release -j

# 2. Debug (Emergency cuda-gdb Stepping Only -> build-debug/)
cmake --preset debug
cmake --build --preset debug -j
```

---

## 3. Verification, Benchmarking & Profiling

```bash
# Smoke test + compute-sanitizer (memcheck + racecheck) on non-tile-multiple dims
bash scripts/smoke_test.sh sgemm naive
bash scripts/smoke_test.sh flash

# Track A SGEMM benchmark sweep
./build/sidewinder_bench --mode sgemm --kernel all --m 2048 --n 2048 --k 2048 --check --output results/sgemm_t4.csv

# Track B FlashAttention benchmark sweep
./build/sidewinder_bench --mode flash --batch 2 --heads 8 --seq-len 2048 --head-dim 64 --check --output results/flash_t4.csv

# Nsight Compute (ncu) profiling
bash scripts/profile_ncu_roofline.sh sgemm ./build/sidewinder_bench results/ncu_sgemm
bash scripts/profile_ncu_roofline.sh flash ./build/sidewinder_bench results/ncu_flash

# Empirical roofline plots
python3 scripts/plot_roofline.py --mode sgemm --csv results/sgemm_t4.csv --out results/roofline_sgemm.png
python3 scripts/plot_roofline.py --mode flash --csv results/flash_t4.csv --out results/roofline_flash.png
```
