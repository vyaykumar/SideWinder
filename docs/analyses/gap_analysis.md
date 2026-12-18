# Gap Analysis & Roofline Experiment Log (`Sidewinder v1.0`)

> **Methodology**: Before running each benchmark or Nsight Compute (`ncu`) session, write down your quantitative **pre-experiment hypothesis** using the FP32 roofline equations below. After measuring, record the empirical counters and explain the physical bottleneck responsible for the gap.

---

## 1. FP32 Roofline Reference Equations

### Target Hardware Baselines
- **NVIDIA T4 (`sm_75`)**: 40 SMs, ~8.1 TFLOPS FP32 peak, ~320 GB/s GDDR6 -> Ridge Point $\approx 25.3\text{ FLOP/B}$.
- **NVIDIA L4 (`sm_89`)**: 58 SMs, ~30.3 TFLOPS FP32 peak, ~300 GB/s GDDR6 -> Ridge Point $\approx 101.0\text{ FLOP/B}$.

### Track A: FP32 SGEMM ($C = A \times B$, $M \times N \times K$)
- **FLOPs**: $2 M N K$
- **Compulsory HBM Bytes**: $4 (MK + KN + MN)$
- **Naive Arithmetic Intensity**: Every FMA reads 2 floats (8 B) from HBM/L2 $\implies \text{AI}_{\text{naive}} \approx 0.25\text{ FLOP/B}$ (deeply memory-bound).
- **2D Tiled (`TILE = 16`) Arithmetic Intensity**: Shared memory reuses each loaded element $16\times \implies \text{AI}_{\text{tiled}} \approx 2.0\text{ FLOP/B}$ (still memory-bound on L4, near-bound on T4).
- **Coarsened `float4` (`BM=64, BN=64, BK=16, TM=4, TN=4`)**: Register micro-tile reuses each SMEM load $4\times$ and HBM load $32\times \implies \text{AI}_{\text{vec4}} \gg \text{Ridge Point}$ (compute-bound).

### Track B: FP32 FlashAttention Forward ($B, H, N, d$)
- **FLOPs (Non-Causal)**: $4 B H N^2 d$ (halved if causal)
- **Compulsory HBM Bytes**: $4 \cdot 4 B H N d = 16 B H N d$
- **Compulsory Arithmetic Intensity**: $\frac{N}{4}\text{ FLOP/B}$
- **Streaming Arithmetic Intensity (without L2 reuse of $K, V$)**: $\approx \frac{B_r}{2}\text{ FLOP/B}$

---

## 2. Track A — Progressive SGEMM Hypotheses & Measurements

### Stage A.1: Naive Global-Memory SGEMM
- **Pre-Experiment Hypothesis**:
  - Expected Bottleneck: Global memory bandwidth / `long_scoreboard` stalls ($\text{AI} \approx 0.25\text{ FLOP/B}$).
  - Expected `% cuBLAS`: `< 5%`.
- **Measured Telemetry**: `TODO`

### Stage A.2: 2D Shared-Memory Tiled SGEMM
- **Pre-Experiment Hypothesis**:
  - Expected Bottleneck: Shared memory latency (`short_scoreboard`) + barrier synchronization (`barrier`), with $16\times$ fewer global loads than A.1.
  - Expected `% cuBLAS`: `~15–30%`.
- **Measured Telemetry**: `TODO`

### Stage A.3: Bank-Conflict-Free Padded + Coarsened + `float4` SGEMM
- **Pre-Experiment Hypothesis**:
  - Expected `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum`: `0` (via `+4` float padding).
  - Expected `local_op_ld/st`: `0 B` spill in `ptxas`.
  - Expected `% cuBLAS`: `> 60–75%` of FP32 `cublasSgemm`.
- **Measured Telemetry**: `TODO`

---

## 3. Track B — Fused FP32 FlashAttention Forward Hypothesis & Measurements

- **Pre-Experiment Hypothesis**:
  - `S_ij` never touches HBM; DRAM traffic drops from $\mathcal{O}(N^2)$ to $\mathcal{O}(N^2 / B_r)$.
  - Expected `memcheck` / `racecheck` errors: `0`.
  - Expected `max_abs_err` vs `reference_cpu.cc`: `< 1e-4`.
- **Measured Telemetry**: `TODO`
