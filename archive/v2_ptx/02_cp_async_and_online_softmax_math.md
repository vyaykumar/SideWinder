# Hardware Reference Manual 02: `cp.async` Double-Buffering Pipeline & Online Softmax Mathematics

This manual specifies the hardware state machine for `cp.async` double-buffering on Ampere/Ada/Hopper and derives the numerically stable single-pass recurrence for FlashAttention-2 online softmax.

---

## 1. `cp.async` Hardware Pipeline & Synchronization Semantics

Traditional GPU shared-memory staging executes a two-hop load via the thread's register file:
1. `LDG.E.128 R_tmp, [gmem_addr]` (Global HBM $\to$ L2 $\to$ L1 $\to$ RF staging registers `R_tmp[0..3]`)
2. `STS.128 [smem_addr], R_tmp` (RF staging registers $\to$ Shared Memory)

This wastes 4 to 16 registers per thread just to hold in-flight load values and introduces a false read-after-write dependency on `R_tmp` before `STS` can issue.

### 1.1 Direct Global-to-Shared Bypass (`cp.async.cg.shared.global`)

On `sm_80+`, `cp.async.cg.shared.global [smem_u32], [gmem_u64], 16` instructs the LSU/L1TEX unit to route the 16-byte cache line response directly from L2 into Shared Memory without allocating any destination register in the thread's RF.

### 1.2 2-Stage Double-Buffered Pipeline State Machine

Let `smem_K[2]` and `smem_V[2]` be a 2-stage circular ring buffer in shared memory (`stage = kv_tile & 1`, `next_stage = stage ^ 1`):

```text
Prologue (before K/V loop):
  1. Issue cp.async for Q_i     -> smem_Q
  2. Issue cp.async for K_0,V_0 -> smem_K[0], smem_V[0]
  3. cp.async.commit_group              # Group #0 = {Q_i, K_0, V_0}

Iteration kv_tile = j (0 <= j < Tc):
  stage      = j & 1
  next_stage = stage ^ 1

  if (j + 1 < Tc):
      Issue cp.async for K_{j+1}, V_{j+1} -> smem_K[next_stage], smem_V[next_stage]
      cp.async.commit_group             # Now 2 groups in flight: {stage (older), next_stage (newer)}
      cp.async.wait_group 1             # Wait until <= 1 group remains -> Guarantees `stage` is complete!
  else:
      cp.async.wait_group 0             # Final iteration: drain all remaining groups

  __syncthreads()                       # Cross-warp barrier: all 4 warps see smem_K[stage], smem_V[stage]
  Compute S_ij = Q_i @ K_j^T, Online Softmax, O_i += P_ij @ V_j using smem_K[stage], smem_V[stage]
  __syncthreads()                       # Protect smem_K[stage] before iteration j+2 overwrites it!
```

> **Why Two `__syncthreads()` Calls Are Necessary in the Loop**:
> 1. **Post-Wait Barrier**: `cp.async.wait_group N` is a **per-thread/per-warp** ordering fence. Since all 4 warps cooperatively load the $B_c \times d$ tile of $K_j$ and $V_j$, Warp 0 reads rows of $K_j$ that were loaded by Warps 1, 2, and 3. A CTA-wide `__syncthreads()` after `cp.async.wait_group` guarantees the entire tile is visible to all warps.
> 2. **WAR (Write-After-Read) Hazard Barrier**: At the start of iteration $j+1$, `next_stage = (j+1) ^ 1 = j & 1 = stage` will be overwritten by the prefetch of tile $j+2$. The trailing `__syncthreads()` (or placing the prefetch of $j+1$ after ensuring buffer `next_stage` is no longer read) prevents fast warps from overwriting a shared-memory buffer while a slow warp is still executing `ldmatrix` on it.

---

## 2. Online Softmax & Output Rescaling Derivation (FlashAttention-2)

Given a query row $q_i \in \mathbb{R}^{1 \times d}$ and $T_c = N / B_c$ blocks of keys $K^{(j)} \in \mathbb{R}^{B_c \times d}$ and values $V^{(j)} \in \mathbb{R}^{B_c \times d}$ for $j = 0, \dots, T_c - 1$:

Let $S_i^{(j)} = \frac{q_i (K^{(j)})^T}{\sqrt{d}} \in \mathbb{R}^{1 \times B_c}$ be the local block of attention logits.

### 2.1 Inductive State Variables

After processing block $j$, each row maintains three quantities in registers:
1. **Running Row Maximum** $m_i^{(j)} \in \mathbb{R}$:
   $$m_i^{(j)} = \max\!\left(m_i^{(j-1)},\; \max_{1 \le c \le B_c} S_{i,c}^{(j)}\right), \qquad m_i^{(-1)} = -\infty$$
2. **Running Exponential Normalizer** $\ell_i^{(j)} \in \mathbb{R}$:
   $$\ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \sum_{c=1}^{B_c} e^{S_{i,c}^{(j)} - m_i^{(j)}}, \qquad \ell_i^{(-1)} = 0$$
3. **Unnormalized Output Numerator** $\tilde{O}_i^{(j)} \in \mathbb{R}^{1 \times d}$:
   $$\tilde{O}_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \tilde{O}_i^{(j-1)} + \tilde{P}_i^{(j)} V^{(j)}, \qquad \text{where } \tilde{P}_{i,c}^{(j)} = e^{S_{i,c}^{(j)} - m_i^{(j)}}$$

### 2.2 Epilogue Exactness Proof

By induction over $j = 0, \dots, T_c - 1$, telescoping the exponential factors $e^{m_i^{(j-1)} - m_i^{(j)}}$ yields:

$$\tilde{O}_i^{(T_c - 1)} = \sum_{j=0}^{T_c - 1} \sum_{c=1}^{B_c} e^{S_{i,c}^{(j)} - m_i^{(T_c - 1)}} V_c^{(j)}, \qquad \ell_i^{(T_c - 1)} = \sum_{j=0}^{T_c - 1} \sum_{c=1}^{B_c} e^{S_{i,c}^{(j)} - m_i^{(T_c - 1)}}$$

where $m_i^{(T_c - 1)} = \max_{1 \le k \le N} S_{i,k}$ is the global row maximum across all $N$ tokens.

Dividing once in the epilogue (Step 7):

$$O_i = \frac{\tilde{O}_i^{(T_c - 1)}}{\ell_i^{(T_c - 1)}} = \frac{\sum_{k=1}^N e^{S_{i,k} - m_i^{\text{global}}} V_k}{\sum_{k=1}^N e^{S_{i,k} - m_i^{\text{global}}}}$$

recovers the **exact** safe softmax output in a single pass with zero intermediate HBM traffic and every exponential argument bounded in $(-\infty, 0]$, guaranteeing zero FP32 overflow!
