# Reference Manual 01: Online Softmax & Output Rescaling Mathematics

This manual derives the numerically stable single-pass recurrence for FlashAttention-2 online softmax used in `Sidewinder v1.0` (portable FP32 CUDA C++ / HIP-compatible).

---

## Online Softmax & Output Rescaling Derivation

Given a query row $q_i \in \mathbb{R}^{1 \times d}$ and $T_c = \lceil N / B_c \rceil$ blocks of keys $K^{(j)} \in \mathbb{R}^{B_c \times d}$ and values $V^{(j)} \in \mathbb{R}^{B_c \times d}$ for $j = 0, \dots, T_c - 1$:

Let $S_i^{(j)} = \frac{q_i (K^{(j)})^T}{\sqrt{d}} \in \mathbb{R}^{1 \times B_c}$ be the local block of attention logits (with out-of-bounds or causally masked positions set to $-\infty$).

### 1. Inductive State Variables

After processing block $j$, each row maintains three quantities in registers / on-chip state:
1. **Running Row Maximum** $m_i^{(j)} \in \mathbb{R}$:
   $$m_i^{(j)} = \max\!\left(m_i^{(j-1)},\; \max_{1 \le c \le B_c} S_{i,c}^{(j)}\right), \qquad m_i^{(-1)} = -\infty$$
2. **Running Exponential Normalizer** $\ell_i^{(j)} \in \mathbb{R}$:
   $$\ell_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \ell_i^{(j-1)} + \sum_{c=1}^{B_c} e^{S_{i,c}^{(j)} - m_i^{(j)}}, \qquad \ell_i^{(-1)} = 0$$
3. **Unnormalized Output Numerator** $\tilde{O}_i^{(j)} \in \mathbb{R}^{1 \times d}$:
   $$\tilde{O}_i^{(j)} = e^{m_i^{(j-1)} - m_i^{(j)}} \tilde{O}_i^{(j-1)} + \tilde{P}_i^{(j)} V^{(j)}, \qquad \text{where } \tilde{P}_{i,c}^{(j)} = e^{S_{i,c}^{(j)} - m_i^{(j)}}$$

### 2. Epilogue Exactness Proof

By induction over $j = 0, \dots, T_c - 1$, telescoping the exponential factors $e^{m_i^{(j-1)} - m_i^{(j)}}$ yields:

$$\tilde{O}_i^{(T_c - 1)} = \sum_{j=0}^{T_c - 1} \sum_{c=1}^{B_c} e^{S_{i,c}^{(j)} - m_i^{(T_c - 1)}} V_c^{(j)}, \qquad \ell_i^{(T_c - 1)} = \sum_{j=0}^{T_c - 1} \sum_{c=1}^{B_c} e^{S_{i,c}^{(j)} - m_i^{(T_c - 1)}}$$

where $m_i^{(T_c - 1)} = \max_{1 \le k \le N} S_{i,k}$ is the global row maximum across all $N$ tokens.

Dividing once in the epilogue:

$$O_i = \frac{\tilde{O}_i^{(T_c - 1)}}{\ell_i^{(T_c - 1)}} = \frac{\sum_{k=1}^N e^{S_{i,k} - m_i^{\text{global}}} V_k}{\sum_{k=1}^N e^{S_{i,k} - m_i^{\text{global}}}}$$

recovers the **exact** safe softmax output in a single pass with zero $N \times N$ HBM materialization and every exponential argument bounded in $(-\infty, 0]$, guaranteeing zero FP32 overflow.
