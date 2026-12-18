# Hardware Reference Manual 01: `mma.sync.m16n8k16` Register Layout & Shared-Memory XOR Swizzling

This manual provides the exact bit-level thread-to-matrix coordinate tables for NVIDIA Ampere/Ada/Hopper (`sm_80+`) Tensor Core `ldmatrix` and `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` instructions, followed by a complete constructive proof of the 32-bank XOR swizzle bijection.

---

## 1. `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` Lane Coordinate Map

Let `lane_id` $t \in \{0, 1, \dots, 31\}$ be the thread's lane index within a 32-thread warp (`threadIdx.x % 32`). Every coordinate formula below is governed by two bit-fields of $t$:

$$\text{groupID} = t \gg 2 = \lfloor t / 4 \rfloor \in \{0, \dots, 7\}, \qquad \text{tid\_in\_group} = t \mathbin{\&} 3 = (t \bmod 4) \in \{0, \dots, 3\}$$

### 1.1 Operand A Fragment (`16 x 16` FP16, `.row` major) — 4 Registers `{a0, a1, a2, a3}`

Each 32-bit register `a[i]` holds a packed `half2` (`lo16`, `hi16` = 2 consecutive column elements along $K \in [0, 15]$):

| Register | Halfword | Matrix A Row ($m \in [0, 15]$) | Matrix A Column ($k \in [0, 15]$) | Sub-Tile Quadrant (8×8) |
| :--- | :--- | :--- | :--- | :--- |
| `a[0]` | `.lo16` | $\text{groupID}$ | $2 \cdot \text{tid\_in\_group} + 0$ | Top-Left ($m \in [0,7], k \in [0,7]$) |
| `a[0]` | `.hi16` | $\text{groupID}$ | $2 \cdot \text{tid\_in\_group} + 1$ | Top-Left ($m \in [0,7], k \in [0,7]$) |
| `a[1]` | `.lo16` | $\text{groupID} + 8$ | $2 \cdot \text{tid\_in\_group} + 0$ | Bottom-Left ($m \in [8,15], k \in [0,7]$) |
| `a[1]` | `.hi16` | $\text{groupID} + 8$ | $2 \cdot \text{tid\_in\_group} + 1$ | Bottom-Left ($m \in [8,15], k \in [0,7]$) |
| `a[2]` | `.lo16` | $\text{groupID}$ | $2 \cdot \text{tid\_in\_group} + 8$ | Top-Right ($m \in [0,7], k \in [8,15]$) |
| `a[2]` | `.hi16` | $\text{groupID}$ | $2 \cdot \text{tid\_in\_group} + 9$ | Top-Right ($m \in [0,7], k \in [8,15]$) |
| `a[3]` | `.lo16` | $\text{groupID} + 8$ | $2 \cdot \text{tid\_in\_group} + 8$ | Bottom-Right ($m \in [8,15], k \in [8,15]$) |
| `a[3]` | `.hi16` | $\text{groupID} + 8$ | $2 \cdot \text{tid\_in\_group} + 9$ | Bottom-Right ($m \in [8,15], k \in [8,15]$) |

> **Critical Address Rule for `ldmatrix.sync.aligned.m8n8.x4.shared.b16 {a0, a1, a2, a3}, [addr]`**:
> - Lanes $t \in [0, 7]$ provide the 8 row addresses of Sub-Matrix 0 (**Top-Left**, rows $0..7$, col $0$).
> - Lanes $t \in [8, 15]$ provide the 8 row addresses of Sub-Matrix 1 (**Bottom-Left**, rows $8..15$, col $0$).
> - Lanes $t \in [16, 23]$ provide the 8 row addresses of Sub-Matrix 2 (**Top-Right**, rows $0..7$, col $8$).
> - Lanes $t \in [24, 31]$ provide the 8 row addresses of Sub-Matrix 3 (**Bottom-Right**, rows $8..15$, col $8$).
>
> Compact formula for lane $t \in [0, 31]$ inside a $16 \times 16$ tile:
> $$\text{row}_{\text{ldm}}(t) = t \mathbin{\&} 15 = (t \bmod 16), \qquad \text{col}_{\text{ldm}}(t) = ((t \gg 4) \mathbin{\&} 1) \times 8 \in \{0, 8\}$$

### 1.2 Operand B Fragment (`16 x 8` FP16, `.col` major) — 2 Registers `{b0, b1}`

In `mma.sync.m16n8k16.row.col`, matrix $B$ has logical shape $K \times N = 16 \times 8$ stored column-major (contiguous along $K \in [0, 15]$):

| Register | Halfword | Reduction Row ($k \in [0, 15]$) | Output Column ($n \in [0, 7]$) | Sub-Tile Half (8×8) |
| :--- | :--- | :--- | :--- | :--- |
| `b[0]` | `.lo16` | $2 \cdot \text{tid\_in\_group} + 0$ | $\text{groupID}$ | Top $8 \times 8$ ($k \in [0,7], n \in [0,7]$) |
| `b[0]` | `.hi16` | $2 \cdot \text{tid\_in\_group} + 1$ | $\text{groupID}$ | Top $8 \times 8$ ($k \in [0,7], n \in [0,7]$) |
| `b[1]` | `.lo16` | $2 \cdot \text{tid\_in\_group} + 8$ | $\text{groupID}$ | Bottom $8 \times 8$ ($k \in [8,15], n \in [0,7]$) |
| `b[1]` | `.hi16` | $2 \cdot \text{tid\_in\_group} + 9$ | $\text{groupID}$ | Bottom $8 \times 8$ ($k \in [8,15], n \in [0,7]$) |

- **Case 1 ($S_{ij} = Q_i K_j^T$)**: $K_j$ is stored row-major as $[B_c, d]$, so $n \in [0, 7]$ indexes a row of $K_j$ and $k \in [0, 15]$ indexes contiguous columns along $d$. Therefore, **non-transposed** `ldmatrix.sync.aligned.m8n8.x2.shared.b16 {b0, b1}, [addr]` directly loads $K_j^T$!
  - Lanes $t \in [0, 7]$ pass row $n = (t \mathbin{\&} 7)$, col $k = 0$.
  - Lanes $t \in [8, 15]$ pass row $n = (t \mathbin{\&} 7)$, col $k = 8$.
- **Case 2 ($O_i \mathrel{+}= P_{ij} V_j$)**: $V_j$ is stored row-major as $[B_c, d]$, where $k \in [0, 15]$ indexes rows of $V_j$ and $n \in [0, 7]$ indexes columns of $V_j$. Therefore, you MUST use **transposed** `ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {b0, b1}, [addr]`:
  - Lanes $t \in [0, 7]$ pass row $k = (t \mathbin{\&} 7)$, col $n = 0$.
  - Lanes $t \in [8, 15]$ pass row $k = 8 + (t \mathbin{\&} 7)$, col $n = 0$.

### 1.3 Accumulator C / D Fragment (`16 x 8` FP32) — 4 Registers `{d0, d1, d2, d3}`

| Register | Matrix C/D Row ($m \in [0, 15]$) | Matrix C/D Column ($n \in [0, 7]$) |
| :--- | :--- | :--- |
| `d[0]` (`.f32`) | $\text{groupID}$ | $2 \cdot \text{tid\_in\_group} + 0$ |
| `d[1]` (`.f32`) | $\text{groupID}$ | $2 \cdot \text{tid\_in\_group} + 1$ |
| `d[2]` (`.f32`) | $\text{groupID} + 8$ | $2 \cdot \text{tid\_in\_group} + 0$ |
| `d[3]` (`.f32`) | $\text{groupID} + 8$ | $2 \cdot \text{tid\_in\_group} + 1$ |

> **Zero-Shuffle Register Chaining Insight ($S_{ij} \to P_{ij} \to O_i$)**:
> Compare Table 1.3 (Accumulator C/D) with Table 1.1 (Operand A):
> - Two horizontally adjacent $16 \times 8$ score tiles `s_frag[2*k + 0]` (columns $0..7$) and `s_frag[2*k + 1]` (columns $8..15$) have the **exact same per-lane coordinates** as `a[0..1]` and `a[2..3]` of a $16 \times 16$ Operand A fragment!
> - Packing `(s_frag[2*k][0], s_frag[2*k][1]) -> a[0]`, `(s_frag[2*k][2], s_frag[2*k][3]) -> a[1]`, `(s_frag[2*k+1][0], s_frag[2*k+1][1]) -> a[2]`, and `(s_frag[2*k+1][2], s_frag[2*k+1][3]) -> a[3]` via `__floats2half2_rn` feeds the second GEMM ($P_{ij} V_j$) directly from registers without touching shared memory or executing a single warp shuffle!

---

## 2. 32-Bank Shared Memory XOR Swizzling Proof

NVIDIA GPU shared memory has **32 banks**, each **4 bytes (32 bits)** wide. One full across-bank cycle is $32 \times 4\text{ B} = 128\text{ B} = 64\text{ FP16}$ elements $= 8$ vectors of $16\text{ B}$ (`vec128`, 8 FP16 elements each).

Each 16-byte vector $v \in \{0, 1, \dots, 7\}$ spans 4 consecutive 32-bit banks:

$$\text{Banks}(v) = \{4v, 4v+1, 4v+2, 4v+3\} \subset \{0, \dots, 31\}$$

### 2.1 Unswizzled vs. XOR-Swizzled Vector Slot Table (`ColsFp16 = 64`)

Under the XOR swizzle bijection:

$$v_{\text{phys}}(r, c) = c \oplus (r \bmod 8), \qquad r \in \{0,\dots,7\},\; c \in \{0,\dots,7\}$$

the physical 16-byte vector slot $v_{\text{phys}} \in \{0,\dots,7\}$ (and its corresponding 4-bank group $[4v_{\text{phys}}..4v_{\text{phys}}+3]$) forms a Latin square:

| Row $r \bmod 8$ | Logical $c=0$ | Logical $c=1$ | Logical $c=2$ | Logical $c=3$ | Logical $c=4$ | Logical $c=5$ | Logical $c=6$ | Logical $c=7$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **$r = 0$** | **v0** (B0..3) | **v1** (B4..7) | **v2** (B8..11) | **v3** (B12..15) | **v4** (B16..19) | **v5** (B20..23) | **v6** (B24..27) | **v7** (B28..31) |
| **$r = 1$** | **v1** (B4..7) | **v0** (B0..3) | **v3** (B12..15) | **v2** (B8..11) | **v5** (B20..23) | **v4** (B16..19) | **v7** (B28..31) | **v6** (B24..27) |
| **$r = 2$** | **v2** (B8..11) | **v3** (B12..15) | **v0** (B0..3) | **v1** (B4..7) | **v6** (B24..27) | **v7** (B28..31) | **v4** (B16..19) | **v5** (B20..23) |
| **$r = 3$** | **v3** (B12..15) | **v2** (B8..11) | **v1** (B4..7) | **v0** (B0..3) | **v7** (B28..31) | **v6** (B24..27) | **v5** (B20..23) | **v4** (B16..19) |
| **$r = 4$** | **v4** (B16..19) | **v5** (B20..23) | **v6** (B24..27) | **v7** (B28..31) | **v0** (B0..3) | **v1** (B4..7) | **v2** (B8..11) | **v3** (B12..15) |
| **$r = 5$** | **v5** (B20..23) | **v4** (B16..19) | **v7** (B28..31) | **v6** (B24..27) | **v1** (B4..7) | **v0** (B0..3) | **v3** (B12..15) | **v2** (B8..11) |
| **$r = 6$** | **v6** (B24..27) | **v7** (B28..31) | **v4** (B16..19) | **v5** (B20..23) | **v2** (B8..11) | **v3** (B12..15) | **v0** (B0..3) | **v1** (B4..7) |
| **$r = 7$** | **v7** (B28..31) | **v6** (B24..27) | **v5** (B20..23) | **v4** (B16..19) | **v3** (B12..15) | **v2** (B8..11) | **v1** (B4..7) | **v0** (B0..3) |

- **Proof of 0 Bank Conflicts on `cp.async` Writes (Horizontal Row Traversal)**: Every row is a permutation of $\{v_0, \dots, v_7\}$, so 8 threads writing 8 consecutive logical columns in the same row hit 32 distinct banks.
- **Proof of 0 Bank Conflicts on `ldmatrix` Reads (Vertical Column Traversal)**: Every column is a permutation of $\{v_0, \dots, v_7\}$, so 8 threads reading rows $r \in \{0,\dots,7\}$ at fixed logical column $c$ hit 32 distinct banks.

---

## 3. Per-Thread Register Pressure Budget (`Br=64, Bc=64, d_head=64, 4 Warps`)

To sustain **2 concurrent thread blocks per SM** (256 threads = 8 warps/SM) on a 65,536-register SM (`sm_80`/`sm_86`/`sm_89`/`sm_90`), each thread must stay at or below **$\le 128$ registers/thread**:

| Register Allocation Category | Shape per Thread | 32-Bit Registers |
| :--- | :--- | :---: |
| Output Accumulator `o_frag[8][4]` ($16 \times 64$ FP32 across warp) | $8 \times 4\text{ FP32}$ | **32** |
| Score / Probability Buffer `s_frag[8][4]` ($16 \times 64$ FP32 across warp) | $8 \times 4\text{ FP32}$ | **32** |
| Operand A & B MMA Staging (`a_reg[4]`, `b_reg[2]`) | $4 + 2\text{ B32}$ | **6** |
| Online Softmax State (`row_max[2]`, `row_sum[2]`, `alpha[2]`) | $6\text{ FP32}$ | **6** |
| Shared/Global Pointers, Loop Counters & Predicates | — | **~16–22** |
| **Total Estimated Footprint** | — | **~92–98 regs** ($\le 128$, **0 B spill**) |
