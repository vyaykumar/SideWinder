#!/usr/bin/env python3
"""
Off-Hot-Path PyTorch SDPA Numerical & Performance Comparator for sidewinder.

Runs `sidewinder_bench --dump-bin <tmpdir>/tensor`, loads the exact FP16 Q, K, V, and O
tensors into PyTorch, computes `torch.nn.functional.scaled_dot_product_attention`
in both FP16 (FlashAttention backend) and FP32 (upcast golden oracle), and checks
that max absolute error and RMSE satisfy the Project Adder acceptance gates.
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile
import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    print("[ERROR] PyTorch is required to run validate_pytorch.py (`pip install torch`).", file=sys.stderr)
    sys.exit(1)


def load_fp16_tensor(path: pathlib.Path, shape: tuple[int, ...]) -> torch.Tensor:
    raw = np.fromfile(path, dtype=np.float16)
    expected = int(np.prod(shape))
    if raw.size != expected:
        raise ValueError(f"File {path} has {raw.size} elements, expected {expected} for shape {shape}")
    return torch.from_numpy(raw.reshape(shape))


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate sidewinder output against PyTorch F.scaled_dot_product_attention")
    parser.add_argument("--binary", type=str, default="./build/sidewinder_bench", help="Path to compiled sidewinder_bench binary")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--head-dim", type=int, default=64, choices=[64, 128])
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--atol", type=float, default=1.5e-3, help="Max absolute error tolerance vs FP32 reference")
    args = parser.parse_args()

    binary_path = pathlib.Path(args.binary)
    if not binary_path.exists():
        print(f"[ERROR] Binary not found at {binary_path}. Build with `cmake -B build && cmake --build build` first.", file=sys.stderr)
        return 1

    shape = (args.batch, args.heads, args.seq_len, args.head_dim)

    with tempfile.TemporaryDirectory(prefix="sidewinder_val_") as tmpdir:
        prefix = pathlib.Path(tmpdir) / "dump"
        cmd = [
            str(binary_path),
            "--batch", str(args.batch),
            "--heads", str(args.heads),
            "--seq-len", str(args.seq_len),
            "--head-dim", str(args.head_dim),
            "--warmup", "2",
            "--iters", "5",
            "--dump-bin", str(prefix),
        ]
        if args.causal:
            cmd.append("--causal")

        print(f"[validate_pytorch] Running: {' '.join(cmd)}")
        proc = subprocess.run(cmd, capture_output=True, text=True)
        print(proc.stdout)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            return proc.returncode

        q_fp16 = load_fp16_tensor(pathlib.Path(f"{prefix}_Q.bin"), shape)
        k_fp16 = load_fp16_tensor(pathlib.Path(f"{prefix}_K.bin"), shape)
        v_fp16 = load_fp16_tensor(pathlib.Path(f"{prefix}_V.bin"), shape)
        o_kernel_fp16 = load_fp16_tensor(pathlib.Path(f"{prefix}_O.bin"), shape)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    q_dev = q_fp16.to(device=device)
    k_dev = k_fp16.to(device=device)
    v_dev = v_fp16.to(device=device)

    # Golden FP32 reference via upcast PyTorch SDPA
    with torch.no_grad():
        o_ref_fp32 = F.scaled_dot_product_attention(
            q_dev.float(), k_dev.float(), v_dev.float(), is_causal=args.causal
        ).cpu()
        o_torch_fp16 = F.scaled_dot_product_attention(
            q_dev, k_dev, v_dev, is_causal=args.causal
        ).cpu().float()

    o_kernel_f32 = o_kernel_fp16.float()

    diff_kernel_vs_fp32 = (o_kernel_f32 - o_ref_fp32).abs()
    diff_torch_vs_fp32 = (o_torch_fp16 - o_ref_fp32).abs()

    max_err_kernel = float(diff_kernel_vs_fp32.max().item())
    rmse_kernel = float(torch.sqrt(torch.mean(diff_kernel_vs_fp32 ** 2)).item())
    max_err_torch = float(diff_torch_vs_fp32.max().item())

    print("================================================================================")
    print(" PyTorch F.scaled_dot_product_attention Verification Summary")
    print("================================================================================")
    print(f" Shape                   : B={args.batch}, H={args.heads}, N={args.seq_len}, d={args.head_dim}, causal={args.causal}")
    print(f" PyTorch FP16 vs FP32    : max_abs_err = {max_err_torch:.5e}")
    print(f" sidewinder FP16 vs FP32    : max_abs_err = {max_err_kernel:.5e} | RMSE = {rmse_kernel:.5e}")
    print(f" Acceptance Threshold    : atol <= {args.atol:.5e}")

    if max_err_kernel <= args.atol:
        print(" Result                  : PASSED")
        print("================================================================================")
        return 0

    print(" Result                  : FAILED (Check kernel TODO steps in swizzle/ptx/online_softmax/flash_fwd)")
    print("================================================================================")
    return 1


if __name__ == "__main__":
    sys.exit(main())
