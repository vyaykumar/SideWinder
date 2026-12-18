#!/usr/bin/env python3
"""
Off-Hot-Path Roofline & Scaling Plotter for Sidewinder v1.0.

Zero synthetic/fallback arrays: skips any unmeasured series cleanly and never
prints false PASS labels.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import numpy as np

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("[ERROR] matplotlib is required (`pip install matplotlib`).", file=sys.stderr)
    sys.exit(1)


def load_records(csv_path: pathlib.Path) -> list[dict[str, str]]:
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_sgemm(rows: list[dict[str, str]], out_path: pathlib.Path) -> None:
    gpu_name = rows[-1]["gpu_name"]
    sm_arch = rows[-1]["sm_arch"]
    peak_fp32_gflops = float(rows[-1]["peak_fp32_tflops"]) * 1e3
    peak_hbm_gbps = float(rows[-1]["peak_hbm_gbps"])

    kernels_order = ["naive", "tiled", "vec4", "cublas"]
    series: dict[str, list[dict[str, str]]] = {}
    for k in kernels_order:
        matched = [r for r in rows if r.get("kernel") == k]
        if matched:
            series[k] = matched

    if not series:
        print("[ERROR] No recognized SGEMM kernel rows in CSV.", file=sys.stderr)
        sys.exit(1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)

    # Panel 1: FP32 Roofline
    ridge_ai = peak_fp32_gflops / max(peak_hbm_gbps, 1e-6)
    ai_grid = np.logspace(-1, 3, 400)
    ceiling = np.minimum(peak_fp32_gflops, ai_grid * peak_hbm_gbps)
    ax1.loglog(ai_grid, ceiling, "k-", lw=2.0, label=f"FP32 Roofline ({gpu_name})")
    ax1.axvline(ridge_ai, color="gray", linestyle=":", lw=1.2, label=f"Ridge ({ridge_ai:.1f} FLOP/B)")

    markers = {"naive": "x", "tiled": "s", "vec4": "o", "cublas": "^"}
    for k, k_rows in series.items():
        ais = [float(r["arithmetic_intensity"]) for r in k_rows]
        gf = [max(float(r["achieved_gflops"]), 1e-1) for r in k_rows]
        ax1.scatter(ais, gf, marker=markers.get(k, "o"), s=65, label=k, zorder=5)

    ax1.set_title(f"Track A: SGEMM FP32 Roofline ({gpu_name}, {sm_arch})")
    ax1.set_xlabel("Arithmetic Intensity (FLOPs / Compulsory Byte)")
    ax1.set_ylabel("Throughput (GFLOPS)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel 2: % cuBLAS Parity vs Matrix Size N
    for k, k_rows in series.items():
        if k == "cublas":
            continue
        ns = np.array([int(r["n"]) for r in k_rows])
        pct = np.array([float(r["pct_cublas"]) for r in k_rows])
        order = np.argsort(ns)
        ax2.plot(ns[order], pct[order], marker=markers.get(k, "o"), lw=2.0, label=f"{k} (% cuBLAS)")

    ax2.axhline(100.0, color="k", linestyle="--", lw=1.2, label="cuBLAS Baseline (100%)")
    ax2.set_title("SGEMM Throughput vs. cuBLAS Parity")
    ax2.set_xlabel("Matrix Dimension N (M=N=K)")
    ax2.set_ylabel("% of cuBLAS GFLOPS")
    ax2.set_ylim(0, 115)
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(loc="best", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[plot_roofline] Saved SGEMM figure to {out_path}")


def plot_flash(rows: list[dict[str, str]], out_path: pathlib.Path) -> None:
    gpu_name = rows[-1]["gpu_name"]
    sm_arch = rows[-1]["sm_arch"]
    peak_fp32_gflops = float(rows[-1]["peak_fp32_tflops"]) * 1e3
    peak_hbm_gbps = float(rows[-1]["peak_hbm_gbps"])

    seq_lens = np.array([int(r["seq_len"]) for r in rows])
    ai_vals = np.array([float(r["arithmetic_intensity"]) for r in rows])
    gflops_vals = np.array([float(r["achieved_gflops"]) for r in rows])
    pct_fp32 = np.array([float(r["pct_peak_fp32"]) for r in rows])
    pct_hbm = np.array([float(r["pct_peak_hbm_bw"]) for r in rows])

    ridge_ai = peak_fp32_gflops / max(peak_hbm_gbps, 1e-6)
    ai_grid = np.logspace(0, 4, 400)
    ceiling = np.minimum(peak_fp32_gflops, ai_grid * peak_hbm_gbps)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=150)

    ax1.loglog(ai_grid, ceiling, "k-", lw=2.0, label=f"FP32 Roofline ({gpu_name})")
    ax1.axvline(ridge_ai, color="gray", linestyle=":", lw=1.2, label=f"Ridge ({ridge_ai:.1f} FLOP/B)")
    sc = ax1.scatter(ai_vals, np.maximum(gflops_vals, 1e-1), c=seq_lens, cmap="viridis", s=70, zorder=5, edgecolors="k")
    for n_val, x_val, y_val in zip(seq_lens, ai_vals, gflops_vals):
        ax1.annotate(f"N={n_val}", (x_val, max(y_val, 1e-1)), textcoords="offset points", xytext=(6, 5), fontsize=8)
    ax1.set_title(f"Track B: FlashAttention FP32 Roofline ({gpu_name}, {sm_arch})")
    ax1.set_xlabel("Arithmetic Intensity (FLOPs / Compulsory Byte)")
    ax1.set_ylabel("Throughput (GFLOPS)")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=8.5)
    fig.colorbar(sc, ax=ax1, label="Sequence Length (N)")

    order = np.argsort(seq_lens)
    ax2.plot(seq_lens[order], pct_fp32[order], "o-", lw=2.0, label="% of Peak FP32 Compute")
    ax2.plot(seq_lens[order], pct_hbm[order], "s--", lw=1.8, label="% of Peak Compulsory HBM BW")
    ax2.set_xscale("log", base=2)
    ax2.set_ylim(0, 105)
    ax2.set_title("FlashAttention Hardware Saturation vs. Sequence Length")
    ax2.set_xlabel("Sequence Length N")
    ax2.set_ylabel("Percentage of Theoretical Peak (%)")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(loc="best", fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
    print(f"[plot_roofline] Saved FlashAttention figure to {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Plot Sidewinder v1.0 Empirical Roofline & Scaling")
    parser.add_argument("--mode", type=str, required=True, choices=["sgemm", "flash"])
    parser.add_argument("--csv", type=str, required=True, help="Path to provenance CSV")
    parser.add_argument("--out", type=str, required=True, help="Output PNG/PDF path")
    args = parser.parse_args()

    csv_path = pathlib.Path(args.csv)
    if not csv_path.exists():
        print(f"[ERROR] CSV file not found: {csv_path}", file=sys.stderr)
        return 1

    rows = load_records(csv_path)
    if not rows:
        print(f"[ERROR] CSV file is empty: {csv_path}", file=sys.stderr)
        return 1

    if args.mode == "sgemm":
        plot_sgemm(rows, pathlib.Path(args.out))
    else:
        plot_flash(rows, pathlib.Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
