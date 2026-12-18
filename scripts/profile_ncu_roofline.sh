#!/usr/bin/env bash
# =============================================================================
# Nsight Compute (ncu) Roofline, Bank-Conflict, Occupancy & Warp-Stall Harness
# =============================================================================
# Usage:
#   bash scripts/profile_ncu_roofline.sh sgemm ./build/sidewinder_bench results/ncu_sgemm
#   bash scripts/profile_ncu_roofline.sh flash ./build/sidewinder_bench results/ncu_flash
# =============================================================================

set -euo pipefail

MODE="${1:-sgemm}"
BINARY="${2:-./build/sidewinder_bench}"
OUT_PREFIX="${3:-results/ncu_${MODE}}"

if ! command -v ncu >/dev/null 2>&1; then
    echo "[ERROR] NVIDIA Nsight Compute CLI ('ncu') not found in PATH." >&2
    exit 1
fi

if [[ ! -x "${BINARY}" ]]; then
    echo "[ERROR] Executable '${BINARY}' not found or not executable. Build Release preset first." >&2
    exit 1
fi

mkdir -p "$(dirname "${OUT_PREFIX}")"

METRICS=(
    "sm__throughput.avg.pct_of_peak_sustained_elapsed"
    "dram__throughput.avg.pct_of_peak_sustained_elapsed"
    "dram__bytes.sum.per_second"
    "sm__warps_active.avg.pct_of_peak_sustained_active"
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"
    "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum"
    "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum"
    "launch__registers_per_thread"
    "launch__shared_mem_per_block_allocated"
    "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"
    "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
    "smsp__warp_issue_stalled_barrier_per_warp_active.pct"
    "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"
)

IFS=,; METRIC_STR="${METRICS[*]}"; unset IFS

if [[ "${MODE}" == "sgemm" ]]; then
    KERNEL_REGEX="${KERNEL_REGEX:-regex:sgemm_}"
    EXTRA_ARGS=(--mode sgemm --kernel "${KERNEL:-all}" --m "${M:-2048}" --n "${N:-2048}" --k "${K:-2048}" --warmup 2 --iters 1)
elif [[ "${MODE}" == "flash" ]]; then
    KERNEL_REGEX="${KERNEL_REGEX:-regex:flash_attn_fwd_kernel}"
    EXTRA_ARGS=(--mode flash --batch "${BATCH:-2}" --heads "${HEADS:-8}" --seq-len "${SEQ_LEN:-2048}" --head-dim "${HEAD_DIM:-64}" --warmup 2 --iters 1)
else
    echo "[ERROR] Unknown mode '${MODE}' (expected 'sgemm' or 'flash')." >&2
    exit 1
fi

echo "================================================================================"
echo " [sidewinder] Nsight Compute Profile (${MODE})"
echo " Output : ${OUT_PREFIX}.ncu-rep & ${OUT_PREFIX}.csv"
echo "================================================================================"

ncu \
    --target-processes all \
    --kernel-name-base function \
    --kernel-name "${KERNEL_REGEX}" \
    --launch-skip 2 \
    --launch-count 3 \
    --metrics "${METRIC_STR}" \
    --export "${OUT_PREFIX}" \
    --force-overwrite \
    "${BINARY}" "${EXTRA_ARGS[@]}"

ncu --import "${OUT_PREFIX}.ncu-rep" --csv > "${OUT_PREFIX}.csv"

echo "--------------------------------------------------------------------------------"
echo " Key Nsight Compute Counter Summary:"
echo "--------------------------------------------------------------------------------"
grep -E "sm__throughput|dram__throughput|warps_active|bank_conflicts|mem_local|launch__registers" "${OUT_PREFIX}.csv" || true
echo "================================================================================"
