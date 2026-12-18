#!/usr/bin/env bash
# =============================================================================
# Single-Command Linux / Colab Smoke Test & Sanitizer Gate
# =============================================================================
# Usage:
#   bash scripts/smoke_test.sh sgemm naive
#   bash scripts/smoke_test.sh sgemm tiled
#   bash scripts/smoke_test.sh sgemm vec4
#   bash scripts/smoke_test.sh flash
# =============================================================================

set -euo pipefail

MODE="${1:-sgemm}"
KERNEL="${2:-cublas}"
BIN="./build/sidewinder_bench"

if [[ ! -x "${BIN}" ]]; then
    echo "[smoke_test] Building Release preset..."
    cmake --preset release
    cmake --build --preset release -j
fi

if [[ "${MODE}" == "sgemm" ]]; then
    ARGS=(--mode sgemm --kernel "${KERNEL}" --m 130 --n 131 --k 67 --warmup 1 --iters 2 --check)
elif [[ "${MODE}" == "flash" ]]; then
    ARGS=(--mode flash --batch 1 --heads 2 --seq-len 130 --head-dim 64 --warmup 1 --iters 2 --check)
else
    echo "[ERROR] Unknown mode '${MODE}' (expected 'sgemm' or 'flash')." >&2
    exit 1
fi

echo "=== [1/3] Correctness Gate (--check on non-tile-multiple dims) ==="
"${BIN}" "${ARGS[@]}"

echo "=== [2/3] compute-sanitizer --tool memcheck ==="
compute-sanitizer --tool memcheck --error-exitcode 1 "${BIN}" "${ARGS[@]}"

echo "=== [3/3] compute-sanitizer --tool racecheck ==="
compute-sanitizer --tool racecheck --error-exitcode 1 "${BIN}" "${ARGS[@]}"

echo "[smoke_test] ALL GATES PASSED!"
