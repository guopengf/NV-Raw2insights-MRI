#!/usr/bin/env bash
# Independent scratch ablations. Never import weights from another run or arm.
# S4-S6 default to reliability-adaptive CG floors. S0-S3 are unchanged.
# Use --fixed-floor for the fixed control or --no-floor for the original scratch ladder.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
export FLOW_GPU="${FLOW_GPU:-${CUDA_VISIBLE_DEVICES:-default}}"
exec "${PYTHON:-python}" -Bu experiments/geometry/train_scratch.py "$@"
