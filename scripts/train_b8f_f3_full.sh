#!/usr/bin/env bash
# Single full-Train model, all eight pretrained cascades and both additions are trainable.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
export FLOW_GPU="${FLOW_GPU:-${CUDA_VISIBLE_DEVICES:-default}}"
exec "${PYTHON:-python}" -Bu experiments/geometry/f_joint.py "$@"
