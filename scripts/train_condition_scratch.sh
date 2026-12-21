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
if [ "${FLOW_NPROC:-1}" -gt 1 ]; then
  # One stage (--only) on FLOW_NPROC GPUs of one node: one window per GPU, gradients averaged per update.
  # The kernel-cache and NCCL settings are explained in scripts/train_b8f_f3_full.sh.
  export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 USE_PYTORCH_KERNEL_CACHE=0 NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
  exec "${PYTHON:-python}" -m torch.distributed.run --nproc_per_node="$FLOW_NPROC" experiments/geometry/train_scratch.py "$@"
fi
exec "${PYTHON:-python}" -Bu experiments/geometry/train_scratch.py "$@"
