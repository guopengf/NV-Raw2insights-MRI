#!/usr/bin/env bash
# Single full-Train model, all eight pretrained cascades and both additions are trainable.
# FLOW_NPROC=8 runs it on 8 GPUs of one node (one window per GPU, gradients averaged per update).
# FLOW_H5_ROOT=<store> reads the converted HDF5 store instead of the raw .mat files.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
export FLOW_GPU="${FLOW_GPU:-${CUDA_VISIBLE_DEVICES:-default}}"
if [ "${FLOW_NPROC:-1}" -gt 1 ]; then
  export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
  # Known problem, not solved: some starts hang for good before the first update. A rank that is late with its
  # first window sits in cuModuleLoadData (first use of a jitted kernel: complex abs or angle) while the other
  # ranks already wait for it in the gradient all-reduce. Seen with NVLS on (4 of 4 starts at one resume point)
  # and with NVLS off (1 of 3 starts), so NVLS off may make it rarer but does not remove it. A later start
  # works; scripts/slurm/hel_flow_joint.slurm restarts a start that makes no progress.
  export NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
  exec "${PYTHON:-python}" -m torch.distributed.run --nproc_per_node="$FLOW_NPROC" experiments/geometry/f_joint.py "$@"
fi
exec "${PYTHON:-python}" -Bu experiments/geometry/f_joint.py "$@"
