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
  # Known problem, cause not found: about one start in four hangs for good before the first update (one rank
  # spins in cuModuleLoadData loading a kernel while the others wait for it in the gradient all-reduce).
  # A later start works; scripts/slurm/hel_flow_joint.slurm restarts a start that makes no progress.
  exec "${PYTHON:-python}" -m torch.distributed.run --nproc_per_node="$FLOW_NPROC" experiments/geometry/f_joint.py "$@"
fi
exec "${PYTHON:-python}" -Bu experiments/geometry/f_joint.py "$@"
