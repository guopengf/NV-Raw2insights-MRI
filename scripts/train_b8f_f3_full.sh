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
  # PyTorch compiles a few GPU kernels at first use (complex abs, angle, sgn) and caches them on disk in
  # ~/.cache/torch/kernels. The ranks share that directory and write and read the same files at the same moment;
  # a rank that reads a half-written file hangs for good in cuModuleLoadData before the first update, or crashes.
  # Measured on 8 GPUs, resuming one checkpoint: 14 hung and 1 crashed of 31 starts with the cache, 0 of 9 without
  # (with NCCL_NVLS_ENABLE=0, which on its own made no difference). Each rank now compiles its own kernels (~1 s).
  export USE_PYTORCH_KERNEL_CACHE=0 NCCL_NVLS_ENABLE="${NCCL_NVLS_ENABLE:-0}"
  exec "${PYTHON:-python}" -m torch.distributed.run --nproc_per_node="$FLOW_NPROC" experiments/geometry/f_joint.py "$@"
fi
exec "${PYTHON:-python}" -Bu experiments/geometry/f_joint.py "$@"
