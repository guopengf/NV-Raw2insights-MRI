#!/usr/bin/env bash
# Frozen epoch-40 B8F+F3. Set FLOW_E40, FLOW_OUTPUT and FLOW_MAPPING or pass the equivalent CLI flags.
# Defaults to reliability-adaptive per-cascade CG floors. Use --fixed-floor for the control.
# Example: bash scripts/train_condition_ddp.sh --name adaptive_e40 --epochs 10 --budget-hours 48
# Add --plan for a CPU check, --check-inputs for Train metadata, or --resume for the same run.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS=1
entry=experiments/geometry/train_condition_ddp.py
workers="${FLOW_GPUS:-4}"
set -- --gpus "$workers" "$@"
for arg in "$@"; do
    case "$arg" in
        --plan|--check-inputs|-h|--help) exec "${PYTHON:-python}" -Bu "$entry" "$@" ;;
    esac
done
exec "${PYTHON:-python}" -Bu -m torch.distributed.run --nnodes=1 --nproc_per_node="$workers" \
    --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29685}" "$entry" "$@"
