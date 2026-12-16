#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
# Launch as modules so scripts/models and scripts/utils.py do not shadow FlowMoDL.
# The public training default is always the original Train cohort.
# A reduced training run must explicitly select --profile quick or scale.
if [[ "${1:-}" == "train" ]]; then
    explicit_profile=0
    for opt in "$@"; do
        case "$opt" in --profile|--profile=*) explicit_profile=1 ;; esac
    done
    if (( ! explicit_profile )); then
        shift
        set -- full "$@"
    fi
fi
if [[ "${1:-}" == "full" ]]; then
    shift
    exec "${PYTHON:-python}" -Bu -m scripts.temporal_full "$@"
fi
if [[ "${1:-}" == "intervene" ]]; then
    shift
    exec "${PYTHON:-python}" -Bu -m scripts.temporal_intervention "$@"
fi
if [[ "${1:-}" == "compare" ]]; then
    shift
    exec "${PYTHON:-python}" -Bu -m scripts.compare_temporal "$@"
fi
if [[ "${1:-}" == "context" ]]; then
    shift
    exec "${PYTHON:-python}" -Bu -m scripts.prepare_temporal_context "$@"
fi
exec "${PYTHON:-python}" -Bu experiments/temporal/main.py "$@"
