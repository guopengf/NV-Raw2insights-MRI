#!/usr/bin/env bash
# Local matched development protocol. This entry point never calls full or test.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHON="${PYTHON:-python}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export FLOW_OUTPUT="${FLOW_OUTPUT:-$PWD/outputs}"
export GNAME="${GNAME:-geom_frozen_replay}"
[[ "$GNAME" =~ ^[[:alnum:]][[:alnum:]_-]*$ ]] || exit 2
export FROOT="${FROOT:-$FLOW_OUTPUT/quick/frozen_D_cf24d49}"
export GROOT="$FLOW_OUTPUT/quick/$GNAME"
export MPLCONFIGDIR="$GROOT/mpl"
[[ "$GROOT" != "$FROOT" ]] || exit 2

geometry_python() {
    "$PYTHON" -Bu "experiments/geometry/$1.py"
}

geometry_d() {
    local v="$1"
    local extra=()
    [[ "$v" == inr_T_std || "$v" == index_T_std ]] || exit 2
    if [[ -e "$GROOT/$v/done.json" ]]; then return 0; fi
    if [[ -f "$GROOT/$v/last.pt" ]]; then extra+=(--resume); fi
    bash scripts/temporal.sh train --profile quick --name "$GNAME" --config "$GROOT/d_config.json" \
        --freeze-backbone --epochs 10 --only "$v" "${extra[@]}"
}

geometry_heads() {
    geometry_python pilot
    if [[ ! -f "$GROOT/head_training.json" ]]; then geometry_python train; fi
    geometry_python evaluate
    geometry_python encoding_checks
}

geometry_diagnostics() {
    geometry_python audit_freeze
    geometry_python diagnose
}

case "${1:-help}" in
    prepare) geometry_python prepare ;;
    index_T_std|inr_T_std) geometry_d "$1" ;;
    heads) geometry_heads ;;
    diagnostics) geometry_diagnostics ;;
    endpoints|waveform|summary) geometry_python "$1" ;;
    check) "$PYTHON" -B -m unittest discover -s experiments/geometry ;;
    all)
        geometry_python prepare
        geometry_d index_T_std
        geometry_d inr_T_std
        geometry_diagnostics
        geometry_heads
        geometry_python endpoints
        geometry_python waveform
        geometry_python summary ;;
    *) echo "Usage: bash scripts/ablate_geometry_quick.sh {all|prepare|index_T_std|inr_T_std|diagnostics|heads|endpoints|waveform|summary|check}" ;;
esac
