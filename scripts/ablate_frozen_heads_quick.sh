#!/usr/bin/env bash
# Local matched quick follow-up, requires the v1 paired cache. Never reads the test splits.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/experiments/phase_cg:$PWD:$PWD/experiments/temporal"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}" OPENBLAS_NUM_THREADS=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export FLOW_OUTPUT="${FLOW_OUTPUT:-$PWD/outputs}"
export GROOT="${GROOT:-$FLOW_OUTPUT/quick/geom_frozen_v1}"
export F_OUT="${F_OUT:-$FLOW_OUTPUT/quick/frozen_F123_v1}"
export MPLCONFIGDIR="$F_OUT/mpl"
run_followup() {
    "${PYTHON:-python}" -Bu "experiments/geometry/f_$1.py"
}
case "${1:-help}" in
    train) run_followup quick ;;
    windows|timeline|export|summary|stress) run_followup "$1" ;;
    compare)
        shift
        export PAIR_DIR="${PAIR_DIR:-$FLOW_OUTPUT/quick/FlowMoDL_F3_matched_14}"
        "${PYTHON:-python}" -Bu experiments/geometry/f_compare.py "$@" ;;
    check) "${PYTHON:-python}" -B -m unittest discover -s experiments/geometry ;;
    all)
        if [[ ! -e "$F_OUT/trained.json" ]]; then run_followup quick; fi
        run_followup windows
        run_followup timeline
        run_followup export
        run_followup summary ;;
    *) echo "Usage: bash scripts/ablate_frozen_heads_quick.sh {train|windows|timeline|export|summary|stress|compare|check|all}" ;;
esac
