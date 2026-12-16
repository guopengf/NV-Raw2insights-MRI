#!/usr/bin/env bash
# Stage 1 learns B8F's 32 coefficients. Stage 2 learns F3's 4448 weights only.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."

name=b8f_f3
output="${FLOW_OUTPUT:-$PWD/outputs}"
epochs=10
slices=8
resume=0
common=()
while (( $# )); do
    case "$1" in
        --name) name="${2:?Missing name}"; shift 2 ;;
        --output) output="${2:?Missing output}"; shift 2 ;;
        --epochs) epochs="${2:?Missing epochs}"; shift 2 ;;
        --x-slices) slices="${2:?Missing slice count}"; shift 2 ;;
        --resume) resume=1; shift ;;
        --plan|--fp32) common+=("$1"); shift ;;
        --manifest|--mapping|--dataset-root|--teacher|--device)
            common+=("$1" "${2:?Missing value}"); shift 2 ;;
        --help|-h)
            echo 'bash scripts/train_b8f_f3_full.sh [--name PAIR] [--output DIR] [--epochs N] [--x-slices N]'
            echo '  [--teacher FILE] [--manifest FILE] [--mapping FILE | --dataset-root DIR]'
            echo '  [--device cuda:0] [--fp32] [--plan] [--resume]'
            exit 0 ;;
        *) echo "Unrecognized option $1" >&2; exit 2 ;;
    esac
done
[[ "$name" =~ ^[[:alnum:]][[:alnum:]_-]*$ ]] || { echo "Invalid name" >&2; exit 2; }
common+=(--output "$output" --epochs "$epochs" --x-slices "$slices")
base="$output/full/${name}_b8f/velocity/last.pt"
head="$output/full/${name}_f3/last.pt"
first=()
second=()
if (( resume )); then
    if [[ -f "$base" ]]; then first+=(--resume); fi
    if [[ -f "$head" ]]; then second+=(--resume); fi
fi

bash scripts/train_temporal_full.sh --name "${name}_b8f" --freeze-backbone --only velocity \
    "${common[@]}" "${first[@]}"
bash scripts/train_frozen_heads_full.sh --name "${name}_f3" --base "$base" --only F3 \
    "${common[@]}" "${second[@]}"
