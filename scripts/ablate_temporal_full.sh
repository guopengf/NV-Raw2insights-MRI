#!/usr/bin/env bash
set -euo pipefail
exec bash "$(dirname "$0")/train_temporal_full.sh" --ablation "$@"
