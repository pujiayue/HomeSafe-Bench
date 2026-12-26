#!/usr/bin/env bash
# This legacy launcher serves Qwen3-VL. For Omni use test_qwen3-omni_delay_time.py.
set -euo pipefail
export PORT=${PORT:-8005}
export VIDEO_DIR=${VIDEO_DIR:-${DATASET_DIR:-}}
exec bash "$(dirname "$0")/../run_all_models.sh" "${MODEL_PATH:-Qwen/Qwen3-VL-30B-A3B-Thinking}"
