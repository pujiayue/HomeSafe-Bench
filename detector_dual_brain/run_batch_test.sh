#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${VIDEO_DIR:?Set VIDEO_DIR to the video directory}"
exec python3 "$here/dual_brain.py" --video-dir "$VIDEO_DIR" \
    --output "${OUTPUT_DIR:-$here/test_results_json}" \
    --api-base "${SLOW_API_BASE:-http://127.0.0.1:${PORT:-8000}/v1}" "$@"
