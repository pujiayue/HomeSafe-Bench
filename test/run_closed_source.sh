#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${VIDEO_DIR:?Set VIDEO_DIR to the video directory}"
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY for the selected compatible endpoint}"
(( $# )) || { echo "Usage: $0 MODEL [MODEL ...]" >&2; exit 2; }
for model in "$@"; do
    python3 "$here/client_closed_source.py" --model "$model" --video_dir "$VIDEO_DIR" \
        --base_url "${BASE_URL:-https://api.openai.com/v1}" \
        --output_file "${OUTPUT_DIR:-$here/results}/results_${model//\//-}.json"
done
