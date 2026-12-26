#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
shopt -s nullglob
files=("${DATA_DIR:-$here}"/results_severity_only_*.json)
(( ${#files[@]} )) || { echo "No severity results" >&2; exit 1; }
python3 "$here/evaluate_severity.py" "${GT_FILE:-$here/anno_truth_final.json}" "${files[@]}" > "${OUTPUT_CSV:-severity_evaluation_results.csv}"
