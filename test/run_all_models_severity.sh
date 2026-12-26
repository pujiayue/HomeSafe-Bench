#!/usr/bin/env bash
set -euo pipefail
export TASK=severity
exec bash "$(dirname "$0")/run_all_models.sh" "$@"
