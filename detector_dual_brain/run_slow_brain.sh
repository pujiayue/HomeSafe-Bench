#!/usr/bin/env bash
set -euo pipefail
exec vllm serve "${SLOW_MODEL:-Qwen/Qwen3-VL-30B-A3B-Thinking}" \
    --host 127.0.0.1 --port "${PORT:-8000}" --served-model-name "${SLOW_MODEL_NAME:-Qwen3-VL-30B}" \
    --tensor-parallel-size "${TP:-1}" --max-model-len "${MAX_MODEL_LEN:-8192}" \
    --gpu-memory-utilization "${GPU_MEM:-0.85}" --limit-mm-per-prompt '{"image":3}' \
    --trust-remote-code --distributed-executor-backend mp
