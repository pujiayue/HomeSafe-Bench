#!/usr/bin/env bash
# Supply one or more model paths/IDs. CUDA_VISIBLE_DEVICES is inherited.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${VIDEO_DIR:?Set VIDEO_DIR to the video directory}"
(( $# )) || { echo "Usage: $0 MODEL [MODEL ...]" >&2; exit 2; }
port=${PORT:-8000}
client=client_test.py
out=${OUTPUT_DIR:-"$here/results"}
if [[ ${TASK:-detection} == severity ]]; then
    client=client_test_severity.py
    out=${OUTPUT_DIR:-"$here/results/severity"}
fi
mkdir -p "$out"
pid=
cleanup() {
    if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
        pid=
    fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
for model in "$@"; do
    python3 -c 'import socket,sys
with socket.socket() as s: s.bind(("127.0.0.1",int(sys.argv[1])))' "$port"
    log="$out/server-$port.log"
    vllm serve "$model" --host 127.0.0.1 --port "$port" --trust-remote-code \
        --served-model-name "$model" --tensor-parallel-size "${TP:-1}" \
        --max-model-len "${MAX_MODEL_LEN:-40960}" --gpu-memory-utilization "${GPU_MEM:-0.85}" \
        --limit-mm-per-prompt '{"image":20}' >"$log" 2>&1 &
    pid=$!
    ready=0
    for ((i=0; i<${STARTUP_POLLS:-150}; i++)); do
        kill -0 "$pid" 2>/dev/null || break
        if curl --noproxy '*' -fs --max-time 3 "http://127.0.0.1:$port/health" >/dev/null; then
            ready=1
            break
        fi
        sleep 5
    done
    (( ready )) || { tail -n 15 "$log" >&2; exit 1; }
    python3 "$here/$client" --model_path "$model" --video_dir "$VIDEO_DIR" \
        --output_dir "$out" --api_base "http://127.0.0.1:$port/v1"
    cleanup
done
