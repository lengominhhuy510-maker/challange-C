#!/usr/bin/env bash
# Single vLLM server — 2 solver chia sẻ Qwen3-4B-Instruct-2507-FP8, khác temperature
# để có diversity (Solver A T=0.2, Solver B T=0.7). Emergency 1-hour build path.
set -e

LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:23526/v1}"

# WSL2 pin_memory bypass — vLLM v0.23 V1 engine yêu cầu CUDA UVA cho UvaBuffer,
# WSL2 + consumer GPU không expose UVA → RuntimeError. Patch in-place chỉ ảnh
# hưởng container (Linux native: pattern không match, sed thành no-op).
sed -i 's|"microsoft" in " ".join(platform.uname()).lower()|False|' \
    /usr/local/lib/python3.12/dist-packages/vllm/platforms/interface.py || true

# 1) Bật vLLM server
echo "Starting vLLM server on port 23526..."
python3 -m vllm.entrypoints.openai.api_server \
    --model /models/qwen \
    --served-model-name "${SOLVER_1_MODEL:-qwen3.5:9b}" \
    --port 23526 \
    --gpu-memory-utilization 0.85 \
    --max-model-len 8192 \
    --enforce-eager &
LLM_PID=$!

cleanup() {
    echo "Cleaning up LLM server..."
    kill "$LLM_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

# 2) Healthcheck
echo "Waiting for LLM server at ${LLM_BASE_URL}/models ..."
TIMEOUT=180; ELAPSED=0
until curl -sf "${LLM_BASE_URL}/models" >/dev/null; do
    sleep 2; ELAPSED=$((ELAPSED+2))
    [ $ELAPSED -ge $TIMEOUT ] && echo "ERROR: LLM server timeout" && exit 1
done
echo "LLM server ready."

# 3) Dashboard optional
if [ "${ENABLE_DASHBOARD:-0}" = "1" ]; then
    echo "Starting dashboard on port ${DASHBOARD_PORT:-8000}..."
    python3 -m src.dashboard.app &
fi

# 4) Inference — KHÔNG dùng exec để trap cleanup fire khi inference kết thúc
echo "Running inference: --data-dir ${DATA_DIR:-/data} --output-dir ${OUTPUT_DIR:-/output}"
python3 -m src.run_inference \
    --data-dir "${DATA_DIR:-/data}" \
    --output-dir "${OUTPUT_DIR:-/output}"
