#!/usr/bin/env bash
# TEST ONLY — copy entrypoint.sh + thêm vLLM args để chạy trên WSL2 + 8GB VRAM.
# Diff vs entrypoint.sh gốc:
#   + --gpu-memory-utilization 0.85
#   + --max-model-len 8192
#   + --enforce-eager
#   + sed patch vllm/platforms/interface.py: ép in_wsl()=False
#     Lý do: vLM V1 init UvaBuffer luôn yêu cầu pin_memory; vLM detect WSL2
#     kernel "microsoft" → pin_memory=False → UVA unavailable → RuntimeError.
#     Patch in-container chỉ ảnh hưởng container test, không động code repo.
set -e

LLM_BASE_URL="${LLM_BASE_URL:-http://localhost:23526/v1}"

# WSL2 pin_memory override — patch vLLM in-place (chỉ trong container test)
VLLM_IFACE=/usr/local/lib/python3.12/dist-packages/vllm/platforms/interface.py
if grep -q '"microsoft" in " ".join(platform.uname()).lower()' "$VLLM_IFACE"; then
    echo "Patching $VLLM_IFACE to bypass WSL pin_memory check..."
    sed -i 's|"microsoft" in " ".join(platform.uname()).lower()|False|' "$VLLM_IFACE"
fi

# 1) Bật vLLM server (test: gpu-memory-utilization + max-model-len giảm + eager)
echo "Starting vLLM server on port 23526 (TEST MODE: 4B model, low VRAM, eager, WSL patched)..."
python3 -m vllm.entrypoints.openai.api_server \
    --model /models/qwen \
    --served-model-name "${SOLVER_1_MODEL:-qwen3.5:9b}" \
    --port 23526 \
    --gpu-memory-utilization 0.80 \
    --max-model-len 2048 \
    --max-num-seqs 1 \
    --cpu-offload-gb 4 \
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
