# Dockerfile — Hackaithon 2026 Bảng C
# Multi-Agent MCQ system (AG2 ReasoningAgent backbone).
# Spec: idea_c.md §9 — "Cách B: tải trọng số lúc build, chạy offline lúc chấm."
#
# Build-time: CẦN internet (pip + huggingface-cli).
# Run-time : 100% offline — model đã bundle trong image, TRANSFORMERS_OFFLINE=1.

# ── Base ─────────────────────────────────────────────────────────────────────
FROM vllm/vllm-openai:v0.23.0

# Tránh interactive prompt của apt + ép Python UTF-8 cho log tiếng Việt.
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8

# Curl cho healthcheck LLM server; git cho huggingface-cli nếu cần clone.
# Build-essential để pip dựng wheel cho một số gói (faiss, sentence-transformers).
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        git \
        build-essential \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ── Python dependencies ──────────────────────────────────────────────────────
# Copy requirements trước để Docker cache layer khi code đổi mà deps không đổi.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir 'huggingface_hub[cli]'

# ── Bundle model weights lúc BUILD (build-time cần mạng, run-time thì không) ─
# EMERGENCY 1-MODEL PATH: chỉ Qwen + bge + reranker để build kịp 1h.
# 2 solver chia sẻ Qwen3-4B-Instruct-2507-FP8 nhưng khác temperature (0.2 vs 0.7) → diversity.
# FP8 quantization (~4GB) để fit cả consumer GPU 8GB lẫn datacenter GPU.
# Dùng `hf` CLI (vllm v0.23.0 có hf_hub 1.x, huggingface-cli đã deprecated).
RUN mkdir -p /models && \
    hf download Qwen/Qwen3-4B-Instruct-2507-FP8 --local-dir /models/qwen   && \
    hf download BAAI/bge-m3                     --local-dir /models/bge    && \
    hf download Qwen/Qwen3-Reranker-4B          --local-dir /models/rerank

# Runtime đọc local, chặn mọi call mạng lúc CHẤM.
ENV HF_HOME=/models \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_OFFLINE=1

# ── Source code ──────────────────────────────────────────────────────────────
COPY . .

# Dựng sẵn khung thư mục data/ (BGK mount /data lúc chấm, nhưng cấu trúc
# knowledge_base/ + vector_store/ phải có sẵn trong image theo spec §6.0).
RUN mkdir -p /app/data/knowledge_base /app/data/vector_store

# ── Defaults (override được lúc `docker run -e ...`) ─────────────────────────
ENV PYTHONPATH=/app \
    ENABLE_DASHBOARD=0 \
    DASHBOARD_PORT=8000 \
    LLM_BASE_URL=http://localhost:23526/v1 \
    DATA_DIR=/data \
    OUTPUT_DIR=/output \
    SOLVER_1_MODEL=qwen3.5:9b \
    SOLVER_2_MODEL=qwen3.5:9b \
    SOLVER_1_TEMPERATURE=0.2 \
    SOLVER_2_TEMPERATURE=0.7 \
    MAX_REFLECT=2 \
    MEMORY_WINDOW=0 \
    NUM_WORKERS=4 \
    REASONING_MODE=1 \
    HUMAN_INPUT_MODE=Never \
    KNOWLEDGE_DB_PATH=data/knowledge_base \
    VECTOR_DB_PATH=data/vector_store \
    RETRIEVE_TOP_K=5 \
    RERANK_THRESHOLD=0.7 \
    EMBEDDING_MODEL=BAAI/bge-m3 \
    RERANKER_MODEL=Qwen/Qwen3-Reranker-4B

# ── Volumes & ports ──────────────────────────────────────────────────────────
# /data  : BGK mount CSV + (tuỳ chọn) corpus knowledge_base vào đây.
# /output: BGK mount ra host để lấy pred.csv.
VOLUME ["/data", "/output"]

# 23526: LLM server OpenAI-compatible (vLLM) — entrypoint.sh bật & healthcheck.
# 8000 : Dashboard local (optional, ENABLE_DASHBOARD=1).
EXPOSE 23526 8000

# ── Entrypoint ───────────────────────────────────────────────────────────────
# entrypoint.sh: bật LLM server → healthcheck → (optional) dashboard → inference.
ENTRYPOINT ["bash", "entrypoint.sh"]
