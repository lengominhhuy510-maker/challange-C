# Hackaithon 2026 — Bảng C (INNOVATOR)

**Multi-Agent LLM giải trắc nghiệm (MCQ) đa môn — offline, RAG + dual-mode**

Hệ thống đọc `/data/*.csv` → multi-agent (Wrapper/Claim → Orchestrator → Team 2-solver + Synthesis) → ghi `/output/pred.csv` (`qid,answer` ∈ A/B/C/D). Chạy hoàn toàn **offline** trong container.

- **Track:** Innovator — Sử dụng LLM để thiết kế AI Agent xử lý đa tác vụ
- **Backbone:** AutoGen2 (`pyautogen` / `ag2`) — `ReasoningAgent` cho solver tự kiểm-tự sửa
- **Tri thức:** BGE-M3 + FAISS + Qwen-Rerank (RAG embedding, dual-mode với No-RAG degradation)

---

## 1. Tổng quan

Đây là bài nộp **Bảng C** của Hackaithon 2026: xây dựng một **hệ multi-agent** dùng LLM (Qwen3.5 ≤9B / Gemma-4) để xử lý đa tác vụ học tập, được benchmark qua bài toán **trả lời câu hỏi trắc nghiệm (MCQ)** từ file CSV.

**Tác vụ chấm điểm (bắt buộc):** Container đọc `/data/public_test.csv` (hoặc `private_test.csv`) → multi-agent giải → ghi `/output/pred.csv` (`qid,answer` ∈ A/B/C/D).

**Đặc điểm sáng tạo:**

- **Xương sống theo VAI TRÒ, không theo MÔN** — mỗi câu đi qua `Claim Agent` (bóc yêu cầu + phân loại môn, **không trả lời**) → `Orchestrator` giao đúng **một** team → trong team: retrieval → **2 Solver ReasoningAgent chạy song song** → `Synthesis/Verifier` đối chiếu + critique nếu lệch (trần `MAX_REFLECT`).
- **Solver = AutoGen2 `ReasoningAgent`** — không chỉ "thực thi" một phát mà chạy vòng **Nghĩ → Đánh giá → gọi Tool Research → Sửa sai → Thực thi**, tự cải thiện lời giải ngay trong một lần chạy.
- **Tri thức = RAG embedding** (BGE-M3 → FAISS Top-k → Qwen-Rerank Top 2–3), với corpus kín do BGK cung cấp.
- **Dual-mode tự thích nghi** — có corpus → RAG-augmented; `vector_store/` rỗng → No-RAG (ẩn tool, solver dùng tri thức nền). Không crash ở cả hai kịch bản.
- **Robust-by-fallback** — mỗi câu có fallback → `pred.csv` luôn đủ dòng.

Chi tiết thiết kế và phân tích phương pháp: xem [`METHODOLOGY.md`](METHODOLOGY.md).

---

## 2. Kiến trúc nhanh

```
                          /data/*.csv
                              │  (nhiều câu chạy SONG SONG, NUM_WORKERS luồng)
                              ▼
                  ┌───────────────────────────┐
                  │  WRAPPER / CLAIM AGENT     │  (tuần tự, KHÔNG tự trả lời)
                  │  - bóc yêu cầu + ràng buộc │
                  │  - phân loại môn → tag      │  toán/lý/hóa/văn/anh/others
                  │  → JSON {claim, subject,...}│  (pydantic-validated)
                  └───────────┬───────────────┘
                              ▼
                  ┌───────────────────────────┐
                  │  ORCHESTRATOR (AutoGen2)   │  giao cho ĐÚNG MỘT team theo tag
                  │  - chọn team config         │  (1 team/câu, không chạy 5 môn)
                  │  - MAX_REFLECT cap (≤2)     │  trần vòng phản hồi
                  └───────────┬───────────────┘
                              ▼  (chọn 1 trong 6 cấu hình team)
        ┌────────┬────────┬──┴─────┬────────┬────────┬────────┐
        ▼        ▼        ▼        ▼        ▼        ▼
     Toán      Lý       Hóa      Văn      Anh     OTHERS   ← team = cùng code,
   (config)  (config) (config) (config) (config) (config)    khác prompt/few-shot/scope
        └────────┴────────┴───┬────┴────────┴────────┘
                              ▼  BÊN TRONG team được chọn:
        ┌──────────────────────────────────────────────┐
        │ 1) Retrieval: BGE-M3+FAISS Top-k → Qwen-Rerank│
        │    └ store rỗng → No-RAG (tri thức nền solver)│
        │                     │                          │
        │     ┌───────────────┴───────────────┐          │
        │     ▼ (SONG SONG)                    ▼          │
        │ 2) Solver A (model_1, temp_1)   Solver B (model_2, temp_2)
        │     │  CoT độc lập                │  CoT độc lập │
        │     │  ReasoningAgent:            │              │
        │     │   Nghĩ→Đánh giá→Tool→Sửa   │              │
        │     └───────────────┬─────────────┘          │
        │                     ▼                          │
        │ 3) SYNTHESIS / VERIFIER                        │
        │    - 2 đáp án có khớp & khớp yêu cầu đề?       │
        │    - đề xuất cải thiện? (score)               │
        │      • >0 → critique → quay lại (≤ MAX_REFLECT)│
        │      • =0 → chốt đáp án cuối                   │
        └───────────────────────┬──────────────────────┘
                                ▼
                          /output/pred.csv   (qid,answer)
                                │
                                ▼  (optional, ENABLE_DASHBOARD=1)
                      ┌───────────────────┐
                      │ Local Dashboard   │  metrics, trace, demo đa tác vụ
                      │ (FastAPI, port)   │
                      └───────────────────┘
```

**Luồng một câu hỏi:**

1. `load_test_csv` chuẩn hóa CSV (3 schema: option tách cột / options JSON / text thô) → `list[dict]`
2. **Claim Agent** bóc yêu cầu + phân loại môn (không trả lời)
3. **Orchestrator** giao cho đúng 1 team theo tag môn
4. **Retrieval** truy hồi ngữ cảnh qua `Knowledge_Retrieval_Tool` (BGE-M3+FAISS+Rerank) hoặc No-RAG
5. **2 Solver ReasoningAgent chạy SONG SONG** với CoT độc lập → đề xuất đáp án + confidence
6. **Synthesis/Verifier** đối chiếu 2 đáp án với yêu cầu đề:
   - `improvement_score == 0` → chốt đáp án
   - `>0` → critique → quay lại bước 5 (≤ `MAX_REFLECT`)
7. **Fallback:** vượt trần/lỗi/timeout → buộc chốt ứng viên tốt nhất hoặc fallback → `pred.csv` luôn đủ dòng

---

## 3. Models

Hệ thống dùng **đúng 4 model** thuộc danh sách cho phép. Tất cả được bundle sẵn trong Docker image lúc build — **không tải mạng lúc chấm**.

| Vai trò | Model | HF ID | Vai trò chi tiết |
|---------|-------|-------|------------------|
| **Claim + Solver A** | Qwen3-4B Instruct 2507 FP8 | `Qwen/Qwen3-4B-Instruct-2507-FP8` | Bóc yêu cầu, phân loại môn; suy luận solver A với temperature thấp (0.2) cho ổn định |
| **Solver B** | Gemma-4 26B A4B-it | `google/gemma-4-26B-A4B-it` | Suy luận solver B với temperature cao hơn (0.7) để tạo diversity cho ensemble |
| **Embedding** | BGE-M3 | `BAAI/bge-m3` | Mã hóa câu hỏi + chunks corpus → vector; đa ngữ, hợp tiếng Việt |
| **Reranker** | Qwen-Rerank | `Qwen/Qwen3-Reranker-4B` | Lọc Top-k → Top 2–3 đoạn có score > ngưỡng (0.7) trước khi đưa cho solver |

**Lý do chọn:**

- **2 solver khác family** (Qwen3.5 + Gemma-4): ensemble hai model độc lập → diversity cao, bắt lỗi chéo.
- **BGE-M3**: state-of-the-art embedding đa ngữ, hỗ trợ tiếng Việt tốt.
- **Qwen-Rerank**: rerank chất lượng cao giảm nhiễu ngữ cảnh trước khi đưa cho solver.

---

## 4. Yêu cầu phần cứng

| Hạng mục | Khuyến nghị |
|----------|-------------|
| **GPU VRAM** (chạy 2 solver song song: Qwen-7B + Gemma-26B) | **~30–40 GB** (ước lượng cho fp16; 4-bit giảm đáng kể) |
| **RAM hệ thống** | ≥ 64 GB (cho FAISS + embedding cache + parallel workers) |
| **Disk** | ≥ 100 GB (image Docker chứa 4 model, đặc biệt Gemma-26B rất nặng) |
| **CUDA** | ≥ 12.1, driver NVIDIA tương thích |

> ⚠️ **Lưu ý VRAM:** chạy song song 2 model khác family (Qwen-7B + Gemma-26B) ngốn VRAM lớn. Ngưỡng thực tế phụ thuộc quantization, batch size, và KV-cache; benchmark trên máy thật trước khi nộp.

### Cách hạ tải nếu máy chấm thiếu VRAM

Có ba cách (kết hợp được), tất cả qua biến môi trường, **không đổi code**:

1. **Giảm số câu chạy song song:**
   ```env
   NUM_WORKERS=2    # mặc định 4; giảm xuống 1–2 nếu OOM
   ```

2. **Trỏ cả hai solver về một model nhẹ hơn:**
   ```env
   SOLVER_1_MODEL=qwen3.5:7b-instruct
   SOLVER_2_MODEL=qwen3.5:7b-instruct   # trùng model, vẫn chạy 2 lần nhưng cùng VRAM footprint
   ```
   Hoặc dùng model nhẹ hơn (Qwen-1.5B / Gemma-2B) nếu được phép.

3. **Tắt vòng reasoning nội bộ của solver:**
   ```env
   REASONING_MODE=0    # hạ về single-shot (1 lần gọi LLM); giảm token & thời gian
   ```

4. **Quantization 4-bit** (nếu LLM server hỗ trợ, vd vLLM `--quantization awq`/`--quantization bitsandbytes`): giảm ~75% VRAM, accuracy giảm nhẹ.

---

## 5. Reproduce

### 5.1 Chuẩn bị corpus (tùy chọn — bỏ qua nếu muốn No-RAG)

Nếu BGK cung cấp tài liệu tham khảo, bỏ file `.txt`/`.pdf` vào `data/knowledge_base/`:

```bash
cp /your/corpus/*.txt data/knowledge_base/
```

Nếu **không có** corpus, bỏ qua bước này — hệ tự chạy chế độ No-RAG (xem §8).

### 5.2 Build vector store (chỉ khi có corpus)

```bash
python scripts/ingest_db.py
```

→ Tạo `data/vector_store/index.faiss` + `data/vector_store/knowledge.sqlite`.

Nếu `knowledge_base/` trống → in thông báo & skip, không crash.

### 5.3 Build Docker image

```bash
docker build -t hackaithon-bangc .
```

Image tự bundle 4 model (Qwen3.5, Gemma-4, BGE-M3, Qwen-Rerank) lúc build. Build-time cần internet; runtime hoàn toàn offline.

### 5.4 Chạy chấm điểm

```bash
docker run --gpus all -v ./data:/data -v ./output:/output \
  -e SOLVER_1_MODEL=qwen3.5:7b-instruct -e SOLVER_2_MODEL=gemma4:26b-it \
  hackaithon-bangc
```

Container tự động: (1) bật LLM server OpenAI-compatible trong container → (2) chờ healthcheck `/v1/models` → (3) chạy inference. Kết quả: `/output/pred.csv` với 2 cột `qid,answer`.

---

## 6. Submission config

Cấu hình **đúng** cho lúc nộp bài (2 solver khác family, ensemble tối đa):

```env
SOLVER_1_MODEL=Qwen/Qwen3.5-7B-Instruct     # họ Qwen3.5 ≤9B
SOLVER_2_MODEL=google/gemma-4-26B-A4B-it    # họ Gemma-4
SOLVER_1_TEMPERATURE=0.2
SOLVER_2_TEMPERATURE=0.7
```

**Truyền qua Docker run** (ví dụ tích hợp vào submission):

```bash
docker run --gpus all \
  -v ./data:/data \
  -v ./output:/output \
  -e SOLVER_1_MODEL=Qwen/Qwen3.5-7B-Instruct \
  -e SOLVER_2_MODEL=google/gemma-4-26B-A4B-it \
  -e SOLVER_1_TEMPERATURE=0.2 \
  -e SOLVER_2_TEMPERATURE=0.7 \
  hackaithon-bangc
```

**Lưu ý dev:** lúc phát triển trên máy yếu, trỏ cả hai solver về **cùng một model nhẹ** để test logic song song mà không hết VRAM:

```env
SOLVER_1_MODEL=qwen3.5:7b-instruct
SOLVER_2_MODEL=qwen3.5:7b-instruct    # trùng model
```

Code không đổi; chỉ env vars.

---

## 7. Environment variables

Bảng đầy đủ các biến môi trường cấu hình hệ thống (load qua `AgentConfig.from_env()`, sai kiểu nổ sớm lúc khởi động):

| Env | Ý nghĩa | Mặc định |
|-----|---------|----------|
| `SOLVER_1_MODEL` | Model solver A (Claim + solve) | `Qwen/Qwen3.5-7B-Instruct` |
| `SOLVER_2_MODEL` | Model solver B (ensemble, khác family) | `google/gemma-4-26B-A4B-it` |
| `SOLVER_1_TEMPERATURE` | Temperature solver A (thấp = ổn định) | `0.2` |
| `SOLVER_2_TEMPERATURE` | Temperature solver B (cao = diversity) | `0.7` |
| `EMBEDDING_MODEL` | Model embedding (BGE-m3) | `BAAI/bge-m3` |
| `RERANKER_MODEL` | Model reranker (Qwen-Rerank) | `Qwen/Qwen3-Reranker-4B` |
| `KNOWLEDGE_DB_PATH` | Thư mục corpus thô (BGK bỏ vào) | `data/knowledge_base` |
| `VECTOR_DB_PATH` | Thư mục FAISS index tự sinh | `data/vector_store` |
| `RETRIEVE_TOP_K` | Số đoạn FAISS lấy trước rerank | `5` |
| `RERANK_THRESHOLD` | Ngưỡng giữ đoạn sau rerank (Top 2–3) | `0.7` |
| `LLM_BASE_URL` | Endpoint OpenAI-compatible phục vụ model | `http://localhost:23526/v1` |
| `MAX_REFLECT` | Trần vòng critique→solve | `2` |
| `NUM_WORKERS` | Số câu chạy song song | `4` |
| `REASONING_MODE` | Bật ReasoningAgent (1) / single-shot (0) | `1` |
| `REASON_METHOD` | Phương pháp reasoning: `beam_search` / `mcts` / `lats` | `beam_search` |
| `MEMORY_WINDOW` | Cắt tỉa chat_history: 0=reset mỗi câu; N=sliding window | `0` |
| `HUMAN_INPUT_MODE` | Luôn `NEVER` khi chấm (batch tự động) | `NEVER` |
| `ENABLE_DASHBOARD` | Bật dashboard demo (0/1) | `0` |
| `DASHBOARD_PORT` | Port dashboard (FastAPI) | `8000` |

**Ghi chú một số biến quan trọng:**

- **`REASONING_MODE`**: `1` bật vòng Nghĩ→Đánh giá→Tool→Sửa→Thực thi của `ReasoningAgent`. `0` hạ về single-shot (1 lần gọi LLM) để chạy nhanh/tiết kiệm VRAM lúc dev.
- **`REASON_METHOD`**: chỉ áp dụng khi `REASONING_MODE=1`. `beam_search` rẻ, đủ cho MCQ. `mcts`/`lats` mạnh hơn nhưng tốn token.
- **`MEMORY_WINDOW`**: `0` = gọi `.reset()` giải phóng `chat_history` mỗi câu (an toàn nhất cho MCQ độc lập, chống tràn context batch lớn). `>0` = sliding window giữ N tin nhắn gần nhất (dùng khi đề có cụm câu liên kết).
- **`HUMAN_INPUT_MODE`**: **luôn `NEVER`** khi chấm — ReasoningAgent không bao giờ dừng chờ người nhập (một câu treo = kẹt cả batch). Bật sang mode khác chỉ dành cho Future Deploy tương tác.

---

## 8. No-RAG mode (dual-mode tự thích nghi)

Hệ hỗ trợ **hai chế độ** tự động chuyển đổi:

### 8.1 Có corpus → RAG-augmented

- `data/knowledge_base/` có file → chạy `python scripts/ingest_db.py` → `data/vector_store/` có `index.faiss`
- Runtime: `Retriever.load(...)` thấy index → load FAISS + embedding + reranker
- Orchestrator đăng ký `Knowledge_Retrieval_Tool` cho 2 solver → mỗi solver có thể gọi tool lấy ngữ cảnh trong vòng Nghĩ→Đánh giá→Tool→Sửa
- 2 Solver nhận Top 2–3 ngữ cảnh sạch (đã rerank) → suy luận

### 8.2 Không có corpus → No-RAG (pure multi-agent)

- `data/knowledge_base/` trống → `ingest_db.py` in "Thư mục trống, bỏ qua build DB", thoát, **không crash**
- `data/vector_store/` rỗng → `Retriever.load(...)` **return None** (không load embedding/reranker, không tốn VRAM)
- Orchestrator **không đăng ký** `Knowledge_Retrieval_Tool` cho solver → tool bị ẩn hoàn toàn
- 2 Solver vẫn chạy SONG SONG bình thường, dùng **tri thức nền** trong "não" model để suy luận

### 8.3 Đảm bảo an toàn

- Cả hai nhánh đều **không crash**, **không lỗi tìm file rỗng**.
- `pred.csv` luôn đủ dòng nhờ fallback (xem §9).
- Đây là thiết kế **dual-mode tự thích nghi** — một code-base, hai chế độ, tự phát hiện.

---

## 9. Dashboard demo (optional)

Dashboard local dùng để **trình diễn** đa tác vụ và trace agent — **không ảnh hưởng điểm chấm**, mặc định tắt.

### Bật dashboard

```bash
docker run --gpus all -e ENABLE_DASHBOARD=1 -p 8000:8000 \
  -v ./data:/data -v ./output:/output \
  -e SOLVER_1_MODEL=qwen3.5:7b-instruct -e SOLVER_2_MODEL=gemma4:26b-it \
  hackaithon-bangc
```

Dashboard chạy ở `http://localhost:8000` (port chỉnh qua `DASHBOARD_PORT`).

### Tính năng

- **Tab Run:** chọn file CSV → chạy inference → bảng kết quả + accuracy + thời gian/câu + số fallback.
- **Tab Trace:** xem luồng agent cho 1 câu cụ thể: Claim → team được giao → ngữ cảnh RAG (hoặc No-RAG) → 2 Solver song song → Synthesis → đáp án chốt.
- **Tab Retrieval (RAG):** trạng thái vector store, thử truy vấn, xem Top-k FAISS + điểm rerank.
- **Tab Multi-task:** nhập câu tự do → chọn tác vụ (Trả lời / Giải thích / Tóm tắt / Gợi ý bước) → demo đa tác vụ ngoài MCQ.

### Lưu ý vận hành khi chấm

Mặc định `ENABLE_DASHBOARD=0` → entrypoint **chỉ chạy inference**, không spawn dashboard. Dashboard bật khi demo.

---

## 10. Cấu trúc repo

```
src/run_inference.py       # entrypoint chính (CSV → pred.csv)
src/config.py              # AgentConfig/SolverConfig/SolverOutput (pydantic)
src/data_loader.py         # load_test_csv: 3 schema CSV + phòng vệ
src/orchestrator.py        # AutoGen2: chọn team, MAX_REFLECT, register tool
src/agents/
  claim_agent.py           # bóc yêu cầu + phân loại môn (KHÔNG trả lời)
  solver.py                # ReasoningAgent wrapper + run_two_solvers_parallel
  synthesis.py             # đối chiếu 2 đáp án với đề, improvement_score
  teams.py                 # 6 cấu hình team (toán/lý/hóa/văn/anh/others)
  cot_templates.py         # khung Chain-of-Thought theo dạng câu
src/retrieval.py           # Knowledge_Retrieval_Tool (BGE-M3+FAISS+Rerank)
src/knowledge_store.py     # SQLite metadata + gzip content
src/fallback.py            # fallback_answer + checkpoint
src/dashboard/             # FastAPI dashboard (optional)
scripts/ingest_db.py       # knowledge_base/ → vector_store/ (offline 1 lần)
scripts/evaluate_local.py  # đo accuracy trên validation
data/knowledge_base/       # corpus thô (BGK bỏ vào)
data/vector_store/         # FAISS index tự sinh
entrypoint.sh              # spawn LLM server + healthcheck + inference
Dockerfile                 # bundle 4 model, offline runtime
requirements.txt
config.yaml
.env.example
README.md                  # file này
METHODOLOGY.md             # thuyết minh phương pháp
```

---

## 11. Submission checklist (tóm tắt)

- [x] Đọc `/data/public_test.csv` hoặc `private_test.csv` tự động
- [x] Ghi `/output/pred.csv` với 2 cột `qid,answer` (A/B/C/D), đủ dòng
- [x] Chạy offline trong container (model bundle sẵn)
- [x] `entrypoint.sh` bật LLM server + healthcheck `/v1/models`
- [x] 4 model (Qwen3.5, Gemma-4, BGE-M3, Qwen-Rerank) bundle trong image
- [x] Chỉ dùng model cho phép
- [x] 2 solver khác family (Qwen + Gemma)
- [x] `pred.csv` có đủ dòng nhờ fallback (không bao giờ thiếu)
- [x] No-RAG mode: store rỗng → ẩn tool, không crash
- [x] `MAX_REFLECT`, `NUM_WORKERS`, `MEMORY_WINDOW`, model id cấu hình qua env
- [x] `MEMORY_WINDOW=0` reset mỗi câu → chống tràn context batch lớn
- [x] `HUMAN_INPUT_MODE=NEVER` → batch ReasoningAgent tự động
- [x] `AgentConfig` pydantic parse dict/json, sai cấu hình nổ sớm
- [x] README ghi rõ submission config (Qwen + Gemma) + cách hạ tải VRAM

---

*End of README — Hackaithon 2026 Bảng C.*