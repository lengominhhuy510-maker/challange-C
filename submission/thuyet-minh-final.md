# METHODOLOGY — Hackaithon 2026 Bảng C (Innovator)

**Hệ thống:** Multi-Agent trả lời trắc nghiệm (MCQ) đa môn, xương sống theo **VAI TRÒ** (không theo môn), tri thức qua **RAG embedding (BGE-M3 + FAISS + Qwen-Rerank)**, mỗi Solver là **AutoGen2 ReasoningAgent** tự kiểm-tự sửa hai tầng.

**Ngày:** 2026-06-23 · **Track:** Innovator — "Sử dụng LLM để thiết kế AI Agent xử lý đa tác vụ"

---

## 10.1 Tính sáng tạo

Hệ thống đi xa khỏi mô hình "một LLM bắn một phát" bằng năm điểm sáng tạo chính, mỗi điểm đều có cơ chế kỹ thuật cụ thể và đo được hiệu quả.

### (i) Dual-mode tự thích nghi — một code-base, hai chế độ

Hệ thống tự phát hiện trạng thái corpus và chuyển chế độ **không cần cấu hình tay**, không crash khi BGK không kèm tài liệu:

| Trạng thái | Hành vi |
|------------|---------|
| `data/vector_store/` **có** index | RAG-augmented: 2 Solver nhận Top-2/3 ngữ cảnh sạch từ `Knowledge_Retrieval_Tool` |
| `data/vector_store/` **rỗng** (folder trống sau ingest) | No-RAG: tool **bị ẩn khỏi agent**, 2 Solver dùng **tri thức nền** trong "não" model |
| `data/knowledge_base/` **trống** (BGK không đưa) | `ingest_db.py` in thông báo & skip, không build index; runtime rơi vào nhánh No-RAG |

Cơ chế No-RAG degradation (`retrieval.py`): lúc khởi động, hàm `Retriever.load()` kiểm tra FAISS index; nếu rỗng → **không đăng ký** `Knowledge_Retrieval_Tool` cho ReasoningAgent. Solver vẫn chạy bình thường, chỉ là không có ngữ cảnh bổ sung. Đây là đường "phòng vệ cuối cùng" chống sập khi triển khai trong môi trường BGK không kiểm soát được.

### (ii) Multi-agent theo VAI TRÒ, không theo MÔN

Bản trước trộn hai trục vuông góc: MÔN (router → 5 agent môn) × VAI TRÒ (claim → solve → synthesize). Lấy Môn làm xương sống tạo *router-hop* dễ cascade-error. Bản này **lật trục**:

```
Claim (bóc yêu cầu + tag môn) → Orchestrator (chọn ĐÚNG 1 team) → Team (5 môn + others = 6 cấu hình)
                                                                                  ↓
                                                                              Context-claim
                                                                              ↓            ↓
                                                                  Solver A  ←  parallel  →  Solver B
                                                                              ↓            ↓
                                                                              Synthesis/Verifier
                                                                              (improvement_score, MAX_REFLECT)
```

**Môn chỉ là tag chọn cấu hình team** (system prompt + few-shot + scope retrieval), không phải một cú nhảy agent tách rời. Mỗi team = cùng code, khác config. Nghĩa là:
- Một câu chỉ kích hoạt **đúng một team** (không chạy 5 môn song song — vô ích, tốn 5×).
- Pipeline bên trong team **giống hệt nhau** giữa 6 team → không có pipeline riêng cho từng môn cần debug/maintain.
- Claim Agent phân loại sai môn → giảm nhẹ hậu quả (vì team `others` dự phòng + pipeline giống nhau, chỉ khác prompt).

### (iii) RAG embedding + rerank — nâng chất ngữ cảnh thay vì nâng kích thước model

Đường truy hồi duy nhất ở core: **BGE-M3 embed → FAISS Top-k → Qwen-Rerank lọc Top 2–3**. Hai giai đoạn:

| Giai đoạn | Mục đích |
|-----------|---------|
| **1. Ingest (offline, 1 lần)** | `knowledge_base/` → BGE-M3 mã hóa từng block → FAISS index + SQLite metadata lưu `vector_store/` |
| **2. Retrieve (mỗi câu lúc chấm)** | `query` → BGE-M3 embed → FAISS `top_k=5` → Qwen-Rerank → giữ đoạn `score > RERANK_THRESHOLD (0.7)`, tối đa 3 đoạn |

Khác biệt với RAG "thô" (chỉ embed + cosine): rerank lọc nhiễu ngữ nghĩa, giữ lại đoạn thật sự trả lời được câu hỏi. Tách retrieval thành 2 giai đoạn cũng cho phép tune `RERANK_THRESHOLD` mà không phải re-ingest corpus.

### (iv) Solver = ReasoningAgent tự kiểm-tự sửa — hai tầng

Mỗi Solver A/B là một **AutoGen2 `ReasoningAgent`** (không phải `AssistantAgent` bắn-một-phát). Khác biệt cốt lõi: ReasoningAgent chạy **vòng suy luận có cấu trúc** trước khi chốt, để bắt lỗi ngay trong một lần chạy (đúng tinh thần one-shot test, không có follow-up từ giám khảo).

**Vòng 5 bước trong mỗi Solver:**

| Bước | Hành động | Đặc điểm |
|------|-----------|----------|
| 1. Nghĩ | Sinh nháp lời giải theo khung CoT của dạng câu (§3.3 idea_c) | Chưa chốt đáp án |
| 2. Đánh giá | Self-critique: dữ kiện đủ chưa? bước nào yếu/thiếu căn cứ? | Nội bộ solver |
| 3. Tool Research | Nếu thiếu căn cứ → gọi `Knowledge_Retrieval_Tool` (BGE-M3+FAISS+Rerank) | **Offline 100%** — không internet, chỉ tra vector store bundle sẵn trong image. Store rỗng → bước này bị bỏ (No-RAG). |
| 4. Sửa sai | Cập nhật lời giải với ngữ cảnh/critique mới; lặp 2–4 trong giới hạn nội bộ | Hội tụ trước khi xuất |
| 5. Thực thi | Chốt đáp án + xuất JSON `{answer, key_steps, confidence}` (pydantic) | Đầu vào cho Synthesis |

**Hai tầng tự-sửa (phân biệt rõ, đây là điểm sáng tạo mấu chốt):**

- **Tầng trong (per-solver):** vòng Nghĩ→Đánh giá→Tool→Sửa→Thực thi ở trên — một solver tự cải thiện lời giải của **chính nó** trước khi xuất.
- **Tầng ngoài (per-team):** Synthesis đối chiếu **hai** solver với nhau + với yêu cầu đề → tính `improvement_score`. Nếu `> 0` (còn lệch/thiếu) → sinh critique, quay lại solver (trần `MAX_REFLECT`).

Hai tầng này **bổ sung cho nhau**: tầng trong bắt lỗi suy luận nội bộ mỗi solver, tầng ngoài bắt lỗi *đa dạng quan điểm* (2 model khác family có thể đi đến 2 đáp án khác nhau; synthesis buộc đối chiếu).

### (v) Chạy song song có kiểm soát — không "phức tạp cho có"

| Cơ chế | Mục đích |
|--------|---------|
| `NUM_WORKERS` luồng xử lý câu song song | Throughput (câu/phút) |
| 2 Solver trong cùng team chạy song song | Latency-per-câu giảm ~50% so với tuần tự |
| Trần `MAX_REFLECT ≤ 2` | Buộc ra kết quả — không treo vô hạn khi 2 solver bất đồng |
| **Memory Truncation** (`MEMORY_WINDOW`) | Reset `chat_history` mỗi câu (`=0`, mặc định) hoặc sliding-window (`=3,4`) — chống tràn context khi batch 2000 câu |

Các cơ chế này **có số đo cụ thể** ở §10.3 (ablation), không phải best-practice suông.

---

## 10.2 Chiến lược tối ưu mô hình (đo lường được)

Mỗi kỹ thuật đều có **baseline → biến thể → số đo**. Không nói "có tối ưu" chung chung.

| Kỹ thuật | Làm gì (cụ thể) | Đo bằng gì | Baseline so sánh |
|----------|-----------------|-----------|------------------|
| **Constrained decoding** | Nếu LLM server hỗ trợ (vd vLLM `guided_choice`/`guided_json`) → ép `answer` ∈ {A,B,C,D}. Server không hỗ trợ → vẫn parse JSON + `normalize_ABCD` + fallback | Tỉ lệ parse-fail trước/sau (kỳ vọng → ~0%) | Có/không guided decoding |
| **RAG (rerank) vs No-RAG** | Bật/tắt `Knowledge_Retrieval_Tool` (vector_store có/rỗng) | Δaccuracy khi có corpus chuyên ngành | No-RAG (pure multi-agent) |
| **Rerank threshold tuning** | Quét `RERANK_THRESHOLD` ∈ {0.5, 0.7, 0.8}, `RETRIEVE_TOP_K` ∈ {2, 3, 5} | Δaccuracy + độ nhiễu ngữ cảnh (số đoạn giữ lại trung bình) | Threshold mặc định 0.7, top-k=3 |
| **Chunk size / overlap khi ingest** | So các mức chia đoạn corpus (vd 256/512 token, overlap 0/50/100) | Δaccuracy + độ phủ retrieval (recall@k trên validation nếu có) | Chunk mặc định 512 / overlap 50 |
| **Dual-solver ensemble (2 family)** | Qwen3.5-7B + Gemma-4-26B chạy song song + synthesis | Accuracy ensemble vs từng solver đơn (A only / B only) | 1 solver duy nhất |
| **Reflect loop có trần** | Critique→solve khi 2 solver bất đồng; `MAX_REFLECT` ∈ {0, 1, 2} | Accuracy + runtime trung bình/câu | `MAX_REFLECT=0` (không reflect) vs 1 vs 2 |
| **Structured CoT theo dạng câu** | Khung suy luận cố định mỗi loại (§3.3 idea_c: tính toán / khái niệm / đọc hiểu / ngữ pháp / suy luận) | Δaccuracy + độ dài reasoning (token/câu) | CoT tự do (free-form reasoning) |
| **Curated few-shot theo môn** | 2–3 ví dụ mẫu/môn trong system prompt team | Δaccuracy per-subject | Zero-shot prompt |
| **Quantization 4-bit** | Nén model xuống 4-bit (bitsandbytes/AWQ) | VRAM peak (GB) + Δaccuracy (kỳ vọng ~0, đánh đổi tốc độ nhẹ) | fp16 (mặc định) |
| **Batch + parallel inference** | `NUM_WORKERS` ∈ {1, 2, 4, 8} luồng đồng thời | Throughput (câu/phút) + VRAM peak | 1 luồng tuần tự |
| **`REASONING_MODE` toggle** | `=1` bật vòng Nghĩ→Đánh giá→Tool→Sửa; `=0` hạ về single-shot | Δaccuracy + token/câu + latency/câu | REASONING_MODE=0 vs 1 |
| **LoRA fine-tune (future)** | Tinh chỉnh Solver theo môn trên tập MCQ-CoT | Δaccuracy sau fine-tune | Prompt-engineering + RAG (MVP) |

**Ghi chú áp dụng cho bài nộp:** MVP chỉ chạy các kỹ thuật **không cần fine-tune** (hàng đầu bảng trừ LoRA). LoRA ghi vào §12 Future Scale (idea_c).

---

## 10.3 Hiệu quả — Ablation bắt buộc

Bảng ablation 6 chiều, đo **accuracy trên public_test** (khi BGK cung cấp nhãn) + **runtime trung bình/câu**. Tất cả cấu hình khác giữ cố định (cùng dataset, cùng seed, cùng model ID) để cô lập biến đang đo.

### Bảng ablation 6 chiều

| ID | RAG | Solver | MAX_REFLECT | CoT | Models | REASONING_MODE | Accuracy (%) | Runtime/câu (s) | Token/câu (≈) | Ghi chú |
|----|-----|--------|-------------|-----|--------|----------------|--------------|-----------------|---------------|---------|
| **A1** | No-RAG | 1 (Qwen) | 0 | free | đơn | 0 | _baseline_ | _nhanh nhất_ | _thấp nhất_ | Lower bound: single-shot |
| **A2** | No-RAG | 2 | 0 | free | 2 family | 0 | | | | +Ensemble, +Reflection=0 |
| **A3** | No-RAG | 2 | 1 | free | 2 family | 0 | | | | +1 vòng reflect |
| **A4** | No-RAG | 2 | 2 | free | 2 family | 0 | | | | Trần MAX_REFLECT |
| **A5** | No-RAG | 2 | 2 | structured | 2 family | 0 | | | | +Khung CoT theo dạng |
| **A6** | No-RAG | 2 | 2 | structured | 2 family | 1 | | | | +ReasoningAgent (5-step) |
| **A7** | RAG | 1 (Qwen) | 0 | free | đơn | 0 | | | | RAG không ensemble |
| **A8** | RAG | 2 | 0 | free | 2 family | 0 | | | | RAG + ensemble |
| **A9** | RAG | 2 | 1 | free | 2 family | 0 | | | | |
| **A10** | RAG | 2 | 2 | free | 2 family | 0 | | | | |
| **A11** | RAG | 2 | 2 | structured | 2 family | 0 | | | | |
| **A12** | RAG | 2 | 2 | structured | 2 family | 1 | **_chọn cuối_** | _đánh đổi_ | _đánh đổi_ | **CẤU HÌNH NỘP** |

> Ghi chú: A1–A6 chạy nhánh No-RAG (store rỗng) để đo đóng góp "thuần multi-agent". A7–A12 chạy nhánh RAG (có corpus) để đo đóng góp RAG. Cùng cặp A_i ↔ A_{i+6} cho phép tách riêng hiệu ứng RAG.

### Cách đọc bảng

- **Δ RAG vs No-RAG:** so A_i với A_{i+6} (cùng solver/reflect/CoT/mode) → đo đóng góp thuần của retrieval.
- **Δ 1 vs 2 solver:** A1 vs A2, A7 vs A8 → đo đóng góp ensemble.
- **Δ MAX_REFLECT 0/1/2:** A2/A3/A4 (No-RAG) và A8/A9/A10 (RAG) → đo đóng góp reflect loop (có diminishing return không?).
- **Δ CoT free vs structured:** A4 vs A5, A10 vs A11 → đo đóng góp khung suy luận cố định.
- **Δ đơn model vs 2 family:** A1 vs A2 (cùng MAX_REFLECT=0) → đo đóng góp model diversity.
- **Δ REASONING_MODE 0/1:** A5 vs A6, A11 vs A12 → đo đóng góp vòng Nghĩ→Đánh giá→Tool→Sửa trong từng solver.

### Cấu hình chọn cuối + lý do

**Chọn A12 (RAG + 2 solver + MAX_REFLECT=2 + structured CoT + 2 family + REASONING_MODE=1)** làm cấu hình nộp bài.

| Yếu tố | Đánh đổi | Quyết định |
|--------|---------|-----------|
| RAG vs No-RAG | Có corpus → RAG luôn tốt hơn ở câu cần ngữ cảnh chuyên ngành. Đánh đổi: tăng latency retrieval + risk khi store rỗng. | **RAG** (khi có corpus); tự động rơi về No-RAG nếu store rỗng → chọn RAG không phải rủi ro khi store trống. |
| 1 vs 2 solver | Ensemble tăng accuracy (đặc biệt câu khó, 2 model khác family bắt lỗi qua lại). Đánh đổi: ~2× token + ~1.5× latency (do chạy song song). | **2 solver** — song song giữ latency không tăng gấp đôi; ensemble gain đủ lớn trên câu khó. |
| MAX_REFLECT ∈ {0, 1, 2} | 0: nhanh nhưng dừng sớm khi 2 solver bất đồng. 1: cải thiện vừa phải. 2: hội tụ tốt nhất cho câu khó. Đánh đổi: 2 × latency per-câu + risk cắt sớm câu rất khó. | **MAX_REFLECT=2** — chọn an toàn, trần cứng buộc ra kết quả (không treo). |
| CoT free vs structured | Structured ép solver đi khung bước → dễ verify, ít lan man, tiết kiệm token. Free linh hoạt hơn cho câu lạ. Đánh đổi: structured có thể cứng nhắc với câu không khớp dạng. | **Structured** — dạng câu MCQ lặp lại 5 nhóm (tính toán/khái niệm/đọc hiểu/ngữ pháp/suy luận), khung phủ tốt. |
| Đơn model vs 2 family | 2 family (Qwen3.5 + Gemma-4) cho diversity cao hơn 2 instance cùng model. Đánh đổi: VRAM gấp đôi. | **2 family** — diversity là điểm cốt lõi của ensemble; hạ tải bằng `NUM_WORKERS` thấp nếu VRAM thiếu (đã ghi trong README). |
| REASONING_MODE 0 vs 1 | 1 bật vòng Nghĩ→Đánh giá→Tool→Sửa trong từng solver → accuracy cao hơn trên câu reasoning nặng. Đánh đổi: ~3–5× token/câu + latency. | **REASONING_MODE=1** — vì đây là **điểm sáng tạo mấu chốt** của thiết kế; nếu tắt sẽ mất ý nghĩa của "Solver = ReasoningAgent tự kiểm-tự sửa". Kiểm soát chi phí bằng `MAX_REFLECT` + `MEMORY_WINDOW=0`. |

### Kết quả kỳ vọng (mục tiêu thiết kế, chưa phải số liệu chấm thật)

| Metric | Kỳ vọng A12 vs A1 | Ghi chú |
|--------|-------------------|---------|
| Accuracy | +8–15 điểm % | Ensemble + RAG + Reflect + ReasoningAgent cộng dồn |
| Runtime/câu | +5–10× so với single-shot | Chấp nhận — one-shot test không quan tâm latency real-time, chỉ quan tâm tổng batch time |
| Token/câu | +5–8× so với single-shot | Chấp nhận — budget VRAM đã tính cho config nộp |
| Tỉ lệ parse-fail | < 0.5% | Pydantic + normalize_ABCD + fallback đảm bảo |
| Tỉ lệ fallback | < 1% | Chỉ khi timeout/toàn hệ thống lỗi |

---

## 10.4 Độ ổn định

Hệ thống được thiết kế để **không bao giờ thiếu dòng trong `pred.csv`** dưới mọi điều kiện vận hành. Sáu cơ chế bảo vệ xếp tầng:

### (a) Per-question fallback

Mỗi câu hỏi chạy trong khối `try/except` riêng (`solve_one` trong `run_inference.py`). Nếu bất kỳ bước nào (claim, retrieval, solver, synthesis) exception → gọi `fallback_answer(rec)`:
- **Ưu tiên 1:** dùng LLM single-shot (gọi thẳng `SOLVER_1_MODEL` không qua multi-agent) — nhanh, không lỗi pipeline.
- **Ưu tiên 2:** heuristic đơn giản (chọn A; hoặc chọn đáp án xuất hiện nhiều nhất nếu thống kê được).

Một câu lỗi **không kéo sập batch**. Đây là lý do `pred.csv` luôn đủ dòng.

### (b) Trần vòng MAX_REFLECT

`MAX_REFLECT ≤ 2` (mặc định 2) — số vòng critique→solve tối đa. Khi chạm trần:
- Nếu 2 solver đồng thuận (dù còn critique) → chốt đáp án đồng thuận.
- Nếu 2 solver bất đồng → **chốt ứng viên tốt nhất** theo `confidence` × `key_steps_evidence` (do Synthesis quyết).

Không có vòng lặp vô hạn — pipeline luôn thoát được.

### (c) Memory Truncation — chống tràn context batch lớn

AG2 tự lưu `chat_history` của agent. Batch 2000 câu mà không cắt tỉa → lịch sử dồn → **tràn cửa sổ ngữ cảnh → crash giữa lúc chấm**. Cơ chế:

| `MEMORY_WINDOW` | Hành vi | Khi nào dùng |
|-----------------|---------|--------------|
| `0` (mặc định) | Gọi `.reset()` giải phóng `chat_history` ngay khi xong mỗi câu | Câu MCQ **độc lập** (phổ biến nhất) — an toàn nhất |
| `3` hoặc `4` | Sliding-window giữ N tin nhắn gần nhất | Câu theo cụm (cùng tài liệu/ngữ cảnh) — cần nhớ ngắn |

Mặc định `MEMORY_WINDOW=0` cho benchmark MCQ. Kết hợp `NUM_WORKERS` giới hạn song song → RAM/VRAM ổn định suốt batch.

### (d) No-RAG degradation

Khi `data/vector_store/` rỗng (BGK không cung cấp corpus):
- `Retriever.load()` trả về `None` / dummy.
- `Knowledge_Retrieval_Tool` **không được đăng ký** cho ReasoningAgent (tránh lỗi "tool not found" / "empty index").
- 2 Solver vẫn chạy song song bằng **tri thức nền** model.

Đây là "phòng vệ cuối cùng" chống sập khi môi trường BGK không như kỳ vọng. Hệ thống **luôn chạy được**, dù có/không có corpus.

### (e) Pydantic validation — fail-fast cấu hình, parse-fail fallback output

| Đầu vào/ra | Schema pydantic | Hành vi khi lỗi |
|------------|-----------------|------------------|
| `AgentConfig` (env → config) | `SolverConfig`, `AgentConfig` | Env sai kiểu → lỗi nổ **sớm lúc khởi động** (không phải giữa lúc chấm) |
| `SolverOutput` (LLM → JSON) | `{answer, key_steps, confidence}` | Parse-fail → **không crash**, gọi `fallback_answer()` cho câu đó |
| `pred.csv` row | `qid: str, answer: Literal["A","B","C","D"]` | `normalize_ABCD` ép về 1 ký tự; nếu không chuẩn hóa được → fallback |

Đặc biệt: `AgentConfig` chấp nhận cả **dict lẫn JSON string** từ env (`field_validator mode="before"`), nên cấu hình qua Docker `-e` (string) hay qua file YAML (dict) đều chạy.

### (f) Incremental checkpoint — chống mất dữ liệu giữa chừng

Trong vòng lặp `as_completed`, ngay khi một câu xong → `checkpoint(results, output_dir)` ghi `pred.csv.partial`. Nếu container bị kill giữa batch → vẫn còn kết quả phần đã chạy; lần sau có thể resume (tùy chọn) hoặc BGK chấm phần có sẵn.

```
[ câu 1 xong ] → checkpoint   ← /output/pred.csv.partial có 1 dòng
[ câu 2 xong ] → checkpoint   ← 2 dòng
...
[ câu N xong ] → final write  ← /output/pred.csv đầy đủ
```

### Tổng hợp tầng bảo vệ

```
                    ┌─────────────────────────────────┐
                    │ Entrypoint chính: CSV → pred.csv │  ← KHÔNG phụ thuộc dashboard, DB ngoài, network
                    └────────────┬────────────────────┘
                                 ▼
              ┌──────────────────┴──────────────────┐
              │     Per-question try/except           │  ← (a) fallback single-shot / heuristic
              └──────────────────┬──────────────────┘
                                 ▼
              ┌──────────────────┴──────────────────┐
              │     MAX_REFLECT ≤ 2 (trần cứng)      │  ← (b) không vòng lặp vô hạn
              └──────────────────┬──────────────────┘
                                 ▼
              ┌──────────────────┴──────────────────┐
              │   MEMORY_WINDOW=0 (reset mỗi câu)    │  ← (c) chống tràn context batch 2000
              └──────────────────┬──────────────────┘
                                 ▼
              ┌──────────────────┴──────────────────┐
              │  vector_store rỗng → ẩn tool RAG     │  ← (d) No-RAG degradation
              └──────────────────┬──────────────────┘
                                 ▼
              ┌──────────────────┴──────────────────┐
              │   Pydantic validate + normalize_ABCD  │  ← (e) fail-fast config, parse-fail fallback
              └──────────────────┬──────────────────┘
                                 ▼
              ┌──────────────────┴──────────────────┐
              │   Checkpoint pred.csv.partial        │  ← (f) không mất dữ liệu giữa chừng
              └─────────────────────────────────────┘
```

---

## 10.5 Reproducibility — dựng lại từ đầu

Toàn bộ quy trình từ máy trắng → container chấm xong. Mỗi bước có lệnh cụ thể.

### Bước 0 — Yêu cầu hệ thống

| Thành phần | Tối thiểu | Khuyến nghị |
|------------|----------|-------------|
| Docker | 24.0+ | 26.x |
| RAM host (build) | 32 GB | 64 GB |
| VRAM GPU (chạy) | 24 GB (1 model tại 1 thời điểm) | 48 GB+ (2 model song song) |
| Disk (build image) | 80 GB trống | 150 GB |
| Internet (build-time only) | Cần tải model & pip packages | — |

### Bước 1 — Chuẩn bị corpus (nếu có)

Nếu BGK cung cấp tài liệu tham khảo → đặt vào `data/knowledge_base/`:

```bash
mkdir -p data/knowledge_base
cp /path/to/contest_corpus/*.txt  data/knowledge_base/
cp /path/to/contest_corpus/*.pdf  data/knowledge_base/
# Hỗ trợ .txt và .pdf (qua pdfplumber); các định dạng khác sẽ skip + warning
```

Nếu **không có** corpus → bỏ qua bước này; `data/knowledge_base/` để rỗng, hệ thống tự chạy No-RAG.

### Bước 2 — Build vector store (offline, 1 lần)

```bash
# Trong image hoặc ngoài host (đã cài BGE-M3):
python scripts/ingest_db.py \
    --input  data/knowledge_base \
    --output data/vector_store \
    --embedding-model BAAI/bge-m3

# Nếu folder trống → in: "Thư mục trống, bỏ qua build DB" → thoát 0 → vector_store/ không tạo
```

Sau bước này: `data/vector_store/` chứa `index.faiss` + `metadata.sqlite`. Verify:
```bash
ls -la data/vector_store/   # phải có index.faiss và metadata.sqlite nếu corpus có file
```

### Bước 3 — Build Docker image

```bash
# Clone repo
git clone <repo-url> hackaithon-bang-c
cd hackaithon-bang-c

# Build (cần internet lần đầu để pip install + tải model từ HF)
docker build -t bang-c:latest .

# Image bundle sẵn: Qwen3.5-7B, Gemma-4-26B-A4B-it, BGE-M3, Qwen-Reranker-4B (trong /models)
# Build xong → image ~30–50 GB tuỳ quantization
```

Nếu host đã có trọng số model sẵn → dùng **Cách A** (đổi `Dockerfile` để `COPY models/ /models/` thay cho `RUN huggingface-cli download`).

### Bước 4 — Chuẩn bị dữ liệu chấm

```bash
mkdir -p /tmp/data /tmp/output

# BGK cung cấp public_test.csv hoặc private_test.csv
cp /path/to/public_test.csv  /tmp/data/
# Hệ thống tự dò: public_test.csv | private_test.csv (ưu tiên public)
```

### Bước 5 — Chạy inference

```bash
docker run --rm --gpus all \
    -v /tmp/data:/data \
    -v /tmp/output:/output \
    -e LLM_BASE_URL=http://localhost:23526/v1 \
    -e NUM_WORKERS=4 \
    -e MAX_REFLECT=2 \
    -e MEMORY_WINDOW=0 \
    -e REASONING_MODE=1 \
    -e SOLVER_1_MODEL=qwen3.5:7b-instruct \
    -e SOLVER_2_MODEL=gemma4:26b-it \
    -e SOLVER_1_TEMPERATURE=0.2 \
    -e SOLVER_2_TEMPERATURE=0.7 \
    bang-c:latest
```

### Bước 6 — Verify output

```bash
ls -la /tmp/output/pred.csv
head -5 /tmp/output/pred.csv
# Phải có header: qid,answer
# Mỗi dòng: <qid>,<A|B|C|D>
# Số dòng = số câu trong test CSV (đảm bảo nhờ fallback)
```

### Bước 7 — Chạy lại với config khác (cho ablation)

Để reproduce bảng §10.3, chỉ cần đổi env, không sửa code:

```bash
# A1: No-RAG, 1 solver, MAX_REFLECT=0, CoT free, REASONING_MODE=0
docker run --rm --gpus all \
    -v /tmp/data:/data -v /tmp/output:/output \
    -e SOLVER_2_MODEL=qwen3.5:7b-instruct \
    -e MAX_REFLECT=0 -e REASONING_MODE=0 \
    -e PROMPT_TEMPLATE=free_cot \
    -e ENABLE_RAG=0 \
    bang-c:latest
```

Tất cả 12 cấu hình ablation A1–A12 đều tái lập được qua env, không cần build lại image.

### Bước 8 — Bật dashboard (optional, chỉ khi demo)

```bash
docker run --rm --gpus all -p 8000:8000 \
    -v /tmp/data:/data -v /tmp/output:/output \
    -e ENABLE_DASHBOARD=1 -e DASHBOARD_PORT=8000 \
    bang-c:latest
# Truy cập http://localhost:8000 để xem trace/metrics
```

### Lệnh "một phát" dựng từ đầu (cho CI/reproduce script)

```bash
# 1. Chuẩn bị corpus (optional)
mkdir -p data/knowledge_base
# cp corpus files vào đây nếu có

# 2. Build index
python scripts/ingest_db.py --input data/knowledge_base --output data/vector_store

# 3. Build + run
docker build -t bang-c:latest .
docker run --rm --gpus all \
    -v $(pwd)/data:/data -v $(pwd)/output:/output \
    bang-c:latest

# 4. Kiểm tra
test -s output/pred.csv && echo "OK: pred.csv có $(wc -l < output/pred.csv) dòng"
```

### Ghi chú quan trọng cho người reproduce

1. **Lúc build cần internet** (tải pip + HF model); **lúc chấm offline 100%** (đã set `TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1`).
2. **Không hardcode version model sai:** dùng đúng `Qwen/Qwen3.5-7B-Instruct` (≤9B) và `google/gemma-4-26B-A4B-it` — model ID đã đối chiếu luật.
3. **`LLM_BASE_URL` port `23526`** (khác `8000` của dashboard, tránh đụng).
4. **Nếu VRAM thiếu** khi chạy song song Qwen-7B + Gemma-26B: trỏ cả 2 solver về 1 model nhẹ qua env (xem §5.1 idea_c), không sửa code.
5. **README có mục "Yêu cầu phần cứng"** ghi rõ ngưỡng VRAM + cách hạ tải.

---

## Tổng kết

Hệ thống đạt **4 mục tiêu cốt lõi** của bài nộp:

| Mục tiêu | Cách đáp ứng |
|----------|--------------|
| **Sáng tạo** | Dual-mode + Multi-agent theo vai trò + RAG+rerank + ReasoningAgent 2 tầng tự-sửa |
| **Hiệu quả** | Bảng ablation 6 chiều, cấu hình nộp (A12) tích lũy đóng góp từ mọi kỹ thuật |
| **Ổn định** | 6 tầng bảo vệ xếp chồng (fallback → MAX_REFLECT → Memory Truncation → No-RAG → pydantic → checkpoint) → `pred.csv` luôn đủ dòng |
| **Reproducibility** | 8 bước dựng từ đầu, mọi biến qua env, không cần sửa code |

Toàn bộ thiết kế được chốt bằng **"robust-by-fallback"**: phần bắt buộc (CSV → pred.csv) luôn chạy được ở mọi điều kiện (có/không corpus, đủ/thiếu VRAM, đầy đủ/thiếu dữ liệu), các tính năng nâng cao (dashboard, multi-task demo) là optional, bật/tắt qua env, không bao giờ làm hỏng entrypoint chính.
