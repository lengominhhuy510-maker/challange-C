"""
Chain-of-Thought templates per question type (§3.3 of idea_c.md).

Provides question-type constants and a `COT_TEMPLATES` dict mapping each
question type to a mandatory structured reasoning framework, plus
`build_solver_prompt()` which assembles the full prompt sent to a
ReasoningAgent solver.
"""

from __future__ import annotations

from typing import Optional


# Question type identifiers (string constants).
# These are the values the Claim Agent produces in `ClaimOutput.qtype`.
MULTIPLE_CHOICE = "multiple_choice"
DEFINITION = "definition"
CALCULATION = "calculation"
REASONING = "reasoning"
READING_COMPREHENSION = "reading_comprehension"
GENERAL = "general"


# CoT framework per question type (§3.3 of idea_c.md).
# Each value is the mandatory step-by-step reasoning scaffold the solver
# must follow before locking in an answer.
COT_TEMPLATES: dict[str, str] = {
    CALCULATION: (
        "1. Liệt kê các dữ kiện đã cho và xác định đại lượng cần tìm.\n"
        "2. Chọn công thức / định luật phù hợp với dạng bài.\n"
        "3. Thế số vào công thức, tính toán từng bước một cách rõ ràng.\n"
        "4. Kiểm tra đơn vị đo và ước lượng độ lớn của kết quả (sanity check).\n"
        "5. So sánh kết quả với các đáp án A/B/C/D và chốt đáp án khớp nhất."
    ),
    DEFINITION: (
        "1. Xác định khái niệm cốt lõi mà câu hỏi đang nhắc tới.\n"
        "2. Đối chiếu từng đáp án với định nghĩa "
        "(ưu tiên từ ngữ cảnh truy hồi nếu có).\n"
        "3. Loại trừ các đáp án sai lệch so với định nghĩa.\n"
        "4. Chốt đáp án đúng nhất theo định nghĩa."
    ),
    READING_COMPREHENSION: (
        "1. Tóm ý chính của đoạn văn / ngữ liệu được cung cấp.\n"
        "2. Xác định điều mà câu hỏi yêu cầu (chủ đề, thông tin, suy luận).\n"
        "3. Tìm bằng chứng trong văn bản hỗ trợ / bác bỏ từng đáp án.\n"
        "4. Map bằng chứng sang đáp án đúng và chốt."
    ),
    MULTIPLE_CHOICE: (
        "1. Xác định điểm ngữ pháp / từ vựng / nghĩa cần kiểm tra trong câu.\n"
        "2. Thử từng đáp án vào ngữ cảnh câu để xem cái nào phù hợp.\n"
        "3. Loại các đáp án vi phạm quy tắc ngữ pháp hoặc nghĩa không khớp.\n"
        "4. Chốt đáp án đúng."
    ),
    REASONING: (
        "1. Phân rã câu hỏi thành các sub-claim (tiểu yêu cầu) rõ ràng.\n"
        "2. Giải từng sub-claim dựa trên ngữ cảnh truy hồi hoặc tri thức nền.\n"
        "3. Tổng hợp kết quả các sub-claim lại với nhau.\n"
        "4. Chốt đáp án cuối cùng dựa trên phân tích tổng thể."
    ),
    GENERAL: (
        "1. Đọc kỹ câu hỏi và các đáp án (nếu có).\n"
        "2. Xác định yêu cầu cốt lõi của câu hỏi.\n"
        "3. Suy luận từng bước dựa trên ngữ cảnh truy hồi / tri thức nền.\n"
        "4. Loại trừ các đáp án không thỏa mãn yêu cầu.\n"
        "5. Chốt đáp án."
    ),
}


def build_solver_prompt(
    question: str,
    options: Optional[dict],
    subject: str,
    context_block: str,
    qtype: str,
) -> str:
    """Assemble the full prompt sent to a ReasoningAgent solver (§3.3 + §0.5.3).

    Args:
        question: The MCQ question text.
        options: Dict mapping label -> option text (e.g. {"A": "...", "B": "..."}).
                 `None` means the choices are embedded in the question text
                 (Schema 3); solver must self-extract A/B/C/D.
        subject: Subject tag from the Claim Agent (e.g. "toán", "lý", "văn", "anh",
                 "others"). Injected into the SYSTEM line as the solver's role.
        context_block: Pre-formatted RAG context block. Empty string for No-RAG;
                       otherwise typically "NGỮ CẢNH THAM KHẢO:\n<Top 2–3 đoạn>".
        qtype: Question type identifier (ClaimOutput.qtype). Must be one of the
               constants above; unknown values fall back to `GENERAL`.

    Returns:
        Full prompt string combining SYSTEM role, optional context, USER
        question+options, the mandatory CoT framework, and the JSON output
        spec (`{"answer", "key_steps", "confidence"}`).
    """
    template = COT_TEMPLATES.get(qtype, COT_TEMPLATES[GENERAL])

    if options:
        order = {"A": 0, "B": 1, "C": 2, "D": 3}
        ordered_labels = sorted(options.keys(), key=lambda k: order.get(k, 100))
        options_lines = [f"{label}. {options[label]}" for label in ordered_labels]
        options_block = "\n".join(options_lines)
        options_note = ""
    else:
        options_block = ""
        options_note = (
            "(Các lựa chọn A/B/C/D nằm trong đề, "
            "hãy tự xác định nhãn từ nội dung câu hỏi.)"
        )

    parts: list[str] = [
        f"[SYSTEM] Bạn là chuyên gia môn {subject}. "
        "Trả lời câu trắc nghiệm sau theo khung CoT bắt buộc bên dưới.",
    ]
    if context_block:
        parts.append(context_block)
    parts.extend([
        "",
        "[USER]",
        f"Câu hỏi: {question}",
    ])
    if options_block:
        parts.append(options_block)
    if options_note:
        parts.append(options_note)
    parts.extend([
        "",
        "KHUNG SUY LUẬN BẮT BUỘC:",
        template,
        "",
        "YÊU CẦU: Suy luận theo khung, rồi CHỈ trả về JSON:",
        '{"answer": "<A|B|C|D>", "key_steps": ["..."], "confidence": <0..1>}',
    ])

    return "\n".join(parts)
