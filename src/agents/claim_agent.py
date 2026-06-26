from __future__ import annotations

import json
import logging
from typing import Optional

from openai import OpenAI, OpenAIError

from src.config import ClaimOutput, SolverConfig


logger = logging.getLogger(__name__)


_SYSTEM_PROMPT = (
    "Bạn là một agent chuyên BÓC TÁCH yêu cầu và PHÂN LOẠI câu hỏi trắc nghiệm.\n"
    "Nhiệm vụ DUY NHẤT của bạn:\n"
    "  1. Trích xuất yêu cầu chính (claim) của câu hỏi.\n"
    "  2. Phân loại MÔN: một trong {toán, lý, hóa, văn, anh, others}.\n"
    "  3. Phân loại DẠNG câu: một trong "
    "{multiple_choice, definition, calculation, reasoning, reading, general}.\n"
    "  4. Liệt kê các RÀNG BUỘC quan trọng (nếu có) dưới dạng mảng chuỗi.\n"
    "  5. Ước lượng độ TIN CẬY của phân loại (0.0 = không chắc, 1.0 = rất chắc).\n"
    "\n"
    "TUYỆT ĐỐI KHÔNG tự trả lời câu hỏi. "
    "Chỉ trả về JSON theo schema yêu cầu, không giải thích thêm."
)


def _build_user_prompt(question: str, options: Optional[dict]) -> str:
    parts = [f"Câu hỏi: {question}"]
    if options:
        opt_lines = ["Các lựa chọn:"]
        for key in sorted(options.keys()):
            opt_lines.append(f"  {key}. {options[key]}")
        parts.append("\n".join(opt_lines))
    parts.append(
        "\nHãy trả về ĐÚNG một JSON object với các trường sau (không kèm markdown, "
        "không kèm giải thích):\n"
        "{\n"
        '  "claim": "<yêu cầu chính của câu hỏi, viết gọn bằng tiếng Việt>",\n'
        '  "subject": "toán|lý|hóa|văn|anh|others",\n'
        '  "qtype": "multiple_choice|definition|calculation|reasoning|reading|general",\n'
        '  "constraints": ["<ràng buộc 1>", "<ràng buộc 2>", ...],\n'
        '  "confidence": <số thực từ 0.0 đến 1.0>\n'
        "}"
    )
    return "\n\n".join(parts)


def _fallback(question: str) -> ClaimOutput:
    return ClaimOutput(
        claim=question,
        subject="others",
        qtype="multiple_choice",
        confidence=0.0,
    )


def claim_agent(
    question: str,
    options: Optional[dict],
    cfg: SolverConfig,
) -> ClaimOutput:
    """Bóc tách yêu cầu + phân loại môn + dạng câu.

    Claim Agent CHỈ phân loại — TUYỆT ĐỐI không tự trả lời câu hỏi.
    Dùng OpenAI SDK thuần (không ReasoningAgent) để gọn và deterministic.
    """
    client = OpenAI(base_url=cfg.base_url, api_key="not-needed")

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(question, options)},
    ]

    try:
        response = client.chat.completions.create(
            model=cfg.model,
            messages=messages,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
    except OpenAIError as e:
        logger.warning("claim_agent: OpenAI call failed (%s) — falling back", e)
        return _fallback(question)

    raw = (response.choices[0].message.content or "").strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        logger.warning("claim_agent: JSON decode failed (%s) — falling back. raw=%r", e, raw[:200])
        return _fallback(question)

    try:
        return ClaimOutput(
            claim=str(data.get("claim", question)),
            subject=str(data.get("subject", "others")),
            qtype=str(data.get("qtype", "multiple_choice")),
            constraints=list(data.get("constraints") or []),
            confidence=float(data.get("confidence", 0.0)),
        )
    except (ValueError, TypeError) as e:
        logger.warning("claim_agent: pydantic parse failed (%s) — falling back", e)
        return _fallback(question)