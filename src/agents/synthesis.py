"""
Synthesis / Verifier agent — đối chiếu 2 solver với nhau VÀ với yêu cầu đề
(§3.1–§3.2 của idea_c.md).

Một lượt gọi OpenAI SDK thuần (không ReasoningAgent) để so hai SolverOutput
với claim. Trả về ``improvement_score``: 0 = đồng thuận & khớp đề, >0 = còn
lệch / thiếu → orchestrator sẽ chạy thêm vòng reflect (trần MAX_REFLECT).

Parse-fail (JSONDecodeError / shape sai) → fallback: chọn solver có
confidence cao hơn, ``improvement_score = 0``. Không catch-all exceptions.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from openai import OpenAI, OpenAIError

from src.config import ClaimOutput, SolverConfig, SolverOutput

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class SynthesisResult:
    answer: str                # A/B/C/D cuối cùng
    improvement_score: float   # 0 = đồng thuận & khớp đề; >0 = cần reflect
    critique: str              # hướng dẫn cải thiện (rỗng nếu score=0)
    rounds_used: int = 0       # số vòng reflect đã dùng (orchestrator set)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "Bạn là một Verifier trong hệ thống multi-agent giải trắc nghiệm.\n"
    "Nhiệm vụ DUY NHẤT: so sánh HAI đáp án từ 2 solver độc lập VỚI yêu cầu đề "
    "bài, rồi đưa ra phán đoán cuối cùng.\n"
    "\n"
    "QUY TẮC CHẤM ĐIỂM:\n"
    "  - Hai solver ĐỒNG THUẬN cùng một đáp án VÀ đáp án đó khớp yêu cầu đề → "
    "improvement_score = 0, critique = \"\".\n"
    "  - Hai solver LỆCH nhau HOẶC đáp án không khớp yêu cầu đề → "
    "improvement_score > 0 (gợi ý: ~1.0 = lệch hoàn toàn, ~0.5 = lệch một phần), "
    "critique = hướng dẫn cải thiện NGẮN GỌN (1–2 câu).\n"
    "\n"
    "QUY TẮC CHỌN ĐÁP ÁN:\n"
    "  - answer CHỈ được là một trong {A, B, C, D}.\n"
    "  - Nếu không chắc, ưu tiên solver có confidence cao hơn.\n"
    "\n"
    "CHỈ trả về JSON theo schema yêu cầu. Không giải thích thêm, không markdown."
)


def _build_user_prompt(
    solver_a: SolverOutput,
    solver_b: SolverOutput,
    claim: ClaimOutput,
) -> str:
    constraints = ", ".join(claim.constraints) if claim.constraints else "(không)"
    return (
        f"YÊU CẦU ĐỀ BÀI (claim): {claim.claim}\n"
        f"Môn: {claim.subject} | Dạng: {claim.qtype}\n"
        f"Ràng buộc: {constraints}\n"
        "\n"
        "SOLVER A:\n"
        f"  answer: {solver_a.answer}\n"
        f"  confidence: {solver_a.confidence}\n"
        f"  key_steps: {solver_a.key_steps}\n"
        "\n"
        "SOLVER B:\n"
        f"  answer: {solver_b.answer}\n"
        f"  confidence: {solver_b.confidence}\n"
        f"  key_steps: {solver_b.key_steps}\n"
        "\n"
        "Hãy đối chiếu 2 đáp án trên với yêu cầu đề bài, rồi trả về ĐÚNG một JSON "
        "object (không kèm markdown, không kèm giải thích):\n"
        "{\n"
        '  "answer": "<A|B|C|D>",\n'
        '  "improvement_score": <số thực; 0.0 = đồng thuận & khớp>, \n'
        '  "critique": "<hướng dẫn cải thiện ngắn gọn; rỗng nếu score=0>"\n'
        "}"
    )


# ---------------------------------------------------------------------------
# Fallback (parse-fail → chọn solver có confidence cao hơn)
# ---------------------------------------------------------------------------

def _fallback(solver_a: SolverOutput, solver_b: SolverOutput) -> SynthesisResult:
    if solver_a.confidence >= solver_b.confidence:
        chosen = solver_a
    else:
        chosen = solver_b
    logger.warning(
        "synthesize: fallback to higher-confidence solver "
        "(a=%s@%.2f, b=%s@%.2f) → chosen=%s",
        solver_a.answer, solver_a.confidence,
        solver_b.answer, solver_b.confidence,
        chosen.answer,
    )
    return SynthesisResult(
        answer=chosen.answer,
        improvement_score=0.0,
        critique="",
    )


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def _parse_synthesis_json(raw: str) -> SynthesisResult:
    """Parse LLM JSON reply → ``SynthesisResult``.

    Raises:
        json.JSONDecodeError: malformed JSON.
        ValueError: top-level not an object, or ``answer`` not in {A,B,C,D}.
    """
    candidate = raw.strip()
    fence = _FENCE_RE.search(candidate)
    if fence:
        candidate = fence.group(1)

    data = json.loads(candidate)

    if not isinstance(data, dict):
        raise ValueError(f"top-level JSON is not an object: {type(data).__name__}")

    answer = str(data.get("answer", "")).strip().upper()
    if answer not in {"A", "B", "C", "D"}:
        raise ValueError(f"answer={answer!r} not in {{A,B,C,D}}")

    score_raw = data.get("improvement_score", 0.0)
    try:
        score = float(score_raw)
    except (TypeError, ValueError):
        raise ValueError(f"improvement_score not coercible to float: {score_raw!r}")
    if score < 0.0:
        score = 0.0

    critique = str(data.get("critique", ""))

    return SynthesisResult(
        answer=answer,
        improvement_score=score,
        critique=critique,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def synthesize(
    solver_a: SolverOutput,
    solver_b: SolverOutput,
    claim: ClaimOutput,
    cfg: SolverConfig,
) -> SynthesisResult:
    """Đối chiếu 2 SolverOutput với yêu cầu đề (claim) → ``SynthesisResult``.

    Luồng:
        1. Gọi LLM qua OpenAI SDK (1 lượt, temperature=0 — deterministic).
        2. Parse JSON → ``SynthesisResult``.
        3. Nếu OpenAI lỗi hoặc parse fail → fallback chọn solver có
           confidence cao hơn, ``improvement_score = 0``.

    Không dùng ``except Exception`` để nặng tay nuốt lỗi hệ thống thật
    (OOM, lỗi code…) — chỉ bắt các ngoại lệ cụ thể: ``OpenAIError`` cho
    lỗi mạng/API, ``json.JSONDecodeError`` + ``ValueError`` cho parse.
    """
    client = OpenAI(base_url=cfg.base_url, api_key="not-needed")

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": _build_user_prompt(solver_a, solver_b, claim)},
    ]

    try:
        response = client.chat.completions.create(
            model=cfg.model,
            messages=messages,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
    except OpenAIError as exc:
        logger.warning(
            "synthesize: OpenAI call failed (%s) — fallback to higher-confidence solver",
            exc,
        )
        return _fallback(solver_a, solver_b)

    choice = response.choices[0] if response.choices else None
    raw = (choice.message.content or "").strip() if choice and choice.message else ""

    if not raw:
        logger.warning("synthesize: empty LLM reply — fallback")
        return _fallback(solver_a, solver_b)

    try:
        return _parse_synthesis_json(raw)
    except json.JSONDecodeError as exc:
        logger.warning(
            "synthesize: JSON parse failed (%s) — fallback. raw=%r",
            exc, raw[:200],
        )
        return _fallback(solver_a, solver_b)
    except ValueError as exc:
        logger.warning(
            "synthesize: shape validation failed (%s) — fallback. raw=%r",
            exc, raw[:200],
        )
        return _fallback(solver_a, solver_b)