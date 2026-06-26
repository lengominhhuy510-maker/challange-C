"""
Orchestrator — AG2 manager, reflect loop, memory truncation
(§3.1, §3.2, §3.5 của idea_c.md).

Bộ não điều phối **một câu hỏi** qua đúng một team theo vai trò:

  1. Nhận ``ClaimOutput`` từ Claim Agent → ``pick_team(claim.subject)``
     để chọn cấu hình team (5 môn + others).
  2. Chạy 2 solver ReasoningAgent **song song** (khác model/temperature).
  3. ``synthesize`` đối chiếu 2 đáp án với yêu cầu đề → ``improvement_score``:
     - ``0`` → đồng thuận & khớp đề → chốt ngay.
     - ``> 0`` → bổ sung ``critique`` vào context, lặp (trần ``max_reflect``).
  4. Hết trần → chốt ứng viên tốt nhất (solver có confidence cao hơn).
  5. ``reset_memory(window)`` cắt tỉa ``chat_history`` giữa các câu (§3.5)
     để chống tràn context khi batch lớn.

Ràng buộc cứng:
  - ``human_input_mode=NEVER`` đã set trong ``build_reasoning_agent``
    (xem ``src/agents/solver.py``).
  - ``retriever is None`` → No-RAG, KHÔNG đăng ký tool.
  - Không catch-all: lỗi hệ thống thật (OOM, lỗi code…) nổi ra cho
    ``run_inference.solve_one`` bọc lại bằng fallback.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from src.config import AgentConfig, ClaimOutput
from src.agents.solver import (
    build_reasoning_agent,
    run_two_solvers_parallel,
)
from src.agents.synthesis import synthesize, SynthesisResult
from src.agents.teams import TeamConfig, pick_team

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AG2 ``register_function`` discovery
# ---------------------------------------------------------------------------
# ReasoningAgent (AG2) vẫn là API experimental — vị trí của
# ``register_function`` thay đổi giữa các bản phát hành:
#   - Module-level: ``autogen.register_function(...)`` / ``ag2.register_function(...)``
#   - Instance method: ``agent.register_function(...)`` (kế thừa từ ConversableAgent)
# Ta probe module-level trước (mới hơn), fallback về instance method nếu
# cần. Không bịa tham số — bám theo docstring của bản đang cài.

def _probe_module_level_register_function() -> Any:
    """Tìm ``register_function`` ở top-level ``autogen`` / ``ag2``.

    Trả về hàm nếu tìm thấy, ngược lại ``None``. Không raise — caller
    sẽ fallback sang ``agent.register_function``.
    """
    for mod_path in ("autogen", "ag2"):
        try:
            mod = __import__(mod_path, fromlist=["register_function"])
        except ImportError:
            continue
        fn = getattr(mod, "register_function", None)
        if fn is not None and callable(fn):
            return fn
    return None


_MODULE_LEVEL_REGISTER_FUNCTION = _probe_module_level_register_function()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    """Điều phối một câu hỏi qua team phù hợp theo tag môn.

    Hai solver được dựng **một lần** khi khởi tạo và được tái sử dụng cho
    mọi câu mà ``Orchestrator`` xử lý. Tool retrieval (nếu có) được đăng
    ký ngay trong ``__init__`` cho cả 2 solver.
    """

    def __init__(self, cfg: AgentConfig, retriever: Optional[Any] = None) -> None:
        """Khởi tạo 2 ReasoningAgent và (tuỳ chọn) đăng ký retrieval tool.

        Args:
            cfg: Cấu hình tổng (model + temperature từng solver,
                ``max_reflect``, ...).
            retriever: Instance có method ``as_tool()`` (TASK-12) trả về
                callable mà AG2 có thể đăng ký làm tool. ``None`` → No-RAG,
                KHÔNG đăng ký tool (đỡ lỗi tìm index rỗng).
        """
        self.cfg = cfg
        self.retriever = retriever

        # Dựng 2 solver song song ngữ (khác model + temperature để có
        # diversity — xem §3.1).
        self.solver_a = build_reasoning_agent("solver_a", cfg.solver_1, cfg)
        self.solver_b = build_reasoning_agent("solver_b", cfg.solver_2, cfg)

        # Tool retrieval CHỈ đăng ký khi vector_store không rỗng (§6.0,
        # §0.5.1). No-RAG → bỏ; solver dùng tri thức nền trong "não".
        if self.retriever is not None:
            self._register_retrieval_tool(self.solver_a)
            self._register_retrieval_tool(self.solver_b)

    # ------------------------------------------------------------------
    # Tool registration
    # ------------------------------------------------------------------

    def _register_retrieval_tool(self, agent: Any) -> None:
        """Đăng ký ``retriever.as_tool()`` lên một solver.

        Thử module-level ``register_function`` trước; nếu không có hoặc
        bị TypeError (chữ ký khác) → fallback sang
        ``agent.register_function(...)``. Cả hai nhánh đều log rõ — không
        nuốt lỗi im lặng.
        """
        if self.retriever is None or not hasattr(self.retriever, "as_tool"):
            logger.warning(
                "Orchestrator: retriever thiếu as_tool() — bỏ qua đăng ký tool"
            )
            return

        tool_fn = self.retriever.as_tool()
        tool_name = "Knowledge_Retrieval_Tool"
        tool_description = (
            getattr(tool_fn, "__doc__", None)
            or (
                "Knowledge retrieval tool: truy hồi đoạn ngữ cảnh từ "
                "knowledge base (BGE-M3 + FAISS + Qwen-Rerank). "
                "Input: query (str), subject (str). Output: list[str] "
                "các đoạn ngữ cảnh liên quan; rỗng nếu không tìm được."
            )
        )

        # Path 1: module-level register_function (AG2 mới hơn)
        if _MODULE_LEVEL_REGISTER_FUNCTION is not None:
            try:
                _MODULE_LEVEL_REGISTER_FUNCTION(
                    tool_fn,
                    caller=agent,
                    executor=agent,
                    name=tool_name,
                    description=tool_description,
                )
                logger.info(
                    "Orchestrator: đã đăng ký %s trên agent %s (module-level)",
                    tool_name, getattr(agent, "name", "<unnamed>"),
                )
                return
            except (TypeError, ValueError, AttributeError) as exc:
                logger.debug(
                    "Orchestrator: module-level register_function lỗi (%s); "
                    "thử agent.register_function",
                    exc,
                )

        # Path 2: instance method (kế thừa từ ConversableAgent)
        register_method = getattr(agent, "register_function", None)
        if callable(register_method):
            try:
                register_method(
                    tool_fn,
                    caller=agent,
                    executor=agent,
                    name=tool_name,
                    description=tool_description,
                )
                logger.info(
                    "Orchestrator: đã đăng ký %s trên agent %s (instance method)",
                    tool_name, getattr(agent, "name", "<unnamed>"),
                )
                return
            except (TypeError, ValueError, AttributeError) as exc:
                logger.warning(
                    "Orchestrator: agent.register_function lỗi (%s) — "
                    "retrieval tool KHÔNG được đăng ký",
                    exc,
                )
                return

        logger.warning(
            "Orchestrator: không tìm thấy API register_function — "
            "retrieval tool KHÔNG được đăng ký"
        )

    # ------------------------------------------------------------------
    # Solve — luồng chính cho một câu hỏi
    # ------------------------------------------------------------------

    def solve(
        self,
        claim: ClaimOutput,
        context: list[str],
        options: Optional[dict],
    ) -> str:
        """Chạy pipeline 2-solver + synthesis/reflect cho một câu.

        Args:
            claim: Output của Claim Agent (subject tag chọn team).
            context: Các đoạn ngữ cảnh RAG (rỗng → No-RAG).
            options: Dict ``{A: ..., B: ..., C: ..., D: ...}`` hoặc
                ``None`` nếu Schema 3 (solver tự bóc tách A/B/C/D).

        Returns:
            Đáp án cuối cùng, một trong ``{A, B, C, D}``.

        Luồng (§3.2):
          - Chọn team theo ``claim.subject``.
          - Áp ``system_prompt_suffix`` của team vào prompt (tiêm vào đầu
            context block để solver thấy ngay phần hướng dẫn môn-cụ-thể).
          - Vòng ``max_reflect + 1`` lần:
              * Chạy 2 solver song song → 2 ``SolverOutput``.
              * ``synthesize`` → ``verdict`` (``answer``, ``improvement_score``,
                ``critique``).
              * ``improvement_score == 0`` → chốt.
              * ``> 0`` → context = context + [critique], lặp.
          - Hết trần → chốt solver có confidence cao hơn.
        """
        team_cfg: TeamConfig = pick_team(claim.subject)

        # Áp suffix môn-cụ-thể vào prompt: tiêm vào đầu context list.
        # ``build_solver_prompt`` sẽ nối vào khối NGỮ CẢNH THAM KHẢO,
        # đặt suffix ở vị trí đầu → solver đọc hướng dẫn môn ngay khi mở
        # prompt. Rỗng / None → giữ nguyên context.
        working_context: list[str]
        if team_cfg.system_prompt_suffix:
            working_context = [team_cfg.system_prompt_suffix] + list(context)
        else:
            working_context = list(context)

        a = None
        b = None
        verdict: Optional[SynthesisResult] = None

        # Vòng phản hồi: tối đa ``max_reflect + 1`` lần chạy solver.
        # Phép +1 vì lần cuối KHÔNG phản hồi thêm (loop kết thúc), chỉ
        # để chốt ứng viên tốt nhất.
        for attempt in range(self.cfg.max_reflect + 1):
            a, b = run_two_solvers_parallel(
                self.solver_a, self.solver_b, claim, working_context, options,
            )
            verdict = synthesize(a, b, claim, self.cfg.solver_1)
            verdict.rounds_used = attempt

            if verdict.improvement_score == 0:
                logger.debug(
                    "Orchestrator.solve: đồng thuận tại attempt=%d → answer=%s",
                    attempt, verdict.answer,
                )
                return verdict.answer

            # > 0: bổ sung critique vào context, chạy lại solver.
            if verdict.critique:
                working_context = working_context + [verdict.critique]
            logger.debug(
                "Orchestrator.solve: attempt=%d improvement_score=%.2f — phản hồi",
                attempt, verdict.improvement_score,
            )

        # Hết trần MAX_REFLECT — chốt ứng viên tốt nhất trong 2 solver
        # của lần chạy cuối. Tránh để câu lủng lẳng không có đáp án.
        logger.info(
            "Orchestrator.solve: đã hết max_reflect=%d — chốt ứng viên tốt nhất "
            "(a=%s@%.2f, b=%s@%.2f)",
            self.cfg.max_reflect,
            getattr(a, "answer", "?"), getattr(a, "confidence", 0.0),
            getattr(b, "answer", "?"), getattr(b, "confidence", 0.0),
        )
        if a is None or b is None:
            # Về lý thì không thể (loop chạy >= 1 lần vì max_reflect >= 0);
            # giữ phòng hờ thay vì để AttributeError nổi giữa batch.
            return "A"
        return a.answer if a.confidence >= b.confidence else b.answer

    # ------------------------------------------------------------------
    # Memory truncation (§3.5)
    # ------------------------------------------------------------------

    def reset_memory(self, window: int) -> None:
        """Cắt tỉa ``chat_history`` giữa các câu (§3.5).

        Args:
            window:
              - ``0`` (mặc định cho MCQ độc lập) → ``.reset()`` trên cả
                2 agent → xoá toàn bộ chat_history → triệt tiêu rủi ro
                tràn context khi batch lớn.
              - ``N > 0`` → sliding window: giữ N tin nhắn gần nhất cho
                MỖI counterpart trong ``agent.chat_messages`` (đủ nhớ
                ngữ cảnh cụm ngắn, tự vứt tin cũ hơn).

        Gọi từ ``run_inference.solve_one`` sau khi xử lý xong một câu.
        """
        for agent in (self.solver_a, self.solver_b):
            self._reset_one(agent, window)

    @staticmethod
    def _reset_one(agent: Any, window: int) -> None:
        """Áp reset / sliding-window cho một agent."""
        if window == 0:
            # Ưu tiên ``agent.reset()`` — đường chuẩn của AG2
            # (ConversableAgent.reset()). Fallback thủ công nếu bản
            # cũ không có / raise.
            reset_method = getattr(agent, "reset", None)
            if callable(reset_method):
                try:
                    reset_method()
                    return
                except (TypeError, AttributeError) as exc:
                    logger.debug(
                        "Orchestrator.reset_memory: agent.reset() lỗi (%s) — "
                        "fallback về chat_messages.clear()",
                        exc,
                    )
            # Fallback thủ công: clear dict chat_messages.
            chat_messages = getattr(agent, "chat_messages", None)
            if isinstance(chat_messages, dict):
                chat_messages.clear()
            return

        # Sliding window: giữ N cuối. ``agent.chat_messages`` là dict
        # ``{counterpart_name: [msg, msg, ...]}``.
        chat_messages = getattr(agent, "chat_messages", None)
        if not isinstance(chat_messages, dict):
            return
        for counterpart, messages in list(chat_messages.items()):
            if not isinstance(messages, list):
                continue
            if len(messages) > window:
                chat_messages[counterpart] = messages[-window:]
