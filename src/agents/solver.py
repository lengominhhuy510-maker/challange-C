"""
Solver module — the creative core (§3.1 & §3.4 of idea_c.md).

Each solver runs an AG2 ``ReasoningAgent`` that performs a structured
"Think → Evaluate → Tool Research → Revise → Execute" loop before
locking in an answer. Two solvers run in parallel (different model +
temperature) and the synthesis module compares them.

When ``cfg.reasoning_mode == False``, the module degrades to a
single-shot call via the OpenAI SDK — fast dev iterations, no AG2
runtime, lower VRAM. Both paths share the same prompt assembly and
JSON parsing, so the rest of the pipeline is unchanged.
"""

from __future__ import annotations

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Optional

from openai import OpenAI, OpenAIError

from src.agents.cot_templates import build_solver_prompt
from src.config import (
    AgentConfig,
    ClaimOutput,
    SolverConfig,
    SolverOutput,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# AG2 / autogen package detection
# ---------------------------------------------------------------------------
# ReasoningAgent is experimental and has lived in multiple locations
# across AG2 versions. We probe a few known paths and use whatever
# is installed. UserProxyAgent is needed for the initiate_chat fallback
# path when generate_reply alone is not enough.

def _try_import_paths() -> tuple[Any, Any, list[type[BaseException]]]:
    """Probe ``autogen`` / ``ag2`` for ReasoningAgent and UserProxyAgent.

    Returns ``(ReasoningAgent, UserProxyAgent, ag2_exception_types)`` —
    either agent class may be ``None`` if the symbol is not available
    in the installed package. ``ag2_exception_types`` collects any
    AG2-specific exception base classes we can discover, so we can
    catch them *specifically* without falling back to ``except Exception``.
    Raises ``ImportError`` only when *no* candidate package is installed.
    """
    ra_targets = [
        ("autogen.agents.experimental", "ReasoningAgent"),
        ("autogen.agentchat.contrib.reasoning_agent", "ReasoningAgent"),
        ("ag2.agents.experimental", "ReasoningAgent"),
        ("ag2.agentchat.contrib.reasoning_agent", "ReasoningAgent"),
    ]
    up_targets = [
        ("autogen", "UserProxyAgent"),
        ("ag2", "UserProxyAgent"),
    ]
    exc_target_modules = [
        ("autogen", "AgentError"),
        ("autogen", "AutoGenError"),
        ("autogen.exception", "AgentError"),
        ("autogen.exception", "AutoGenError"),
        ("ag2", "AgentError"),
        ("ag2", "AutoGenError"),
        ("ag2.exception", "AgentError"),
        ("ag2.exception", "AutoGenError"),
    ]

    reasoning_cls: Any = None
    for mod_path, name in ra_targets:
        try:
            mod = __import__(mod_path, fromlist=[name])
        except ImportError:
            continue
        reasoning_cls = getattr(mod, name, None)
        if reasoning_cls is not None:
            break

    user_proxy_cls: Any = None
    for mod_path, name in up_targets:
        try:
            mod = __import__(mod_path, fromlist=[name])
        except ImportError:
            continue
        user_proxy_cls = getattr(mod, name, None)
        if user_proxy_cls is not None:
            break

    ag2_excs: list[type[BaseException]] = []
    for mod_path, name in exc_target_modules:
        try:
            mod = __import__(mod_path, fromlist=[name])
        except ImportError:
            continue
        exc_cls = getattr(mod, name, None)
        if isinstance(exc_cls, type) and issubclass(exc_cls, BaseException):
            ag2_excs.append(exc_cls)

    if reasoning_cls is None and user_proxy_cls is None and not ag2_excs:
        raise ImportError(
            "Neither autogen nor ag2 is importable. "
            "Install one of: pip install 'autogen>=0.9' or 'ag2'."
        )

    return reasoning_cls, user_proxy_cls, ag2_excs


try:
    ReasoningAgent, UserProxyAgent, AG2_EXC_TYPES = _try_import_paths()
    _HAS_REASONING_AGENT = ReasoningAgent is not None
    _HAS_USER_PROXY = UserProxyAgent is not None
except ImportError as exc:
    logger.warning("AG2/AG2 import failed: %s — single-shot only", exc)
    ReasoningAgent = None
    UserProxyAgent = None
    AG2_EXC_TYPES = []
    _HAS_REASONING_AGENT = False
    _HAS_USER_PROXY = False


# ---------------------------------------------------------------------------
# Prompt assembly helpers
# ---------------------------------------------------------------------------

def _normalize_context_block(context: list[str]) -> str:
    """Render retrieved passages as a single context block (empty if No-RAG)."""
    if not context:
        return ""
    return "NGỮ CẢNH THAM KHẢO:\n" + "\n\n---\n\n".join(context)


def _split_system_user(prompt: str) -> tuple[str, str]:
    """Split a prompt produced by ``build_solver_prompt`` into system+user.

    The prompt is formatted as::

        [SYSTEM] ...
        {context}

        [USER]
        Câu hỏi: ...

    When the markers are missing, the whole string is treated as the
    user message and the system prompt is empty.
    """
    if "[USER]" in prompt:
        sys_part, user_part = prompt.split("[USER]", 1)
        sys_part = sys_part.replace("[SYSTEM]", "", 1).strip()
        return sys_part, user_part.strip()
    return "", prompt.strip()


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

def _parse_solver_json(raw: str, claim: ClaimOutput) -> SolverOutput:
    """Parse the LLM's final reply into a ``SolverOutput``.

    Behaviour:
      * If the reply is strict JSON, parse it.
      * If it is JSON wrapped in markdown code fences, extract and parse.
      * On any parse failure, log a warning and return the spec-mandated
        fallback ``SolverOutput(answer="A", key_steps=[], confidence=0.0)``.
    """
    candidate = raw.strip()

    # Strip markdown code fences if present.
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", candidate, re.DOTALL)
    if fence:
        candidate = fence.group(1)

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        logger.warning(
            "run_solver: JSON parse failed for qtype=%s (%s) — raw=%r",
            claim.qtype, exc, raw[:200],
        )
        return SolverOutput(answer="A", key_steps=[], confidence=0.0)

    if not isinstance(data, dict):
        logger.warning(
            "run_solver: top-level JSON is not an object for qtype=%s — raw=%r",
            claim.qtype, raw[:200],
        )
        return SolverOutput(answer="A", key_steps=[], confidence=0.0)

    answer_raw = data.get("answer", "A")
    answer = str(answer_raw).strip().upper()
    if answer not in {"A", "B", "C", "D"}:
        # Spec: parse fail → fallback to A. Be permissive here: still
        # log a warning so the operator notices drift.
        logger.warning(
            "run_solver: answer=%r not in {A,B,C,D} for qtype=%s — using A",
            answer_raw, claim.qtype,
        )
        answer = "A"

    key_steps = data.get("key_steps") or []
    if not isinstance(key_steps, list):
        key_steps = [str(key_steps)]
    key_steps = [str(step) for step in key_steps]

    try:
        confidence = float(data.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    return SolverOutput(answer=answer, key_steps=key_steps, confidence=confidence)


# ---------------------------------------------------------------------------
# Single-shot solver (no ReasoningAgent, no AG2 runtime)
# ---------------------------------------------------------------------------

class _SingleShotSolver:
    """Lightweight solver that calls the LLM once via the OpenAI SDK.

    Exposes the minimal surface used by ``run_solver`` and
    ``run_two_solvers_parallel``: a ``generate_reply``-style method
    returning the raw LLM text. This lets the rest of the pipeline
    stay agnostic to whether reasoning is on or off.
    """

    def __init__(self, name: str, solver_cfg: SolverConfig) -> None:
        self.name = name
        self._solver_cfg = solver_cfg

    def solve(self, prompt: str) -> str:
        system_msg, user_msg = _split_system_user(prompt)
        messages: list[dict] = []
        if system_msg:
            messages.append({"role": "system", "content": system_msg})
        messages.append({"role": "user", "content": user_msg})

        client = OpenAI(
            base_url=self._solver_cfg.base_url,
            api_key="not-needed",
        )
        try:
            response = client.chat.completions.create(
                model=self._solver_cfg.model,
                messages=messages,
                temperature=self._solver_cfg.temperature,
                response_format={"type": "json_object"},
            )
        except OpenAIError as exc:
            logger.warning(
                "_SingleShotSolver[%s]: OpenAI call failed (%s)",
                self.name, exc,
            )
            return ""

        choice = response.choices[0] if response.choices else None
        if choice is None or choice.message is None:
            return ""
        return (choice.message.content or "").strip()


# ---------------------------------------------------------------------------
# Agent invocation helpers
# ---------------------------------------------------------------------------

def _extract_text(reply: Any) -> str:
    """Coerce a ReasoningAgent reply (str | dict | list) into a string."""
    if reply is None:
        return ""
    if isinstance(reply, str):
        return reply
    if isinstance(reply, dict):
        content = reply.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and "text" in item:
                    parts.append(str(item["text"]))
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        return str(content) if content is not None else ""
    if isinstance(reply, list):
        return "\n".join(_extract_text(item) for item in reply)
    return str(reply)


def _invoke_reasoning_agent(agent: Any, prompt: str) -> str:
    """Run a ReasoningAgent and return its final text reply.

    Tries ``generate_reply`` first (the simplest single-message form).
    If that path yields nothing usable, falls back to ``initiate_chat``
    via a freshly-spawned UserProxyAgent with ``human_input_mode="NEVER"``
    so the batch never blocks on human input.
    """
    # Path 1: generate_reply
    try:
        reply = agent.generate_reply(
            messages=[{"role": "user", "content": prompt}],
        )
        text = _extract_text(reply)
        if text:
            return text
    except (OpenAIError, *tuple(AG2_EXC_TYPES)) as exc:
        # First-attempt failed for a known reason — try initiate_chat.
        # We deliberately do NOT use ``except Exception`` here so an
        # unexpected error type still surfaces to the caller.
        logger.debug(
            "ReasoningAgent.generate_reply failed (%s); falling back to initiate_chat",
            exc,
        )

    # Path 2: initiate_chat via a UserProxy
    if not _HAS_USER_PROXY:
        raise RuntimeError(
            "ReasoningAgent.generate_reply returned empty and UserProxyAgent "
            "is not available to drive initiate_chat."
        )

    user_proxy = UserProxyAgent(
        name="_solver_user_proxy",
        human_input_mode="NEVER",
        code_execution_config=False,
        max_consecutive_auto_reply=1,
    )
    chat_result = user_proxy.initiate_chat(
        recipient=agent,
        message=prompt,
        summary_method="last_msg",
    )
    summary = getattr(chat_result, "summary", None)
    return _extract_text(summary)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def build_reasoning_agent(
    name: str,
    solver_cfg: SolverConfig,
    cfg: AgentConfig,
) -> Any:
    """Build a solver agent.

    Returns:
        * A real ``ReasoningAgent`` (AG2) when ``cfg.reasoning_mode`` is
          ``True`` and the package is installed.
        * A ``_SingleShotSolver`` wrapper when reasoning mode is off, or
          when AG2 is not importable (logged warning in the latter case).

    The two objects expose a uniform ``solve(prompt) -> str`` /
    ``generate_reply(...) -> str`` interface so the rest of the
    pipeline does not branch on mode.
    """
    if not cfg.reasoning_mode:
        logger.info(
            "build_reasoning_agent[%s]: reasoning_mode=False → single-shot wrapper",
            name,
        )
        return _SingleShotSolver(name=name, solver_cfg=solver_cfg)

    if not _HAS_REASONING_AGENT:
        logger.warning(
            "build_reasoning_agent[%s]: reasoning_mode=True but ReasoningAgent "
            "is unavailable — falling back to single-shot.",
            name,
        )
        return _SingleShotSolver(name=name, solver_cfg=solver_cfg)

    llm_config = cfg.llm_config_for(solver_cfg)
    reason_config: dict[str, Any] = {
        "method": cfg.reason_method,
        "max_depth": 3,  # safe default for MCQ; tune via env later
    }

    try:
        return ReasoningAgent(
            name=name,
            llm_config=llm_config,
            reason_config=reason_config,
            human_input_mode=cfg.human_input_mode,
        )
    except TypeError as exc:
        # Some AG2 versions accept kwargs slightly differently. Try the
        # documented minimum and let the error surface if even that
        # fails — we never want a silently broken signature.
        logger.warning(
            "build_reasoning_agent[%s]: primary constructor failed (%s) — "
            "retrying with minimal kwargs",
            name, exc,
        )
        return ReasoningAgent(
            name=name,
            llm_config=llm_config,
            reason_config=reason_config,
        )


def run_solver(
    agent: Any,
    claim: ClaimOutput,
    context: list[str],
    options: Optional[dict],
) -> SolverOutput:
    """Run a single solver and return its answer as ``SolverOutput``.

    Steps:
        1. Build the prompt via ``build_solver_prompt`` (CoT framework
           from §3.3, options block, RAG context if any).
        2. Invoke the agent (single-shot or ReasoningAgent).
        3. Parse the final reply as JSON → ``SolverOutput``.

    Error policy (per spec):
        * ``json.JSONDecodeError`` → log warning, return
          ``SolverOutput(answer="A", key_steps=[], confidence=0.0)``.
        * ``OpenAIError`` / AG2-specific errors → log warning, same
          fallback. We never ``except Exception`` to mask real bugs.
    """
    context_block = _normalize_context_block(context)
    prompt = build_solver_prompt(
        question=claim.claim,
        options=options,
        subject=claim.subject,
        context_block=context_block,
        qtype=claim.qtype,
    )

    # Invoke the agent, branching on its concrete type.
    try:
        if isinstance(agent, _SingleShotSolver):
            raw_text = agent.solve(prompt)
        elif _HAS_REASONING_AGENT and isinstance(agent, ReasoningAgent):
            raw_text = _invoke_reasoning_agent(agent, prompt)
        else:
            # Unknown agent type — try the duck-typed interface.
            if hasattr(agent, "solve"):
                raw_text = agent.solve(prompt)
            elif hasattr(agent, "generate_reply"):
                raw_text = _extract_text(
                    agent.generate_reply(messages=[{"role": "user", "content": prompt}])
                )
            else:
                logger.warning(
                    "run_solver: agent %r has no usable interface",
                    getattr(agent, "name", type(agent).__name__),
                )
                return SolverOutput(answer="A", key_steps=[], confidence=0.0)
    except json.JSONDecodeError as exc:
        logger.warning(
            "run_solver: JSONDecodeError while invoking agent (%s) — fallback",
            exc,
        )
        return SolverOutput(answer="A", key_steps=[], confidence=0.0)
    except OpenAIError as exc:
        logger.warning(
            "run_solver: OpenAIError while invoking agent (%s) — fallback",
            exc,
        )
        return SolverOutput(answer="A", key_steps=[], confidence=0.0)
    except tuple(AG2_EXC_TYPES) as exc:
        # AG2-specific errors caught by their own base classes (not a
        # blanket ``except Exception``). New AG2 versions may add types
        # not in our probe list — those will propagate so the operator
        # sees the real failure rather than a silent fallback.
        logger.warning(
            "run_solver: AG2 error while invoking agent (%s: %s) — fallback",
            type(exc).__name__, exc,
        )
        return SolverOutput(answer="A", key_steps=[], confidence=0.0)

    if not raw_text:
        logger.warning(
            "run_solver: empty reply for qtype=%s — fallback",
            claim.qtype,
        )
        return SolverOutput(answer="A", key_steps=[], confidence=0.0)

    return _parse_solver_json(raw_text, claim)


def run_two_solvers_parallel(
    agent_a: Any,
    agent_b: Any,
    claim: ClaimOutput,
    context: list[str],
    options: Optional[dict],
) -> tuple[SolverOutput, SolverOutput]:
    """Run two solvers in parallel via a 2-worker thread pool.

    The two agents should have been built with different
    ``solver_cfg`` (different model and/or temperature) to inject
    diversity into the ensemble. The pool is closed before return
    so the executor does not leak threads across questions.
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        future_a = executor.submit(run_solver, agent_a, claim, context, options)
        future_b = executor.submit(run_solver, agent_b, claim, context, options)
        output_a = future_a.result()
        output_b = future_b.result()
    return output_a, output_b
