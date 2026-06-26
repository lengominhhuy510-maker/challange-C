"""Inference entrypoint: CSV → multi-agent pipeline → pred.csv.

The critical file (§7 of idea_c.md). MUST always produce a complete
``pred.csv`` — every record in the test set gets a row, even if the
multi-agent pipeline fails for some questions (fallback path).

Architecture (§3.2):
  1. ``load_test_csv`` normalizes 3 CSV schemas into ``{qid, question, options}``.
  2. For each record, ``solve_one`` runs:
     - ``claim_agent``: extract requirements + tag subject (no answering).
     - Retriever (BGE-M3+FAISS+Rerank) — ``None`` → No-RAG.
     - ``Orchestrator``: 2 ReasoningAgent solvers in parallel + synthesis
       with up to ``max_reflect`` critique loops.
  3. Per-question exception → ``fallback_answer`` (heuristic).
  4. ``ThreadPoolExecutor`` parallelizes over records; ``checkpoint``
     writes incremental partial results.
  5. ``write_pred_csv`` validates and writes the final ``pred.csv``.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Optional

from src.config import AgentConfig
from src.data_loader import load_test_csv, write_pred_csv, normalize_ABCD
from src.agents.claim_agent import claim_agent
from src.orchestrator import Orchestrator
from src.fallback import fallback_answer, checkpoint

logger = logging.getLogger(__name__)


def _try_load_retriever(vector_db_path: str, cfg: AgentConfig) -> Optional[Any]:
    """Lazy import của ``Retriever`` (§6.0).

    Import đặt trong hàm để nếu RAG chưa ready (chưa ingest, FAISS chưa
    cài, model embedding thiếu…) thì hệ **không crash** lúc khởi động —
    chỉ log warning và chạy No-RAG. Đường inference chính vẫn chạy
    được nhờ fallback tri thức nền của solver (§0.5.1, §2.3, §12.1).
    """
    try:
        from src.retrieval import Retriever  # type: ignore[import-not-found]
    except Exception as exc:
        logger.warning(
            "Retriever không import được (%s) — chạy No-RAG", exc,
        )
        return None
    try:
        return Retriever.load(vector_db_path, cfg)
    except Exception as exc:
        logger.warning(
            "Retriever.load(%r) lỗi (%s) — chạy No-RAG",
            vector_db_path, exc,
        )
        return None


def _search_context(retriever: Optional[Any], claim: Any) -> list[str]:
    """Gọi ``retriever.search`` nếu có; trả list rỗng nếu No-RAG.

    Bọc try/except để một câu retrieval fail không kéo sập cả batch —
    solver vẫn có thể dùng tri thức nền (§2.3 dual-mode).
    """
    if retriever is None:
        return []
    try:
        ctx = retriever.search(claim.claim, claim.subject)
    except Exception as exc:
        logger.warning("retriever.search lỗi (%s) — bỏ context câu này", exc)
        return []
    if ctx is None:
        return []
    return list(ctx)


def solve_one(rec: dict, cfg: AgentConfig, retriever: Optional[Any]) -> dict:
    """Xử lý một câu hỏi qua pipeline multi-agent (§7).

    Luồng (§3.2):
      1. Claim Agent bóc yêu cầu + phân loại môn (KHÔNG tự trả lời).
      2. ``retriever.search`` lấy ngữ cảnh (rỗng nếu No-RAG).
      3. ``Orchestrator.solve`` chạy 2 solver song song + synthesis,
         vòng critique tối đa ``max_reflect`` lần.
      4. Nếu bất kỳ bước nào lỗi → ``fallback_answer(rec)``.

    Mục tiêu sống còn: **không bao giờ thiếu dòng trong ``pred.csv``**
    (§0 TL;DR, §1, §10.4). Mọi nhánh lỗi đều trả về dict hợp lệ.
    """
    orch: Optional[Orchestrator] = None
    qid = rec.get("qid", "<unknown>")
    try:
        claim = claim_agent(rec["question"], rec.get("options"), cfg.solver_1)
        ctx = _search_context(retriever, claim)
        orch = Orchestrator(cfg, retriever=retriever)
        ans = orch.solve(claim, ctx, rec.get("options"))
    except Exception as e:
        logger.warning("solve_one fail qid=%s: %s", qid, e)
        ans = fallback_answer(rec)
    finally:
        if orch is not None:
            try:
                orch.reset_memory(cfg.memory_window)
            except Exception as e:
                logger.debug("reset_memory lỗi qid=%s: %s", qid, e)
    return {"qid": qid, "answer": normalize_ABCD(ans)}


def main(data_dir: str = "/data", output_dir: str = "/output") -> int:
    """Entrypoint: load → parallel solve → checkpoint → write pred.csv."""
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stdout,
    )

    records = load_test_csv(data_dir)
    if not records:
        logger.warning("Không có record nào trong %s — ghi pred.csv rỗng", data_dir)
        os.makedirs(output_dir, exist_ok=True)
        write_pred_csv([], output_dir)
        return 0

    cfg = AgentConfig.from_env()
    retriever = _try_load_retriever(cfg.vector_db_path, cfg)

    logger.info(
        "Bắt đầu inference: %d câu, num_workers=%d, max_reflect=%d, "
        "memory_window=%d, rag=%s",
        len(records), cfg.num_workers, cfg.max_reflect,
        cfg.memory_window, retriever is not None,
    )

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, cfg.num_workers)) as ex:
        futures = {
            ex.submit(solve_one, rec, cfg, retriever): rec["qid"]
            for rec in records
        }
        for fut in as_completed(futures):
            qid = futures[fut]
            try:
                result = fut.result()
            except Exception as exc:
                logger.warning("Worker raised qid=%s: %s — dùng fallback", qid, exc)
                rec = next((r for r in records if r.get("qid") == qid), None)
                if rec is None:
                    rec = {"qid": qid, "options": None}
                result = {"qid": qid, "answer": fallback_answer(rec)}
            results.append(result)
            try:
                checkpoint(results, output_dir)
            except Exception as exc:
                logger.debug("Checkpoint thất bại: %s", exc)

    # Đảm bảo đủ dòng: nếu ThreadPoolExecutor vì lý do nào đó làm rớt
    # record nào (không nên xảy ra), lấp bằng fallback trước khi ghi.
    seen_qids = {r.get("qid") for r in results}
    for rec in records:
        if rec["qid"] not in seen_qids:
            logger.warning("Thiếu kết quả qid=%s — bù fallback", rec["qid"])
            results.append({"qid": rec["qid"], "answer": fallback_answer(rec)})

    write_pred_csv(results, output_dir)
    logger.info("Hoàn tất: %d dòng pred.csv tại %s", len(results), output_dir)
    return 0


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Multi-agent MCQ inference")
    parser.add_argument("--data-dir", default="/data")
    parser.add_argument("--output-dir", default="/output")
    args = parser.parse_args()
    return main(args.data_dir, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(_cli())
