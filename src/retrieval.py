"""Knowledge_Retrieval_Tool — BGE-M3 + FAISS + Qwen-Rerank (§6.0–§6.1).

Two-stage retrieval:
  1. Embed query via BGE-M3 (sentence-transformers) → float16 vector.
  2. FAISS Top-k search over vector index (subject filter applied post-search via store).
  3. Rerank candidates with Qwen-Rerank (transformers); keep passages with score
     above `cfg.rerank_threshold`, capped at 3.

If `{vector_db_path}/index.faiss` does not exist, `Retriever.load` returns None
to signal No-RAG mode (§6.0: "Khi vector_store rỗng → Tool bị ẩn").
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, List, Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import AgentConfig
from src.knowledge_store import KnowledgeStore

logger = logging.getLogger(__name__)

MAX_RERANK_RESULTS = 3


class Retriever:
    """Two-stage retriever (BGE-M3 + FAISS Top-k → Qwen-Rerank Top-2/3).

    Parameters
    ----------
    index : faiss.Index
        FAISS index over embedding vectors.
    store : KnowledgeStore
        SQLite-backed metadata store providing per-subject filtering and
        content lookup by embedding_id.
    embedding_model : sentence_transformers.SentenceTransformer
        BGE-M3 encoder for the query.
    reranker_model : transformers.PreTrainedModel
        Qwen-Rerank sequence-classification head.
    cfg : AgentConfig
        Runtime configuration (retrieves `retrieve_top_k`, `rerank_threshold`).
    """

    def __init__(
        self,
        index: faiss.Index,
        store: KnowledgeStore,
        embedding_model: SentenceTransformer,
        reranker_model: Any,
        cfg: AgentConfig,
    ) -> None:
        self.index = index
        self.store = store
        self.embedding_model = embedding_model
        self.reranker_model = reranker_model
        self.cfg = cfg
        # Lazily-loaded tokenizer for the reranker (kept on instance to avoid
        # re-loading on every query).
        self._tokenizer: Optional[Any] = None

    # ------------------------------------------------------------------ search

    def search(self, query: str, subject: str) -> List[str]:
        """Retrieve up to 3 clean context passages for the query.

        Returns an empty list when nothing passes the rerank threshold or when
        the store is empty — never raises to callers (the agent must always
        be able to fall back to base-model knowledge).
        """
        try:
            return self._search_unsafe(query, subject)
        except Exception:
            logger.exception("Retriever.search failed; returning []")
            return []

    def _search_unsafe(self, query: str, subject: str) -> List[str]:
        if not query or not query.strip():
            return []

        # 1. Embed query → float16.
        query_vec = self._embed_query(query)

        # 2. Subject filter: candidate embedding_ids for this subject.
        subject_ids = self.store.get_by_subject(subject)
        subject_id_set = set(subject_ids) if subject_ids else None

        # 3. FAISS Top-k. We fetch more than `retrieve_top_k` only when no
        #    subject filter applies (we over-fetch slightly to keep the pool
        #    useful when many candidates are filtered out post-search).
        top_k = self.cfg.retrieve_top_k
        k_search = top_k if subject_id_set is None else min(
            self.index.ntotal, max(top_k * 4, top_k)
        )
        if k_search <= 0 or self.index.ntotal == 0:
            return []
        distances, indices = self.index.search(query_vec, k_search)

        # 4. Collect candidate blocks via the store, applying subject filter
        #    post-search if a subject was provided.
        candidate_ids: List[int] = []
        for idx in indices[0].tolist():
            if idx < 0:
                continue
            if subject_id_set is not None and idx not in subject_id_set:
                continue
            candidate_ids.append(int(idx))
            if len(candidate_ids) >= top_k:
                break

        if not candidate_ids:
            return []

        blocks = self.store.get_by_embedding_ids(candidate_ids)
        if not blocks:
            return []

        # Preserve FAISS ranking order while deduplicating.
        seen: set[int] = set()
        ordered_blocks: List[dict] = []
        for cid in candidate_ids:
            for b in blocks:
                if b["embedding_id"] == cid and cid not in seen:
                    seen.add(cid)
                    ordered_blocks.append(b)
                    break

        # 5. Rerank with Qwen-Rerank; keep passages above threshold, cap at 3.
        return self._rerank(query, ordered_blocks)

    # -------------------------------------------------------------- embeddings

    def _embed_query(self, query: str) -> np.ndarray:
        vec = self.embedding_model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        vec = vec.astype(np.float16)
        # FAISS expects (n, d) float32 for IndexFlatIP/L2 — cast back at search.
        return vec

    # ---------------------------------------------------------------- reranker

    def _get_tokenizer(self):
        if self._tokenizer is None:
            # Tokenizer lives next to the reranker weights; reuse whatever
            # attribute the loaded model exposes.
            base = getattr(self.reranker_model, "name_or_path", None) or getattr(
                self.reranker_model, "config", None
            )
            name = base if isinstance(base, str) else "Qwen/Qwen3-Reranker-4B"
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(
                    name, trust_remote_code=True
                )
            except Exception:
                # Fall back to the model's own tokenizer if present.
                self._tokenizer = getattr(self.reranker_model, "tokenizer", None)
        return self._tokenizer

    def _rerank(self, query: str, blocks: List[dict]) -> List[str]:
        """Score (query, passage) pairs; keep score > threshold; cap at 3."""
        if not blocks:
            return []

        pairs: List[tuple[str, str]] = [(query, b["content"]) for b in blocks]
        try:
            tokenizer = self._get_tokenizer()
            import torch

            with torch.no_grad():
                if tokenizer is not None:
                    inputs = tokenizer(
                        [p[0] for p in pairs],
                        [p[1] for p in pairs],
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    )
                    device = getattr(
                        self.reranker_model, "device", None
                    ) or next(self.reranker_model.parameters()).device
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    outputs = self.reranker_model(**inputs)
                    # Sequence classification: single logit per pair → sigmoid.
                    logits = outputs.logits.squeeze(-1)
                    scores = torch.sigmoid(logits).cpu().tolist()
                else:
                    # No tokenizer available — accept all candidates in FAISS order.
                    scores = [1.0] * len(blocks)
        except Exception:
            logger.exception("Reranker failed; returning top FAISS hits unranked")
            scores = [1.0] * len(blocks)

        threshold = self.cfg.rerank_threshold
        scored = sorted(
            zip(blocks, scores), key=lambda x: x[1], reverse=True
        )
        kept: List[str] = []
        for block, score in scored:
            if score < threshold:
                continue
            kept.append(block["content"])
            if len(kept) >= MAX_RERANK_RESULTS:
                break

        return kept

    # -------------------------------------------------------------- as_tool()

    def as_tool(self) -> Callable[[str, str], List[str]]:
        """Return a callable suitable for AG2 `register_function`.

        The returned function's signature and docstring are picked up by AG2 to
        produce the tool spec exposed to the LLM.
        """

        def Knowledge_Retrieval_Tool(query: str, subject: str) -> List[str]:
            """Retrieve relevant passages from the knowledge base.

            Use this tool when you need factual or contextual grounding for a
            multiple-choice question. Returns 0–3 clean context passages;
            an empty list means the corpus has nothing relevant above the
            confidence threshold — in that case, fall back to your own
            knowledge to answer.

            Parameters
            ----------
            query : str
                The question or claim you want context for (typically the
                parsed `claim` from the Claim Agent).
            subject : str
                Subject tag used to scope retrieval (one of:
                toán|lý|hóa|văn|anh|others). Pass the exact tag; an unknown
                subject simply skips the subject filter.

            Returns
            -------
            list[str]
                Up to 3 clean context passages, ranked by rerank score. Empty
                list if nothing passes the threshold or the vector store is
                unavailable (No-RAG mode).
            """
            return self.search(query, subject)

        return Knowledge_Retrieval_Tool

    # ----------------------------------------------------------- load classmethod

    @classmethod
    def load(cls, vector_db_path: str, cfg: AgentConfig) -> Optional["Retriever"]:
        """Load the retriever bundle from disk.

        Returns None (No-RAG mode) when `{vector_db_path}/index.faiss` is
        missing. The caller is expected to handle the None case by hiding
        the retrieval tool from agents (§6.0).
        """
        index_path = Path(vector_db_path) / "index.faiss"
        db_path = Path(vector_db_path) / "knowledge.sqlite"

        if not index_path.exists():
            logger.info(
                "No-RAG mode: %s not found. Retrieval tool will be hidden.",
                index_path,
            )
            return None

        try:
            index = faiss.read_index(str(index_path))
        except Exception:
            logger.exception("Failed to read FAISS index at %s", index_path)
            return None

        if not db_path.exists():
            logger.warning(
                "FAISS index exists but knowledge.sqlite missing at %s; "
                "retrieval will return empty results.",
                db_path,
            )
            store = KnowledgeStore(str(db_path))
            store.create_tables()
        else:
            store = KnowledgeStore(str(db_path))

        try:
            embedding_model = SentenceTransformer(
                cfg.embedding_model if hasattr(cfg, "embedding_model") else "BAAI/bge-m3"
            )
        except Exception:
            logger.exception("Failed to load BGE-M3 embedding model")
            return None

        try:
            rerank_name = (
                cfg.reranker_model
                if hasattr(cfg, "reranker_model")
                else "Qwen/Qwen3-Reranker-4B"
            )
            reranker_model = AutoModelForSequenceClassification.from_pretrained(
                rerank_name, trust_remote_code=True
            )
            try:
                import torch

                if torch.cuda.is_available():
                    reranker_model = reranker_model.to("cuda")
            except Exception:
                pass
            reranker_model.eval()
        except Exception:
            logger.exception("Failed to load Qwen-Rerank model")
            return None

        logger.info(
            "Retriever loaded: %d vectors, top_k=%d, rerank_threshold=%.2f",
            index.ntotal,
            cfg.retrieve_top_k,
            cfg.rerank_threshold,
        )

        return cls(
            index=index,
            store=store,
            embedding_model=embedding_model,
            reranker_model=reranker_model,
            cfg=cfg,
        )
