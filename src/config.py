from __future__ import annotations

from pydantic import BaseModel, field_validator
import json
import os
from typing import Optional


class SolverConfig(BaseModel):
    model: str
    temperature: float = 0.2
    base_url: Optional[str] = None


class AgentConfig(BaseModel):
    solver_1: SolverConfig
    solver_2: SolverConfig
    max_reflect: int = 2
    num_workers: int = 4
    memory_window: int = 0
    vector_db_path: str = "data/vector_store"
    knowledge_db_path: str = "data/knowledge_base"
    llm_base_url: str = "http://localhost:23526/v1"
    retrieve_top_k: int = 5
    rerank_threshold: float = 0.7
    reasoning_mode: bool = True
    reason_method: str = "beam_search"  # beam_search | mcts | lats
    human_input_mode: str = "NEVER"
    enable_dashboard: bool = False
    dashboard_port: int = 8000

    @field_validator("solver_1", "solver_2", mode="before")
    @classmethod
    def _accept_json_or_dict(cls, v):
        return json.loads(v) if isinstance(v, str) else v

    @classmethod
    def from_env(cls) -> AgentConfig:
        """Load config từ env vars. Lỗi nổ sớm khi khởi động."""
        base_url = os.getenv("LLM_BASE_URL", "http://localhost:23526/v1")
        # Solver 2 có thể chạy ở server/port khác (multi-model setup);
        # fallback về base_url để không vỡ config cũ.
        solver_2_base_url = os.getenv("SOLVER_2_BASE_URL", base_url)
        return cls(
            solver_1=SolverConfig(
                model=os.environ["SOLVER_1_MODEL"],
                temperature=float(os.getenv("SOLVER_1_TEMPERATURE", "0.2")),
                base_url=base_url,
            ),
            solver_2=SolverConfig(
                model=os.environ["SOLVER_2_MODEL"],
                temperature=float(os.getenv("SOLVER_2_TEMPERATURE", "0.7")),
                base_url=solver_2_base_url,
            ),
            max_reflect=int(os.getenv("MAX_REFLECT", "2")),
            num_workers=int(os.getenv("NUM_WORKERS", "4")),
            memory_window=int(os.getenv("MEMORY_WINDOW", "0")),
            vector_db_path=os.getenv("VECTOR_DB_PATH", "data/vector_store"),
            knowledge_db_path=os.getenv("KNOWLEDGE_DB_PATH", "data/knowledge_base"),
            llm_base_url=base_url,
            retrieve_top_k=int(os.getenv("RETRIEVE_TOP_K", "5")),
            rerank_threshold=float(os.getenv("RERANK_THRESHOLD", "0.7")),
            reasoning_mode=os.getenv("REASONING_MODE", "1") == "1",
            reason_method=os.getenv("REASON_METHOD", "beam_search"),
            human_input_mode=os.getenv("HUMAN_INPUT_MODE", "NEVER"),
            enable_dashboard=os.getenv("ENABLE_DASHBOARD", "0") == "1",
            dashboard_port=int(os.getenv("DASHBOARD_PORT", "8000")),
        )

    def llm_config_for(self, solver: SolverConfig) -> dict:
        """Trả AG2 llm_config trỏ endpoint OpenAI-compatible (§3.4)."""
        return {"config_list": [{
            "model": solver.model,
            "base_url": solver.base_url or self.llm_base_url,
            "api_key": "not-needed",
            "temperature": solver.temperature,
        }]}


class SolverOutput(BaseModel):
    answer: str       # sau khi normalize_ABCD
    key_steps: list[str] = []
    confidence: float = 0.0


class ClaimOutput(BaseModel):
    claim: str
    subject: str      # toán|lý|hóa|văn|anh|others
    qtype: str        # multiple_choice|definition|calculation|reasoning|reading|general
    constraints: list[str] = []
    confidence: float = 0.0
