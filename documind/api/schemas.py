"""Request models for the DocuMind AI FastAPI interface."""

from pydantic import BaseModel, Field

from documind.chunking.base import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from documind.generation.extractive import DEFAULT_MIN_SIMILARITY
from documind.retrieval import DEFAULT_MMR_LAMBDA, DEFAULT_RETRIEVAL_METHOD


class ProcessRequest(BaseModel):
    """Process sample or uploaded documents and build indexes."""

    source: str = "sample"
    chunk_size: int = DEFAULT_CHUNK_SIZE
    overlap: int = DEFAULT_OVERLAP
    strategies: list[str] = Field(default_factory=list)
    process_all: bool = True


class SettingsRequest(BaseModel):
    """Runtime embedding and vector store settings."""

    backend: str | None = None
    store_backend: str | None = None


class CustomEvaluationRequest(BaseModel):
    """Evidence-labeled dataset JSON for the current documents."""

    dataset: dict | None = None
    file_name: str | None = None


class QARequest(BaseModel):
    """One question for the document chat."""

    question: str = ""
    strategy: str = ""
    top_k: int = 5
    answer_mode: str = "extractive"
    min_similarity: float = DEFAULT_MIN_SIMILARITY
    retrieval_method: str = DEFAULT_RETRIEVAL_METHOD
    mmr_lambda: float = DEFAULT_MMR_LAMBDA


class RetrievalSearchRequest(BaseModel):
    """One retrieval query. Returns ranked chunks without an answer."""

    query: str = ""
    strategy: str = ""
    top_k: int = 5
    retrieval_method: str = DEFAULT_RETRIEVAL_METHOD
    mmr_lambda: float = DEFAULT_MMR_LAMBDA


class AgentRequest(BaseModel):
    """One request for the single AI agent."""

    message: str = ""
    tool: str = "auto"
    strategy: str = ""
    top_k: int = 5
    retrieval_method: str = DEFAULT_RETRIEVAL_METHOD
    mmr_lambda: float = DEFAULT_MMR_LAMBDA
    source: str | None = None
    max_sentences: int = 5
    timezone: str | None = None


class AgentResponse(BaseModel):
    """Structured result from one AI agent request."""

    id: str | None = None
    timestamp: str = ""
    query: str
    tool: str
    tool_label: str
    arguments: dict = Field(default_factory=dict)
    answer_text: str
    tool_result: dict = Field(default_factory=dict)
    sources: list[dict] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    passages: list[dict] = Field(default_factory=list)
    agent_mode: str
    agent_mode_label: str
    selection_source: str
    selection_source_label: str
    selection_reason: str = ""
    selection_note: str = ""
    llm_model: str | None = None
    ollama_available: bool = False
    fallback_reason: str | None = None
    tool_seconds: float = 0.0
    total_seconds: float = 0.0
    message: str = ""


__all__ = [
    "AgentRequest",
    "AgentResponse",
    "CustomEvaluationRequest",
    "ProcessRequest",
    "QARequest",
    "RetrievalSearchRequest",
    "SettingsRequest",
]
