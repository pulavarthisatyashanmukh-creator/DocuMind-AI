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


__all__ = [
    "CustomEvaluationRequest",
    "ProcessRequest",
    "QARequest",
    "RetrievalSearchRequest",
    "SettingsRequest",
]
