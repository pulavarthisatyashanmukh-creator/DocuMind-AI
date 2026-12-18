"""Question-answering workflow used by the CLI tests and the Streamlit app.

It combines the existing retrieval pipeline with the extractive or optional
generative answer mode. Indexes are reused; nothing is rebuilt per question.
"""

import time
from dataclasses import dataclass

from documind.generation.extractive import (
    DEFAULT_MIN_SIMILARITY,
    AnswerResult,
    extractive_answer,
    validate_min_similarity,
)
from documind.generation.rag import DEFAULT_MAX_CONTEXT_CHARS, generative_answer
from documind.pipeline import SearchResponse

ANSWER_MODES = ("extractive", "generative")
DEFAULT_TOP_K = 5


@dataclass
class QAResult:
    """One question-answering turn with retrieval and timing details."""

    question: str
    strategy: str
    response: SearchResponse
    answer: AnswerResult
    total_seconds: float
    answer_mode_requested: str
    top_k: int = DEFAULT_TOP_K

    @property
    def retrieval_seconds(self) -> float:
        return self.response.query_embedding_seconds + self.response.search_seconds

    def to_dict(self) -> dict:
        answer = self.answer.to_dict()
        answer["requested_mode"] = self.answer_mode_requested
        return {
            "question": self.question,
            "strategy": self.strategy,
            "strategy_label": self.response.strategy_label,
            "top_k": self.top_k,
            "answer_mode_requested": self.answer_mode_requested,
            "answer": answer,
            "total_seconds": round(self.total_seconds, 4),
            "retrieval_seconds": round(self.retrieval_seconds, 4),
            "embedding_backend": self.response.embedding_backend,
            "vector_store_backend": self.response.vector_store_backend,
            "passages": [
                {
                    "rank": result.rank,
                    "score": round(result.score, 4),
                    "citation": result.chunk.citation,
                    "source": result.chunk.source,
                    "page_number": result.chunk.page_number,
                    "chunk_id": result.chunk.chunk_id,
                    "start_char": result.chunk.start_char,
                    "end_char": result.chunk.end_char,
                    "text": result.chunk.text,
                }
                for result in self.response.results
            ],
        }


def ask_question(
    pipeline,
    question: str,
    strategy: str,
    top_k: int = DEFAULT_TOP_K,
    answer_mode: str = "extractive",
    ollama_client=None,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    max_sentences: int = 3,
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
) -> QAResult:
    """Retrieve chunks for a question and build an answer.

    Args:
        pipeline: RAGPipeline with an index for `strategy`.
        question: User question. Must be a non-empty string.
        strategy: Indexed chunking strategy name.
        top_k: Number of chunks to retrieve.
        answer_mode: "extractive" or "generative" (local Ollama optional).
        ollama_client: Optional client object with select_model/list/generate.
        min_similarity: Heuristic similarity threshold for insufficient evidence.

    Returns:
        QAResult with the retrieval response, answer and timings.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    mode = (answer_mode or "").lower().strip()
    if mode not in ANSWER_MODES:
        raise ValueError(
            f"Unknown answer mode '{answer_mode}'. Use 'extractive' or 'generative'."
        )
    validate_min_similarity(min_similarity)

    start = time.perf_counter()
    response = pipeline.search(question.strip(), strategy, top_k=top_k)
    if mode == "extractive":
        answer = extractive_answer(
            question.strip(),
            response.results,
            max_sentences=max_sentences,
            min_similarity=min_similarity,
        )
    else:
        answer = generative_answer(
            question.strip(),
            response.results,
            client=ollama_client,
            min_similarity=min_similarity,
            max_context_chars=max_context_chars,
            max_sentences=max_sentences,
        )
    total_seconds = time.perf_counter() - start
    return QAResult(
        question=question.strip(),
        strategy=strategy,
        response=response,
        answer=answer,
        total_seconds=total_seconds,
        answer_mode_requested=mode,
        top_k=top_k,
    )


__all__ = [
    "ANSWER_MODES",
    "DEFAULT_TOP_K",
    "QAResult",
    "ask_question",
]
