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
from documind.retrieval import (
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RETRIEVAL_METHOD,
    validate_mmr_lambda,
    validate_retrieval_method,
)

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
    retrieval_method: str = DEFAULT_RETRIEVAL_METHOD
    mmr_lambda: float | None = None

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
            "retrieval_method": self.response.retrieval_method,
            "retrieval_method_label": self.response.retrieval_method_label,
            "score_label": self.response.score_label,
            "mmr_lambda": self.response.mmr_lambda,
            "embedding_backend": self.response.embedding_backend,
            "vector_store_backend": self.response.vector_store_backend,
            "passages": [
                {
                    "rank": result.rank,
                    "score": round(result.score, 4),
                    "score_label": self.response.score_label,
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
    retrieval_method: str = DEFAULT_RETRIEVAL_METHOD,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
) -> QAResult:
    """Retrieve chunks for a question and build an answer.

    Args:
        pipeline: RAGPipeline with an index for `strategy`.
        question: User question. Must be a non-empty string.
        strategy: Indexed chunking strategy name.
        top_k: Number of chunks to retrieve.
        answer_mode: "extractive" or "generative" (local Ollama optional).
        ollama_client: Optional client object with select_model/list/generate.
        min_similarity: Heuristic cosine threshold for insufficient evidence.
            It applies to semantic retrieval only. BM25, RRF and MMR scores
            use different scales and are not compared with this threshold.
        retrieval_method: "semantic" (default), "bm25", "hybrid" or "mmr".
        mmr_lambda: Relevance/diversity balance for MMR (default 0.5).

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
    method = validate_retrieval_method(retrieval_method)
    lambda_value = validate_mmr_lambda(mmr_lambda)
    # The cosine similarity threshold is valid for semantic retrieval only.
    apply_score_threshold = method == "semantic"

    start = time.perf_counter()
    response = pipeline.search(
        question.strip(),
        strategy,
        top_k=top_k,
        method=method,
        mmr_lambda=lambda_value,
    )
    if mode == "extractive":
        answer = extractive_answer(
            question.strip(),
            response.results,
            max_sentences=max_sentences,
            min_similarity=min_similarity,
            apply_score_threshold=apply_score_threshold,
        )
    else:
        answer = generative_answer(
            question.strip(),
            response.results,
            client=ollama_client,
            min_similarity=min_similarity,
            max_context_chars=max_context_chars,
            max_sentences=max_sentences,
            apply_score_threshold=apply_score_threshold,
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
        retrieval_method=method,
        mmr_lambda=lambda_value if method == "mmr" else None,
    )


__all__ = [
    "ANSWER_MODES",
    "DEFAULT_TOP_K",
    "QAResult",
    "ask_question",
]
