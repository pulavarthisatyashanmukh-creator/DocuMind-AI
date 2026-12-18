"""Answer generation package for DocuMind AI (Phase 6)."""

from documind.generation.extractive import (
    DEFAULT_MIN_SIMILARITY,
    AnswerResult,
    ExtractedSentence,
    check_sufficient_evidence,
    extract_sentences,
    extractive_answer,
    tokenize_terms,
    validate_min_similarity,
)
from documind.generation.ollama_client import (
    DEFAULT_BASE_URL,
    PREFERRED_MODELS,
    OllamaClient,
    OllamaError,
)
from documind.generation.qa import (
    ANSWER_MODES,
    DEFAULT_TOP_K,
    QAResult,
    ask_question,
)
from documind.generation.rag import (
    DEFAULT_MAX_CONTEXT_CHARS,
    build_rag_prompt,
    generative_answer,
)

__all__ = [
    "ANSWER_MODES",
    "DEFAULT_BASE_URL",
    "DEFAULT_MAX_CONTEXT_CHARS",
    "DEFAULT_MIN_SIMILARITY",
    "DEFAULT_TOP_K",
    "PREFERRED_MODELS",
    "AnswerResult",
    "ExtractedSentence",
    "OllamaClient",
    "OllamaError",
    "QAResult",
    "ask_question",
    "build_rag_prompt",
    "check_sufficient_evidence",
    "extract_sentences",
    "extractive_answer",
    "generative_answer",
    "tokenize_terms",
    "validate_min_similarity",
]
