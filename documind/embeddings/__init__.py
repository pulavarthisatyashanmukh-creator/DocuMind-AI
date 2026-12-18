"""Embedding package for DocuMind AI (Phase 4)."""

from documind.embeddings.embedder import (
    EmbeddingConfig,
    EmbeddingModel,
    build_embedding_config,
    clear_embedding_model_cache,
    get_embedding_model,
    normalize_rows,
)
from documind.embeddings.sentence_embedder import (
    BACKEND_AUTO,
    BACKEND_LEXICAL,
    BACKEND_ONNX,
    BACKEND_SENTENCE_TRANSFORMERS,
    DEFAULT_MODEL_NAME,
    BaseSentenceEmbedder,
    LexicalHashEmbedder,
    SentenceTransformerEmbedder,
    clear_embedder_cache,
    consecutive_cosine_similarities,
    create_sentence_embedder,
    get_backend_error,
)

__all__ = [
    "BACKEND_AUTO",
    "BACKEND_LEXICAL",
    "BACKEND_ONNX",
    "BACKEND_SENTENCE_TRANSFORMERS",
    "DEFAULT_MODEL_NAME",
    "BaseSentenceEmbedder",
    "EmbeddingConfig",
    "EmbeddingModel",
    "LexicalHashEmbedder",
    "SentenceTransformerEmbedder",
    "build_embedding_config",
    "clear_embedder_cache",
    "clear_embedding_model_cache",
    "consecutive_cosine_similarities",
    "create_sentence_embedder",
    "get_backend_error",
    "get_embedding_model",
    "normalize_rows",
]
