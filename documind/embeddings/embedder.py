"""High-level embedding service for DocuMind AI (Phase 4).

One EmbeddingModel is used for document chunks and for user queries. This
keeps the embedding configuration the same on both sides.

Features:
    - Explicit or automatic backend selection (see sentence_embedder.py).
    - Batch embedding generation.
    - Consistent vector dimensions.
    - Cosine normalization (zero vectors stay zero).
    - Cached model initialization (one embedder per backend and model).

Also contains small helpers for normalizing matrices and validating
embedding configuration dictionaries saved with vector indexes.
"""

import time
from dataclasses import asdict, dataclass

import numpy as np

from documind.embeddings.sentence_embedder import (
    DEFAULT_MODEL_NAME,
    BaseSentenceEmbedder,
    create_sentence_embedder,
)

DEFAULT_BATCH_SIZE = 32


@dataclass(frozen=True)
class EmbeddingConfig:
    """Identity of an embedding setup. Saved next to every vector index."""

    embedding_id: str
    backend: str
    model_name: str
    dimension: int
    normalized: bool = True

    def to_dict(self) -> dict:
        """Return the configuration as a plain dictionary."""
        return asdict(self)


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Return a float32 matrix with L2-normalized rows.

    Zero rows stay zero. Non-finite values are rejected.
    """
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.size == 0:
        return matrix
    if not np.all(np.isfinite(matrix)):
        raise ValueError("vectors contain NaN or infinite values")
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (matrix / safe_norms).astype(np.float32)


def build_embedding_config(embedder: BaseSentenceEmbedder) -> EmbeddingConfig:
    """Build the identity record for an embedder instance."""
    if embedder.is_neural:
        model_name = getattr(embedder, "model_name", DEFAULT_MODEL_NAME)
    else:
        model_name = "lexical-hash"
    embedding_id = f"{embedder.backend}:{model_name}:{embedder.dimension}"
    return EmbeddingConfig(
        embedding_id=embedding_id,
        backend=embedder.backend,
        model_name=model_name,
        dimension=int(embedder.dimension),
        normalized=True,
    )


class EmbeddingModel:
    """Embedding service used for chunks and queries.

    Args:
        backend: "auto", "sentence_transformers", "onnx" or "lexical".
        model_name: Model name for neural backends.
        allow_download: Allow the ONNX backend to download missing files.
        batch_size: Number of texts in one embedding batch.
    """

    def __init__(
        self,
        backend: str = "auto",
        model_name: str = DEFAULT_MODEL_NAME,
        allow_download: bool = False,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        start = time.perf_counter()
        self.embedder = create_sentence_embedder(
            backend=backend, model_name=model_name, allow_download=allow_download
        )
        self.initialization_seconds = time.perf_counter() - start
        self.config = build_embedding_config(self.embedder)

    @property
    def name(self) -> str:
        return self.embedder.name

    @property
    def backend(self) -> str:
        return self.config.backend

    @property
    def dimension(self) -> int:
        return self.config.dimension

    @property
    def is_neural(self) -> bool:
        return self.embedder.is_neural

    def embed_texts(self, texts: list[str] | tuple[str, ...]) -> np.ndarray:
        """Embed texts in batches. Returns a normalized float32 matrix."""
        items = list(texts)
        for item in items:
            if not isinstance(item, str):
                raise TypeError("texts must be strings")
        dimension = self.dimension
        if not items:
            return np.zeros((0, dimension), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for start in range(0, len(items), self.batch_size):
            batch = items[start : start + self.batch_size]
            vectors = np.asarray(self.embedder.embed(batch), dtype=np.float32)
            if vectors.ndim != 2 or vectors.shape[1] != dimension:
                raise ValueError(
                    "Embedding backend returned vectors with an unexpected shape: "
                    f"{vectors.shape}, expected (*, {dimension})"
                )
            chunks.append(normalize_rows(vectors))

        result = np.vstack(chunks)
        if result.shape != (len(items), dimension):
            raise ValueError("Embedding backend returned the wrong number of vectors")
        return result

    def embed_query(self, query: str) -> np.ndarray:
        """Embed one user query. Returns a 1D normalized float32 vector."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")
        return self.embed_texts([query])[0]

    def embed_chunks(self, chunks) -> np.ndarray:
        """Embed document chunks with the same configuration as queries."""
        chunk_list = list(chunks)
        for chunk in chunk_list:
            if not hasattr(chunk, "text"):
                raise TypeError("chunks must have a text attribute")
        return self.embed_texts([chunk.text for chunk in chunk_list])


# Cached high-level embedding models, keyed by (backend, model_name).
_MODEL_CACHE: dict[tuple[str, str], EmbeddingModel] = {}


def get_embedding_model(
    backend: str = "auto",
    model_name: str = DEFAULT_MODEL_NAME,
    allow_download: bool = False,
) -> EmbeddingModel:
    """Return a cached EmbeddingModel for the given backend and model."""
    key = ((backend or "auto").lower().strip(), model_name)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = EmbeddingModel(
            backend=backend, model_name=model_name, allow_download=allow_download
        )
    return _MODEL_CACHE[key]


def clear_embedding_model_cache() -> None:
    """Forget cached high-level embedding models (used in tests)."""
    _MODEL_CACHE.clear()


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "EmbeddingConfig",
    "EmbeddingModel",
    "build_embedding_config",
    "normalize_rows",
    "get_embedding_model",
    "clear_embedding_model_cache",
]
