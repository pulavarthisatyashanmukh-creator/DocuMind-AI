"""Sentence embedding backends for DocuMind AI.

Three backends are supported:

    sentence_transformers : PyTorch + Sentence Transformers (preferred).
    onnx                  : ONNX Runtime with all-MiniLM-L6-v2 (no PyTorch).
    lexical               : NumPy bag-of-words hash fallback (not neural).

If a neural backend cannot start (missing package, blocked DLL, missing
model files), the code falls back to the lexical hash embedder. The lexical
fallback compares shared words, not meaning. It is clearly labeled as
"not neural" everywhere.

Unavailable backends are remembered in a small cache, so the code does not
try to import or load them again for every call.
"""

import hashlib
import logging
import re
from abc import ABC, abstractmethod

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
LEXICAL_BACKEND_NAME = "lexical-hash-fallback (bag-of-words hashing, not neural)"
LEXICAL_DIMENSION = 512

# Valid backend names for explicit selection.
BACKEND_SENTENCE_TRANSFORMERS = "sentence_transformers"
BACKEND_ONNX = "onnx"
BACKEND_LEXICAL = "lexical"
BACKEND_AUTO = "auto"

# Words: letters and digits, case-insensitive. Keeps unicode letters.
_TOKEN_PATTERN = re.compile(r"[^\W_]+", re.UNICODE)


class BaseSentenceEmbedder(ABC):
    """Common interface for sentence embedding backends."""

    name: str = "base"
    backend: str = "base"
    is_neural: bool = False
    is_fallback: bool = False
    dimension: int = 0

    @abstractmethod
    def embed(self, texts: list[str]) -> np.ndarray:
        """Return a 2D float32 array with one L2-normalised row per text."""


class SentenceTransformerEmbedder(BaseSentenceEmbedder):
    """Neural sentence embeddings from Sentence Transformers (CPU)."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, device: str = "cpu"):
        # Import here so that the fallback works without this package.
        # This import can raise ImportError (missing package or blocked DLL).
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, device=device)
        self.name = f"sentence-transformers/{model_name}"
        self.backend = BACKEND_SENTENCE_TRANSFORMERS
        self.is_neural = True
        self.is_fallback = False
        # all-MiniLM-L6-v2 has 384 dimensions.
        self.dimension = int(self._model.get_sentence_embedding_dimension() or 0)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
            batch_size=32,
        )
        return np.asarray(vectors, dtype=np.float32)


class LexicalHashEmbedder(BaseSentenceEmbedder):
    """Fallback sentence vectors built from hashed words and word pairs.

    This is a bag-of-words hashing method. It is fast, deterministic and
    needs only NumPy. It is NOT a neural model and does not understand
    meaning, synonyms or paraphrase.
    """

    def __init__(self, dimension: int = LEXICAL_DIMENSION):
        if dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self.dimension = int(dimension)
        self.name = LEXICAL_BACKEND_NAME
        self.backend = BACKEND_LEXICAL
        self.is_neural = False
        self.is_fallback = True

    def _hash_index(self, feature: str) -> int:
        # blake2b is deterministic across Python runs (unlike hash()).
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, "big") % self.dimension

    def _embed_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dimension, dtype=np.float32)
        tokens = _TOKEN_PATTERN.findall(text.lower())

        # Single words have weight 1.0, word pairs have weight 0.5.
        for token in tokens:
            vector[self._hash_index("w:" + token)] += 1.0
        for first, second in zip(tokens, tokens[1:]):
            vector[self._hash_index("b:" + first + "_" + second)] += 0.5

        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            vector /= norm
        return vector

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        matrix = np.vstack([self._embed_one(text) for text in texts])
        return matrix.astype(np.float32)


# ---------------------------------------------------------------------------
# Backend selection cache
# ---------------------------------------------------------------------------

# Working embedders, keyed by (backend, model_name).
_EMBEDDER_CACHE: dict[tuple[str, str], BaseSentenceEmbedder] = {}
# Failures, keyed by backend name. Stores the error text.
_BACKEND_ERRORS: dict[str, str] = {}


def clear_embedder_cache() -> None:
    """Forget cached embedders and recorded backend errors (used in tests)."""
    _EMBEDDER_CACHE.clear()
    _BACKEND_ERRORS.clear()


def get_backend_error(backend: str) -> str | None:
    """Return the last recorded error for a backend, or None."""
    return _BACKEND_ERRORS.get(backend)


def _create_sentence_transformers(model_name: str) -> BaseSentenceEmbedder:
    return SentenceTransformerEmbedder(model_name=model_name)


def _create_onnx(
    model_name: str, onnx_model_dir, allow_download: bool
) -> BaseSentenceEmbedder:
    from documind.embeddings.onnx_embedder import OnnxSentenceEmbedder

    return OnnxSentenceEmbedder(
        model_dir=onnx_model_dir,
        model_name=model_name,
        allow_download=allow_download,
    )


def create_sentence_embedder(
    backend: str = BACKEND_AUTO,
    model_name: str = DEFAULT_MODEL_NAME,
    allow_download: bool = False,
    onnx_model_dir=None,
) -> BaseSentenceEmbedder:
    """Create or return a cached sentence embedder.

    Args:
        backend: "auto" tries Sentence Transformers first, then ONNX Runtime,
            then the lexical fallback. "sentence_transformers" and "onnx"
            require that neural backend and raise RuntimeError if it is not
            available. "lexical" forces the NumPy fallback.
        model_name: Model name for the neural backends.
        allow_download: If True, the ONNX backend may download its model
            files from Hugging Face when they are missing.
        onnx_model_dir: Optional folder for the ONNX model files.

    Returns:
        An embedder with an embed(texts) method.
    """
    choice = (backend or BACKEND_AUTO).lower().strip()
    if choice == "neural":
        choice = BACKEND_SENTENCE_TRANSFORMERS
    if choice == "fallback":
        choice = BACKEND_LEXICAL
    if choice == "onnxruntime":
        choice = BACKEND_ONNX

    if choice not in (
        BACKEND_AUTO,
        BACKEND_SENTENCE_TRANSFORMERS,
        BACKEND_ONNX,
        BACKEND_LEXICAL,
    ):
        raise ValueError(
            f"Unknown embedding backend '{backend}'. Use 'auto', "
            "'sentence_transformers', 'onnx' or 'lexical'."
        )

    if choice == BACKEND_LEXICAL:
        return LexicalHashEmbedder()

    def try_backend(name: str) -> BaseSentenceEmbedder | None:
        cache_key = (name, model_name)
        if cache_key in _EMBEDDER_CACHE:
            return _EMBEDDER_CACHE[cache_key]
        if name in _BACKEND_ERRORS:
            # Do not try a backend that already failed in this process.
            return None
        try:
            if name == BACKEND_SENTENCE_TRANSFORMERS:
                embedder = _create_sentence_transformers(model_name)
            else:
                embedder = _create_onnx(model_name, onnx_model_dir, allow_download)
        except Exception as exc:  # ImportError, OSError (DLL), FileNotFoundError
            _BACKEND_ERRORS[name] = f"{type(exc).__name__}: {exc}"
            logger.warning("Embedding backend %s is not available: %s", name, exc)
            return None
        _EMBEDDER_CACHE[cache_key] = embedder
        return embedder

    if choice == BACKEND_AUTO:
        for name in (BACKEND_SENTENCE_TRANSFORMERS, BACKEND_ONNX):
            embedder = try_backend(name)
            if embedder is not None:
                return embedder
        logger.warning("Using the lexical hash fallback (not neural).")
        return LexicalHashEmbedder()

    embedder = try_backend(choice)
    if embedder is not None:
        return embedder
    error = _BACKEND_ERRORS.get(choice, "unknown error")
    hint = ""
    if choice == BACKEND_SENTENCE_TRANSFORMERS:
        hint = " The system may block the PyTorch DLL files."
    raise RuntimeError(
        f"Embedding backend '{choice}' is not available: {error}.{hint} "
        "Use backend='auto' or backend='lexical' for the NumPy fallback."
    )


def consecutive_cosine_similarities(vectors: np.ndarray) -> np.ndarray:
    """Return cosine similarity between each pair of neighbouring rows.

    Args:
        vectors: 2D array with one row per sentence. Rows should be normalised
            (both backends return normalised rows).

    Returns:
        1D array with len(vectors) - 1 values in the range [-1, 1].
        Returns an empty array when there are fewer than two rows.
    """
    if vectors.shape[0] < 2:
        return np.empty(0, dtype=np.float32)

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    unit = vectors / safe_norms
    similarities = np.sum(unit[:-1] * unit[1:], axis=1)
    return np.clip(similarities, -1.0, 1.0).astype(np.float32)
