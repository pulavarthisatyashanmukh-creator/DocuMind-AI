"""Shared vector store interface and safe persistence (Phase 4).

A vector store keeps normalized chunk embeddings and their Chunk objects.
Search uses cosine similarity: the inner product of normalized vectors.

Persistence uses safe formats only:
    - metadata.json : configuration, backend, count, format version
    - vectors.npy   : float32 matrix, loaded with allow_pickle=False
    - chunks.json   : chunk fields and metadata as plain JSON
No pickle files are written or read.
"""

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from documind.chunking.base import Chunk

FORMAT_VERSION = 1
METADATA_FILE = "metadata.json"
VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.json"


class VectorStoreError(Exception):
    """Base error for vector store problems."""


class IncompatibleIndexError(VectorStoreError):
    """The index configuration does not match the requested configuration."""


class CorruptedIndexError(VectorStoreError):
    """Index files are missing, unreadable or contain invalid data."""


@dataclass(frozen=True)
class SearchResult:
    """One retrieved chunk with its similarity score and 1-based rank."""

    chunk: Chunk
    score: float
    rank: int


def _clamp_score(value: float) -> float:
    return float(max(-1.0, min(1.0, value)))


def chunk_to_dict(chunk: Chunk) -> dict:
    """Convert a Chunk to a JSON-safe dictionary."""
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source": chunk.source,
        "page_number": chunk.page_number,
        "strategy": chunk.strategy,
        "start_char": chunk.start_char,
        "end_char": chunk.end_char,
        "metadata": chunk.metadata,
    }


def chunk_from_dict(data: dict) -> Chunk:
    """Build a Chunk from a saved dictionary. Raises ValueError if invalid."""
    if not isinstance(data, dict):
        raise ValueError("chunk record must be a dictionary")
    required = (
        "chunk_id",
        "text",
        "source",
        "page_number",
        "strategy",
        "start_char",
        "end_char",
    )
    for key in required:
        if key not in data:
            raise ValueError(f"chunk record is missing '{key}'")
    metadata = data.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("chunk metadata must be a dictionary")
    return Chunk(
        chunk_id=str(data["chunk_id"]),
        text=str(data["text"]),
        source=str(data["source"]),
        page_number=data["page_number"],
        strategy=str(data["strategy"]),
        start_char=int(data["start_char"]),
        end_char=int(data["end_char"]),
        metadata=dict(metadata),
    )


class BaseVectorStore(ABC):
    """Common interface for vector stores.

    Attributes:
        backend_name: Store backend name ("faiss" or "numpy").
        dimension: Expected vector length.
        embedding_config: Embedding identity saved with the index.
        chunking_config: Chunking settings saved with the index.
    """

    backend_name = "base"

    def __init__(
        self,
        dimension: int,
        embedding_config: dict | None = None,
        chunking_config: dict | None = None,
    ):
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("dimension must be a positive integer")
        self.dimension = dimension
        self.embedding_config = dict(embedding_config or {})
        self.chunking_config = dict(chunking_config or {})
        self._vectors = np.zeros((0, dimension), dtype=np.float32)
        self._chunks: list[Chunk] = []

    # ------------------------------------------------------------------
    # Basic data access
    # ------------------------------------------------------------------

    @property
    def vectors(self) -> np.ndarray:
        """Copy-safe view of the stored vector matrix."""
        return self._vectors

    @property
    def chunks(self) -> list[Chunk]:
        """Stored chunks in insertion order."""
        return list(self._chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    # ------------------------------------------------------------------
    # Adding data
    # ------------------------------------------------------------------

    def add(self, vectors, chunks) -> None:
        """Add normalized vectors and their chunks.

        Raises:
            ValueError: Wrong shape, wrong dimension, wrong count, or
                non-finite values.
            TypeError: A chunk is not a Chunk object.
        """
        chunk_list = list(chunks)
        matrix = np.asarray(vectors, dtype=np.float32)
        if chunk_list == [] and matrix.size == 0:
            return
        if matrix.ndim != 2:
            raise ValueError("vectors must be a 2D array (one row per chunk)")
        if matrix.shape[1] != self.dimension:
            raise ValueError(
                f"vector dimension mismatch: got {matrix.shape[1]}, "
                f"expected {self.dimension}"
            )
        if matrix.shape[0] != len(chunk_list):
            raise ValueError(
                "number of vectors does not match number of chunks: "
                f"{matrix.shape[0]} != {len(chunk_list)}"
            )
        if not np.all(np.isfinite(matrix)):
            raise ValueError("vectors contain NaN or infinite values")
        for chunk in chunk_list:
            if not isinstance(chunk, Chunk):
                raise TypeError("chunks must be Chunk objects")

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe = np.where(norms == 0.0, 1.0, norms)
        normalized = (matrix / safe).astype(np.float32)

        if self._vectors.shape[0] == 0:
            self._vectors = normalized
        else:
            self._vectors = np.vstack([self._vectors, normalized])
        self._chunks.extend(chunk_list)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        """Hook for backends that keep an extra index structure."""

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query_vector, top_k: int = 5) -> list[SearchResult]:
        """Return the top_k most similar chunks with cosine scores.

        Ties are broken by insertion order, so results are deterministic.
        An empty store returns an empty list.
        """
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        query = np.asarray(query_vector, dtype=np.float32)
        if query.ndim != 1:
            raise ValueError("query_vector must be a 1D vector")
        if query.shape[0] != self.dimension:
            raise ValueError(
                f"query dimension mismatch: got {query.shape[0]}, "
                f"expected {self.dimension}"
            )
        if not np.all(np.isfinite(query)):
            raise ValueError("query_vector contains NaN or infinite values")
        if len(self._chunks) == 0:
            return []

        norm = float(np.linalg.norm(query))
        if norm > 0.0:
            query = query / norm

        scores = self._search_scores(query)
        count = len(self._chunks)
        # Sort by score (highest first). Ties keep insertion order.
        order = sorted(range(count), key=lambda i: (-float(scores[i]), i))
        results: list[SearchResult] = []
        for rank, index in enumerate(order[:top_k], start=1):
            results.append(
                SearchResult(
                    chunk=self._chunks[index],
                    score=_clamp_score(float(scores[index])),
                    rank=rank,
                )
            )
        return results

    @abstractmethod
    def _search_scores(self, query: np.ndarray) -> np.ndarray:
        """Return cosine scores for all stored vectors (query is normalized)."""

    # ------------------------------------------------------------------
    # Safe persistence
    # ------------------------------------------------------------------

    def metadata(self) -> dict:
        """Return the index metadata that is saved with the vectors."""
        return {
            "format_version": FORMAT_VERSION,
            "store_backend": self.backend_name,
            "dimension": self.dimension,
            "count": len(self),
            "embedding_config": self.embedding_config,
            "chunking_config": self.chunking_config,
        }

    def save(self, directory: str | Path) -> Path:
        """Save the index to a folder using JSON and .npy files only."""
        folder = Path(directory)
        folder.mkdir(parents=True, exist_ok=True)

        vectors_path = folder / VECTORS_FILE
        with open(vectors_path, "wb") as handle:
            np.save(handle, self._vectors, allow_pickle=False)

        chunks_path = folder / CHUNKS_FILE
        chunks_payload = [chunk_to_dict(chunk) for chunk in self._chunks]
        chunks_path.write_text(
            json.dumps(chunks_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Metadata is written last, so an interrupted save is not valid.
        metadata_path = folder / METADATA_FILE
        metadata_path.write_text(
            json.dumps(self.metadata(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return folder

    @classmethod
    def load(
        cls,
        directory: str | Path,
        expected_embedding_config: dict | None = None,
        expected_chunking_config: dict | None = None,
        expected_dimension: int | None = None,
    ) -> "BaseVectorStore":
        """Load an index from a folder and validate it.

        Raises:
            CorruptedIndexError: Missing or damaged files, bad shapes or
                invalid JSON.
            IncompatibleIndexError: A different store backend, embedding
                setup, dimension or chunking configuration is requested.
        """
        folder = Path(directory)
        if not folder.is_dir():
            raise CorruptedIndexError(f"Index folder not found: {folder}")

        metadata = read_index_metadata(folder)
        saved_backend = metadata.get("store_backend")
        if saved_backend != cls.backend_name:
            raise IncompatibleIndexError(
                f"Index was saved with store backend '{saved_backend}', "
                f"not '{cls.backend_name}'"
            )

        dimension = metadata.get("dimension")
        if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
            raise CorruptedIndexError("Index metadata has an invalid dimension")
        saved_count = metadata.get("count")
        if isinstance(saved_count, bool) or not isinstance(saved_count, int) or saved_count < 0:
            raise CorruptedIndexError("Index metadata has an invalid count")

        embedding_config = metadata.get("embedding_config")
        chunking_config = metadata.get("chunking_config")
        if not isinstance(embedding_config, dict) or not isinstance(chunking_config, dict):
            raise CorruptedIndexError("Index metadata has invalid configuration records")

        # Compatibility validation before reading large files.
        validate_index_compatibility(
            embedding_config=embedding_config,
            chunking_config=chunking_config,
            dimension=dimension,
            expected_embedding_config=expected_embedding_config,
            expected_chunking_config=expected_chunking_config,
            expected_dimension=expected_dimension,
        )

        vectors_path = folder / VECTORS_FILE
        chunks_path = folder / CHUNKS_FILE
        if not vectors_path.is_file() or not chunks_path.is_file():
            raise CorruptedIndexError(
                f"Index files are missing in {folder}"
            )

        try:
            with open(vectors_path, "rb") as handle:
                vectors = np.load(handle, allow_pickle=False)
        except Exception as exc:
            raise CorruptedIndexError(
                f"Cannot read index vectors: {exc}"
            ) from exc

        if not isinstance(vectors, np.ndarray) or vectors.ndim != 2:
            raise CorruptedIndexError("Index vectors must be a 2D array")
        if vectors.shape != (saved_count, dimension):
            raise CorruptedIndexError(
                "Index vector shape does not match metadata: "
                f"{vectors.shape} != ({saved_count}, {dimension})"
            )
        vectors = np.asarray(vectors, dtype=np.float32)
        if not np.all(np.isfinite(vectors)):
            raise CorruptedIndexError("Index vectors contain NaN or infinite values")

        try:
            chunks_data = json.loads(chunks_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise CorruptedIndexError(f"Cannot read index chunks: {exc}") from exc
        if not isinstance(chunks_data, list):
            raise CorruptedIndexError("Index chunk file must contain a list")
        if len(chunks_data) != saved_count:
            raise CorruptedIndexError(
                "Index chunk count does not match metadata: "
                f"{len(chunks_data)} != {saved_count}"
            )
        try:
            chunks = [chunk_from_dict(item) for item in chunks_data]
        except (ValueError, TypeError, KeyError) as exc:
            raise CorruptedIndexError(f"Invalid chunk record in index: {exc}") from exc

        store = cls(
            dimension=dimension,
            embedding_config=embedding_config,
            chunking_config=chunking_config,
        )
        store._vectors = vectors
        store._chunks = chunks
        store._rebuild_index()
        return store


def read_index_metadata(directory: str | Path) -> dict:
    """Read and validate metadata.json from an index folder."""
    folder = Path(directory)
    metadata_path = folder / METADATA_FILE
    if not metadata_path.is_file():
        raise CorruptedIndexError(f"Index metadata file not found: {metadata_path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CorruptedIndexError(f"Cannot read index metadata: {exc}") from exc
    if not isinstance(metadata, dict):
        raise CorruptedIndexError("Index metadata must be a JSON object")
    version = metadata.get("format_version")
    if version != FORMAT_VERSION:
        raise IncompatibleIndexError(
            f"Unsupported index format version: {version!r} (expected {FORMAT_VERSION})"
        )
    return metadata


def validate_index_compatibility(
    embedding_config: dict,
    chunking_config: dict,
    dimension: int,
    expected_embedding_config: dict | None = None,
    expected_chunking_config: dict | None = None,
    expected_dimension: int | None = None,
) -> None:
    """Raise IncompatibleIndexError when saved data differs from expected."""
    if expected_dimension is not None and int(expected_dimension) != int(dimension):
        raise IncompatibleIndexError(
            f"Index dimension {dimension} does not match expected "
            f"dimension {expected_dimension}"
        )

    if expected_embedding_config:
        for key in ("embedding_id", "backend", "model_name", "dimension"):
            if key in expected_embedding_config:
                saved = embedding_config.get(key)
                expected = expected_embedding_config[key]
                if saved != expected:
                    raise IncompatibleIndexError(
                        f"Index embedding configuration mismatch for '{key}': "
                        f"saved {saved!r}, expected {expected!r}"
                    )

    if expected_chunking_config:
        for key, expected in expected_chunking_config.items():
            saved = chunking_config.get(key)
            if saved != expected:
                raise IncompatibleIndexError(
                    f"Index chunking configuration mismatch for '{key}': "
                    f"saved {saved!r}, expected {expected!r}"
                )
