"""Vector store package for DocuMind AI (Phase 4).

Factory functions choose the backend and validate configurations:

    create_vector_store(...) : build a store from vectors and chunks.
    load_vector_store(...)   : load a saved store after validation.
"""

from documind.vectorstore.base import (
    BaseVectorStore,
    CorruptedIndexError,
    IncompatibleIndexError,
    SearchResult,
    VectorStoreError,
    read_index_metadata,
    validate_index_compatibility,
)
from documind.vectorstore.faiss_store import FaissVectorStore, faiss_is_available
from documind.vectorstore.numpy_store import NumpyVectorStore

VALID_STORE_BACKENDS = ("auto", "faiss", "numpy")


def resolve_store_backend(backend: str = "auto") -> str:
    """Turn 'auto' into a concrete store backend name."""
    choice = (backend or "auto").lower().strip()
    if choice == "auto":
        return "faiss" if faiss_is_available() else "numpy"
    if choice not in ("faiss", "numpy"):
        raise ValueError(
            f"Unknown vector store backend '{backend}'. Use 'auto', 'faiss' or 'numpy'."
        )
    return choice


def _store_class(backend: str):
    if backend == "faiss":
        return FaissVectorStore
    if backend == "numpy":
        return NumpyVectorStore
    raise ValueError(f"Unknown vector store backend '{backend}'")


def create_vector_store(
    vectors,
    chunks=None,
    embedding_config: dict | None = None,
    chunking_config: dict | None = None,
    backend: str = "auto",
    dimension: int | None = None,
) -> BaseVectorStore:
    """Create a vector store and add the given vectors and chunks.

    Args:
        vectors: 2D array with one row per chunk.
        chunks: Chunk objects that match the vectors.
        embedding_config: Embedding identity saved with the index.
        chunking_config: Chunking settings saved with the index.
        backend: "auto" (FAISS if available, else NumPy), "faiss" or "numpy".
        dimension: Vector length. Taken from vectors when omitted.

    Returns:
        A ready-to-search store.
    """
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2:
        if matrix.size == 0 and dimension is not None:
            matrix = np.zeros((0, int(dimension)), dtype=np.float32)
        else:
            raise ValueError("vectors must be a 2D array (one row per chunk)")
    if dimension is None:
        dimension = int(matrix.shape[1])
    elif int(dimension) != matrix.shape[1]:
        raise ValueError(
            f"vector dimension mismatch: got {matrix.shape[1]}, expected {dimension}"
        )

    chosen = resolve_store_backend(backend)
    store = _store_class(chosen)(
        dimension=int(dimension),
        embedding_config=embedding_config,
        chunking_config=chunking_config,
    )
    if chunks is not None:
        store.add(matrix, chunks)
    return store


def load_vector_store(
    directory,
    backend: str = "auto",
    expected_embedding_config: dict | None = None,
    expected_chunking_config: dict | None = None,
    expected_dimension: int | None = None,
) -> BaseVectorStore:
    """Load a saved index. Checks backend and configuration compatibility.

    With backend="auto" the saved backend is used. An explicit backend that
    differs from the saved backend raises IncompatibleIndexError.
    """
    metadata = read_index_metadata(directory)
    saved_backend = metadata.get("store_backend")
    if saved_backend not in ("faiss", "numpy"):
        raise IncompatibleIndexError(
            f"Index has an unknown store backend: {saved_backend!r}"
        )
    choice = (backend or "auto").lower().strip()
    if choice != "auto":
        chosen = resolve_store_backend(choice)
        if chosen != saved_backend:
            raise IncompatibleIndexError(
                f"Index was saved with store backend '{saved_backend}', "
                f"not '{chosen}'"
            )
    store_class = _store_class(saved_backend)
    return store_class.load(
        directory,
        expected_embedding_config=expected_embedding_config,
        expected_chunking_config=expected_chunking_config,
        expected_dimension=expected_dimension,
    )


__all__ = [
    "BaseVectorStore",
    "CorruptedIndexError",
    "FaissVectorStore",
    "IncompatibleIndexError",
    "NumpyVectorStore",
    "SearchResult",
    "VectorStoreError",
    "create_vector_store",
    "faiss_is_available",
    "load_vector_store",
    "read_index_metadata",
    "resolve_store_backend",
    "validate_index_compatibility",
]
