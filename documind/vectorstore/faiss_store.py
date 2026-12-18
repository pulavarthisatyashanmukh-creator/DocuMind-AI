"""FAISS CPU vector store with cosine-equivalent similarity search.

Vectors are normalized before they are added. FAISS IndexFlatIP returns the
inner product, which equals cosine similarity for normalized vectors.
"""

import numpy as np

from documind.vectorstore.base import BaseVectorStore, VectorStoreError


def faiss_is_available() -> bool:
    """Return True if the FAISS package can be imported."""
    try:
        import faiss  # noqa: F401
    except Exception:
        return False
    return True


class FaissVectorStore(BaseVectorStore):
    """Vector store backed by faiss.IndexFlatIP (CPU)."""

    backend_name = "faiss"

    def __init__(self, dimension: int, embedding_config=None, chunking_config=None):
        super().__init__(
            dimension=dimension,
            embedding_config=embedding_config,
            chunking_config=chunking_config,
        )
        try:
            import faiss
        except Exception as exc:
            raise VectorStoreError(
                f"FAISS is not available: {exc}. Use the NumPy vector store instead."
            ) from exc
        self._faiss = faiss
        self._index = None

    def _rebuild_index(self) -> None:
        count = self._vectors.shape[0]
        if count == 0:
            self._index = None
            return
        index = self._faiss.IndexFlatIP(self.dimension)
        index.add(np.ascontiguousarray(self._vectors, dtype=np.float32))
        self._index = index

    def _search_scores(self, query: np.ndarray) -> np.ndarray:
        if self._index is None:
            return np.zeros(0, dtype=np.float32)
        count = len(self._chunks)
        # Ask for all rows so tie-breaking stays deterministic in base.search.
        query_matrix = np.ascontiguousarray(query.reshape(1, -1), dtype=np.float32)
        scores, ids = self._index.search(query_matrix, count)
        ordered = np.zeros(count, dtype=np.float32)
        for score, index in zip(scores[0], ids[0]):
            if index >= 0:
                ordered[int(index)] = float(score)
        return ordered
