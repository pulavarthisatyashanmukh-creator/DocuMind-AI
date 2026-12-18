"""NumPy vector store: cosine similarity search without extra packages."""

import numpy as np

from documind.vectorstore.base import BaseVectorStore


class NumpyVectorStore(BaseVectorStore):
    """Vector store backed by a NumPy matrix multiplication."""

    backend_name = "numpy"

    def _search_scores(self, query: np.ndarray) -> np.ndarray:
        if self._vectors.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        return (self._vectors @ query).astype(np.float32)
