"""Maximal Marginal Relevance (MMR) over existing chunk vectors.

MMR selects chunks one at a time. At each step it chooses the candidate with
the best balance of relevance to the query and low similarity to already
selected chunks:
    mmr = lambda * relevance(query, candidate)
          - (1 - lambda) * max similarity(candidate, selected)
Default lambda = 0.5 (relevance and diversity have equal weight). lambda = 1
is pure relevance; lambda = 0 is pure diversity after the first pick.

The MMR score is an objective value, not a cosine similarity. It must not be
used with a cosine similarity threshold.
"""

import numpy as np

from documind.retrieval.base import DEFAULT_MMR_LAMBDA, validate_mmr_lambda


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms == 0.0, 1.0, norms)
    return (matrix / safe).astype(np.float32)


def mmr_select(
    query_vector,
    candidate_vectors,
    top_k: int = 5,
    lambda_: float = DEFAULT_MMR_LAMBDA,
) -> list[tuple[int, float]]:
    """Greedy MMR selection.

    Args:
        query_vector: 1D query vector.
        candidate_vectors: 2D matrix, one row per candidate chunk.
        top_k: Maximum number of selected candidates.
        lambda_: Balance between relevance (1.0) and diversity (0.0).

    Returns:
        List of (candidate position, mmr score) in selection order. Empty
        candidates return an empty list.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    lam = validate_mmr_lambda(lambda_)

    query = np.asarray(query_vector, dtype=np.float32)
    if query.ndim != 1 or query.size == 0:
        raise ValueError("query_vector must be a non-empty 1D vector")
    if not np.all(np.isfinite(query)):
        raise ValueError("query_vector contains NaN or infinite values")

    matrix = np.asarray(candidate_vectors, dtype=np.float32)
    if matrix.size == 0:
        if matrix.ndim == 2 and matrix.shape[1] == query.shape[0]:
            return []
        raise ValueError(
            "candidate_vectors must be a 2D array with the query dimension"
        )
    if matrix.ndim != 2:
        raise ValueError("candidate_vectors must be a 2D array")
    if matrix.shape[1] != query.shape[0]:
        raise ValueError(
            f"vector dimension mismatch: got {matrix.shape[1]}, "
            f"expected {query.shape[0]}"
        )
    if not np.all(np.isfinite(matrix)):
        raise ValueError("candidate_vectors contain NaN or infinite values")

    query_norm = float(np.linalg.norm(query))
    if query_norm > 0.0:
        query = query / query_norm
    vectors = _normalize_rows(matrix)
    relevance = vectors @ query.astype(np.float32)

    remaining = list(range(vectors.shape[0]))
    selected: list[int] = []
    chosen: list[tuple[int, float]] = []

    while remaining and len(selected) < top_k:
        best_position = None
        best_score = float("-inf")
        for position in remaining:
            if not selected:
                score = float(relevance[position])
            else:
                similarity = max(
                    float(np.dot(vectors[position], vectors[other]))
                    for other in selected
                )
                score = lam * float(relevance[position]) - (1.0 - lam) * similarity
            if best_position is None or score > best_score:
                best_position = position
                best_score = score
        selected.append(best_position)
        remaining.remove(best_position)
        chosen.append((best_position, float(best_score)))

    return chosen


__all__ = ["mmr_select"]
