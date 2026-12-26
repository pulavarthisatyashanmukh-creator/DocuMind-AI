"""Hybrid retrieval: Reciprocal Rank Fusion (RRF) of ranked lists.

RRF combines rankings, not raw scores, so cosine similarity and BM25 scores
never need a shared scale:
    rrf_score(item) = sum over lists ( weight / (k + rank) )
Default: equal weights and rank constant k = 60. Ranks start at 1.
"""

import math

from documind.retrieval.base import DEFAULT_RRF_K


def validate_rrf_k(k) -> int:
    """Check the RRF rank constant. Raises ValueError if invalid."""
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("RRF k must be a non-negative integer")
    return k


def rrf_fuse(
    ranked_lists,
    k: int = DEFAULT_RRF_K,
    weights=None,
) -> list[tuple[int, float]]:
    """Fuse ranked lists of integer item IDs.

    Args:
        ranked_lists: One list of item IDs per ranker, best first.
        k: Rank constant (default 60).
        weights: Optional weight per list (default equal weights of 1.0).

    Returns:
        List of (item_id, rrf_score), highest score first. Ties are broken by
        the smaller item ID, so results are deterministic.
    """
    validate_rrf_k(k)
    lists = [list(ranks) for ranks in ranked_lists]
    if weights is None:
        weight_list = [1.0] * len(lists)
    else:
        weight_list = list(weights)
        if len(weight_list) != len(lists):
            raise ValueError("weights must have one value per ranked list")
        for weight in weight_list:
            if isinstance(weight, bool) or not isinstance(weight, (int, float)):
                raise ValueError("weights must be non-negative numbers")
            if not math.isfinite(float(weight)) or float(weight) < 0.0:
                raise ValueError("weights must be non-negative numbers")

    scores: dict[int, float] = {}
    for ranks, weight in zip(lists, weight_list):
        if float(weight) == 0.0:
            continue
        seen: set[int] = set()
        for rank, item_id in enumerate(ranks, start=1):
            if item_id in seen:
                continue
            seen.add(item_id)
            scores[item_id] = scores.get(item_id, 0.0) + float(weight) / (
                float(k) + rank
            )

    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


__all__ = ["rrf_fuse", "validate_rrf_k"]
