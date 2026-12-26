"""Shared constants and input validation for the retrieval methods."""

import math

RETRIEVAL_METHODS = ("semantic", "bm25", "hybrid", "mmr")
DEFAULT_RETRIEVAL_METHOD = "semantic"
DEFAULT_MMR_LAMBDA = 0.5
DEFAULT_RRF_K = 60
DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75

RETRIEVAL_METHOD_LABELS = {
    "semantic": "Semantic search",
    "bm25": "BM25 keyword search",
    "hybrid": "Hybrid search (RRF)",
    "mmr": "MMR (relevance + diversity)",
}

# Score labels explain the scale of each method. Scores from different
# methods must not be compared as if they had the same unit.
_SCORE_LABELS = {
    "semantic": "Cosine similarity (higher is better, range -1 to 1)",
    "bm25": "BM25 score (unbounded, higher is better; k1=1.5, b=0.75)",
    "hybrid": "RRF score (equal weights, k=60; higher is better)",
}


def validate_retrieval_method(method) -> str:
    """Return a lower-case method name. Raises ValueError for unknown names."""
    if not isinstance(method, str):
        raise ValueError(
            "retrieval_method must be one of: " + ", ".join(RETRIEVAL_METHODS)
        )
    name = method.strip().lower()
    if name not in RETRIEVAL_METHODS:
        raise ValueError(
            f"Unknown retrieval method '{method}'. Use one of: "
            + ", ".join(RETRIEVAL_METHODS)
        )
    return name


def validate_mmr_lambda(value) -> float:
    """Check the MMR lambda balance in [0, 1]. Raises ValueError if invalid."""
    if value is None:
        return DEFAULT_MMR_LAMBDA
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("mmr_lambda must be a number between 0 and 1")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError("mmr_lambda must be a number between 0 and 1")
    return number


def score_label_for(method: str, mmr_lambda: float = DEFAULT_MMR_LAMBDA) -> str:
    """Return the human-readable score scale for a retrieval method."""
    name = validate_retrieval_method(method)
    if name == "mmr":
        lam = validate_mmr_lambda(mmr_lambda)
        return (
            f"MMR score (lambda={lam:g}; higher is better, not cosine similarity)"
        )
    return _SCORE_LABELS[name]


__all__ = [
    "DEFAULT_BM25_B",
    "DEFAULT_BM25_K1",
    "DEFAULT_MMR_LAMBDA",
    "DEFAULT_RETRIEVAL_METHOD",
    "DEFAULT_RRF_K",
    "RETRIEVAL_METHODS",
    "RETRIEVAL_METHOD_LABELS",
    "score_label_for",
    "validate_mmr_lambda",
    "validate_retrieval_method",
]
