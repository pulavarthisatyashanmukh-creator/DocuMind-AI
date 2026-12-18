"""Retrieval metrics for DocuMind AI (Phase 5).

All metrics work on strategy-independent evidence IDs. Each retrieved rank
holds the set of evidence IDs matched by that chunk. Because sets are used,
two overlapping chunks that contain the same evidence passage count as one
piece of evidence. This stops recall and precision from being inflated by
duplicate chunks.

Definitions (per question, with total_evidence = number of evidence passages
that support the question):
    Hit@k          : 1 if any relevant evidence appears in ranks 1..k, else 0.
    Recall@k       : distinct evidence found in ranks 1..k / total_evidence.
    Precision@k    : distinct evidence found in ranks 1..k / k.
    Reciprocal rank: 1 / rank of the first relevant chunk (0 if none).
    MRR            : mean reciprocal rank over questions.
    Average similarity: mean cosine score of returned chunks. Diagnostic
                     only. It is not retrieval accuracy or answer correctness.
"""

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

DEFAULT_K_VALUES = (1, 3, 5)


def _validate_rank(rank: int, name: str = "k") -> int:
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return rank


def _validate_matches(matched_per_rank: Sequence[Iterable[str]]) -> list[set[str]]:
    """Validate per-rank evidence ID sets and return them as a list of sets."""
    if isinstance(matched_per_rank, (str, bytes)) or matched_per_rank is None:
        raise ValueError("matched_per_rank must be a sequence of evidence ID sets")
    try:
        ranks = list(matched_per_rank)
    except TypeError as exc:
        raise ValueError("matched_per_rank must be a sequence") from exc
    for rank in ranks:
        if not isinstance(rank, (set, frozenset)):
            raise ValueError("each rank must be a set of evidence IDs")
        for item in rank:
            if not isinstance(item, str):
                raise ValueError("evidence IDs must be strings")
    return [set(rank) for rank in ranks]


def hit_at_k(matched_per_rank: Sequence[Iterable[str]], k: int) -> float:
    """Return 1.0 if any relevant evidence is in the first k ranks, else 0.0."""
    k = _validate_rank(k)
    ranks = _validate_matches(matched_per_rank)
    return 1.0 if any(ranks[:k]) else 0.0


def recall_at_k(
    matched_per_rank: Sequence[Iterable[str]], k: int, total_evidence: int
) -> float:
    """Return the share of distinct evidence found in the first k ranks."""
    k = _validate_rank(k)
    if (
        isinstance(total_evidence, bool)
        or not isinstance(total_evidence, int)
        or total_evidence <= 0
    ):
        raise ValueError("total_evidence must be a positive integer")
    ranks = _validate_matches(matched_per_rank)
    found: set[str] = set()
    for rank in ranks[:k]:
        found.update(rank)
    return min(1.0, len(found) / total_evidence)


def precision_at_k(matched_per_rank: Sequence[Iterable[str]], k: int) -> float:
    """Return distinct evidence found in the first k ranks divided by k."""
    k = _validate_rank(k)
    ranks = _validate_matches(matched_per_rank)
    found: set[str] = set()
    for rank in ranks[:k]:
        found.update(rank)
    return min(1.0, len(found) / k)


def reciprocal_rank(matched_per_rank: Sequence[Iterable[str]]) -> float:
    """Return 1 / rank of the first relevant chunk, or 0.0 when none match."""
    ranks = _validate_matches(matched_per_rank)
    for position, rank in enumerate(ranks, start=1):
        if rank:
            return 1.0 / position
    return 0.0


def mean(values: Iterable[float]) -> float:
    """Arithmetic mean. Raises ValueError for an empty or non-finite input."""
    items = list(values)
    if not items:
        raise ValueError("cannot compute a mean of an empty sequence")
    total = 0.0
    for value in items:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("values must be numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("values must be finite numbers")
        total += number
    return total / len(items)


def median(values: Iterable[float]) -> float:
    """Median value. Raises ValueError for an empty or non-finite input."""
    items = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("values must be numbers")
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("values must be finite numbers")
        items.append(number)
    if not items:
        raise ValueError("cannot compute a median of an empty sequence")
    ordered = sorted(items)
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


@dataclass
class QuestionMatch:
    """Retrieval outcome for one question, used for metric aggregation."""

    question_id: str
    question_type: str = "direct"
    category: str = ""
    matched_evidence_per_rank: list[set[str]] = field(default_factory=list)
    total_evidence: int = 1
    similarity_scores: list[float] = field(default_factory=list)


def compute_metrics(
    matches: Sequence[QuestionMatch], k_values: Sequence[int] = DEFAULT_K_VALUES
) -> dict:
    """Aggregate retrieval metrics over a non-empty list of question matches.

    Raises:
        ValueError: Empty question list, invalid k values, invalid match
            objects or invalid similarity scores.
    """
    match_list = list(matches)
    if not match_list:
        raise ValueError("cannot compute retrieval metrics for an empty question set")

    ks = []
    for k in k_values:
        _validate_rank(k)
        if k not in ks:
            ks.append(k)
    if not ks:
        raise ValueError("k_values must contain at least one value")
    ks.sort()

    hit_rates: dict[int, list[float]] = {k: [] for k in ks}
    recalls: dict[int, list[float]] = {k: [] for k in ks}
    precisions: dict[int, list[float]] = {k: [] for k in ks}
    reciprocal_ranks: list[float] = []
    similarity_means: list[float] = []

    for match in match_list:
        if not isinstance(match, QuestionMatch):
            raise ValueError("matches must contain QuestionMatch objects")
        if (
            isinstance(match.total_evidence, bool)
            or not isinstance(match.total_evidence, int)
            or match.total_evidence <= 0
        ):
            raise ValueError("total_evidence must be a positive integer")
        ranks = _validate_matches(match.matched_evidence_per_rank)
        for k in ks:
            hit_rates[k].append(hit_at_k(ranks, k))
            recalls[k].append(recall_at_k(ranks, k, match.total_evidence))
            precisions[k].append(precision_at_k(ranks, k))
        reciprocal_ranks.append(reciprocal_rank(ranks))
        if match.similarity_scores:
            scores = []
            for score in match.similarity_scores:
                if isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise ValueError("similarity scores must be numbers")
                value = float(score)
                if not math.isfinite(value):
                    raise ValueError("similarity scores must be finite")
                if not -1.0001 <= value <= 1.0001:
                    raise ValueError("similarity scores must be in the range [-1, 1]")
                scores.append(value)
            similarity_means.append(mean(scores))

    metrics: dict = {
        "question_count": len(match_list),
        "mrr": mean(reciprocal_ranks),
    }
    for k in ks:
        metrics[f"hit_rate@{k}"] = mean(hit_rates[k])
        metrics[f"recall@{k}"] = mean(recalls[k])
        metrics[f"precision@{k}"] = mean(precisions[k])
    metrics["avg_similarity"] = (
        mean(similarity_means) if similarity_means else None
    )
    return metrics


__all__ = [
    "DEFAULT_K_VALUES",
    "QuestionMatch",
    "compute_metrics",
    "hit_at_k",
    "mean",
    "median",
    "precision_at_k",
    "recall_at_k",
    "reciprocal_rank",
]
