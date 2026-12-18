"""Transparent metric-based chunking recommendation (Phase 5).

Three modes are supported:
    accuracy_first : prioritize measured retrieval quality.
    speed_first    : prioritize query latency, with retrieval quality included.
    balanced       : quality, query latency, indexing time and index storage.

Each mode uses documented metric weights. Metrics are min-max normalized
across the compared strategies to the range [0, 1]. Higher is better for
quality metrics; lower is better for time and storage metrics. Time and
storage metrics use a documented relative tolerance (default 5%): when the
difference between the best and worst strategy is within the tolerance, the
strategies are treated as equal (normalized value 1.0 for all). This stops
very small timing noise from deciding the recommendation. If all strategies
have the same value for a metric, every strategy gets 1.0 for that metric.
A metric that is missing for one or more strategies is skipped, the remaining
weights are scaled back to 1.0, and a limitation is recorded.

The recommendation comes from measured results only. The engine never
assumes that one strategy is always best.
"""

from dataclasses import dataclass, field
from typing import Mapping

# Direction of each metric: +1 means higher is better, -1 means lower is better.
METRIC_DIRECTIONS = {
    "hit_rate@1": 1,
    "hit_rate@3": 1,
    "hit_rate@5": 1,
    "mrr": 1,
    "precision@5": 1,
    "recall@5": 1,
    "retrieval_latency_ms": -1,
    "avg_retrieval_latency_ms": -1,
    "median_retrieval_latency_ms": -1,
    "chunking_seconds": -1,
    "embedding_seconds": -1,
    "index_build_seconds": -1,
    "index_storage_bytes": -1,
}

# Relative tolerance per metric. If (max - min) <= tolerance * max(|max|, |min|),
# the values count as equal for normalization. Quality metrics use 0.0.
DEFAULT_TOLERANCES: dict[str, float] = {
    "hit_rate@1": 0.0,
    "hit_rate@3": 0.0,
    "hit_rate@5": 0.0,
    "mrr": 0.0,
    "precision@5": 0.0,
    "recall@5": 0.0,
    "retrieval_latency_ms": 0.05,
    "avg_retrieval_latency_ms": 0.05,
    "median_retrieval_latency_ms": 0.05,
    "chunking_seconds": 0.05,
    "embedding_seconds": 0.05,
    "index_build_seconds": 0.05,
    "index_storage_bytes": 0.05,
}

# Default weights for each mode. Each set sums to 1.0.
DEFAULT_WEIGHTS: dict[str, dict[str, float]] = {
    "accuracy_first": {
        "mrr": 0.4,
        "hit_rate@1": 0.3,
        "hit_rate@5": 0.3,
    },
    "speed_first": {
        "avg_retrieval_latency_ms": 0.5,
        "embedding_seconds": 0.2,
        "chunking_seconds": 0.1,
        "mrr": 0.2,
    },
    "balanced": {
        "mrr": 0.25,
        "hit_rate@5": 0.15,
        "avg_retrieval_latency_ms": 0.25,
        "embedding_seconds": 0.12,
        "chunking_seconds": 0.08,
        "index_storage_bytes": 0.15,
    },
}

RECOMMENDATION_MODES = tuple(DEFAULT_WEIGHTS)
DIAGNOSTIC_ONLY_METRICS = ("avg_similarity",)


class RecommendationError(ValueError):
    """Base error for recommendation problems."""


@dataclass
class StrategyRecommendation:
    """Result of one recommendation mode."""

    mode: str
    recommended_strategy: str
    ranking: list[str]
    scores: dict[str, float]
    weights_used: dict[str, float]
    normalized_metrics: dict[str, dict[str, float | None]]
    raw_metrics: dict[str, dict]
    reasons: list[str]
    limitations: list[str]
    tie: bool = False
    tolerances_used: dict[str, float] = field(default_factory=dict)
    equal_within_tolerance: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "recommended_strategy": self.recommended_strategy,
            "ranking": self.ranking,
            "scores": self.scores,
            "weights_used": self.weights_used,
            "normalized_metrics": self.normalized_metrics,
            "reasons": self.reasons,
            "limitations": self.limitations,
            "tie": self.tie,
            "tolerances_used": self.tolerances_used,
            "equal_within_tolerance": self.equal_within_tolerance,
        }


def _validate_weights(weights: Mapping[str, float], mode: str) -> dict[str, float]:
    if not weights:
        raise RecommendationError(f"weights for mode '{mode}' must not be empty")
    cleaned: dict[str, float] = {}
    for metric, weight in weights.items():
        if not isinstance(metric, str) or not metric:
            raise RecommendationError("weight metric names must be non-empty strings")
        if metric in DIAGNOSTIC_ONLY_METRICS:
            raise RecommendationError(
                f"metric '{metric}' is a diagnostic only and cannot be used for recommendation"
            )
        if metric not in METRIC_DIRECTIONS:
            raise RecommendationError(
                f"unknown metric '{metric}' in weights for mode '{mode}'"
            )
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise RecommendationError(f"weight for '{metric}' must be a number")
        if weight < 0:
            raise RecommendationError(f"weight for '{metric}' must be >= 0")
        if weight > 0:
            cleaned[metric] = float(weight)
    if not cleaned:
        raise RecommendationError(f"weights for mode '{mode}' have no positive values")
    total = sum(cleaned.values())
    return {metric: weight / total for metric, weight in cleaned.items()}


def _is_number(value) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and value == value  # not NaN
        and value not in (float("inf"), float("-inf"))
    )


def _within_tolerance(numbers: Mapping[str, float], relative_tolerance: float) -> bool:
    """Return True when all values differ by at most the relative tolerance."""
    low = min(numbers.values())
    high = max(numbers.values())
    if high == low:
        return True
    scale = max(abs(high), abs(low))
    if scale == 0.0:
        return True
    return (high - low) <= relative_tolerance * scale


def normalize_metric(
    values: Mapping[str, float | None],
    higher_is_better: bool,
    relative_tolerance: float = 0.0,
) -> dict[str, float | None] | None:
    """Min-max normalize one metric across strategies to [0, 1].

    Returns None when any strategy is missing a valid value, so the metric
    cannot be compared fairly. Returns 1.0 for every strategy when all
    values are equal or within relative_tolerance of each other.
    """
    if not values:
        return None
    if (
        isinstance(relative_tolerance, bool)
        or not isinstance(relative_tolerance, (int, float))
        or relative_tolerance < 0.0
        or relative_tolerance >= 1.0
    ):
        raise ValueError("relative_tolerance must be a number in [0, 1)")
    for value in values.values():
        if not _is_number(value):
            return None
    numbers = {name: float(value) for name, value in values.items()}
    if _within_tolerance(numbers, float(relative_tolerance)):
        return {name: 1.0 for name in numbers}
    low = min(numbers.values())
    high = max(numbers.values())
    span = high - low
    normalized: dict[str, float | None] = {}
    for name, value in numbers.items():
        scaled = (value - low) / span
        normalized[name] = scaled if higher_is_better else 1.0 - scaled
    return normalized


def recommend(
    strategy_metrics: Mapping[str, Mapping[str, float | None]],
    mode: str = "balanced",
    weights: Mapping[str, float] | None = None,
    strategy_order: tuple[str, ...] = (),
    tolerances: Mapping[str, float] | None = None,
) -> StrategyRecommendation:
    """Recommend a chunking strategy from measured metrics.

    Args:
        strategy_metrics: Mapping strategy -> metric -> value. Missing or
            None metrics are allowed.
        mode: "accuracy_first", "speed_first" or "balanced".
        weights: Optional custom weights for this mode. Defaults to
            DEFAULT_WEIGHTS[mode]. Values are normalized to sum to 1.
        strategy_order: Tie-break order. Strategies not in this order are
            added in the order they appear.

    Raises:
        RecommendationError: Unknown mode, invalid weights, fewer than one
            strategy, or no usable metrics.
    """
    if mode not in DEFAULT_WEIGHTS:
        raise RecommendationError(
            f"Unknown recommendation mode '{mode}'. "
            f"Use one of: {', '.join(RECOMMENDATION_MODES)}"
        )
    if not strategy_metrics:
        raise RecommendationError("strategy_metrics must not be empty")

    order: list[str] = [name for name in strategy_order if name in strategy_metrics]
    for name in strategy_metrics:
        if name not in order:
            order.append(name)
    if len(order) < 1:
        raise RecommendationError("no strategies to compare")

    chosen_weights = _validate_weights(
        weights if weights is not None else DEFAULT_WEIGHTS[mode], mode
    )

    raw: dict[str, dict] = {
        strategy: dict(strategy_metrics.get(strategy, {})) for strategy in order
    }

    custom_tolerances = dict(tolerances or {})
    for metric in custom_tolerances:
        if metric not in METRIC_DIRECTIONS:
            raise RecommendationError(f"unknown metric '{metric}' in tolerances")

    normalized: dict[str, dict[str, float | None]] = {s: {} for s in order}
    skipped_missing: list[str] = []
    used_weights: dict[str, float] = {}
    tolerances_used: dict[str, float] = {}
    equal_within_tolerance: list[str] = []

    for metric, weight in chosen_weights.items():
        values = {s: raw[s].get(metric) for s in order}
        if any(not _is_number(value) for value in values.values()):
            skipped_missing.append(metric)
            for strategy in order:
                normalized[strategy][metric] = None
            continue
        tolerance = float(
            custom_tolerances.get(metric, DEFAULT_TOLERANCES.get(metric, 0.0))
        )
        numbers = {s: float(values[s]) for s in order}
        collapsed = _within_tolerance(numbers, tolerance)
        scaled = normalize_metric(
            values, METRIC_DIRECTIONS[metric] > 0, relative_tolerance=tolerance
        )
        for strategy in order:
            normalized[strategy][metric] = round(scaled[strategy], 6)
        used_weights[metric] = weight
        tolerances_used[metric] = tolerance
        if collapsed:
            equal_within_tolerance.append(metric)

    if not used_weights:
        raise RecommendationError(
            "No usable metrics for recommendation. All weighted metrics are "
            "missing or invalid: " + ", ".join(chosen_weights)
        )

    weight_total = sum(used_weights.values())
    used_weights = {m: round(w / weight_total, 6) for m, w in used_weights.items()}

    scores: dict[str, float] = {}
    for strategy in order:
        score = 0.0
        for metric, weight in used_weights.items():
            score += weight * normalized[strategy][metric]
        scores[strategy] = round(score, 6)

    # Sort by score (highest first). Ties keep the given strategy order.
    ranking = sorted(order, key=lambda name: (-scores[name], order.index(name)))
    best = ranking[0]
    tie = len(ranking) > 1 and scores[ranking[1]] == scores[best]

    def format_value(value) -> str:
        if isinstance(value, float):
            return f"{round(value, 4)}"
        return f"{value}"

    reasons: list[str] = []
    reasons.append(
        f"Mode '{mode}' uses weighted normalized metrics: "
        + ", ".join(f"{m}={w:.2f}" for m, w in used_weights.items())
    )
    reasons.append(
        f"'{best}' has the highest weighted score ({scores[best]:.4f}) "
        f"of {len(order)} strategies."
    )
    for metric, weight in used_weights.items():
        values = {s: raw[s].get(metric) for s in order}
        direction = "highest" if METRIC_DIRECTIONS[metric] > 0 else "lowest"
        normalized_value = normalized[best][metric]
        contribution = weight * normalized_value
        if metric in equal_within_tolerance:
            reasons.append(
                f"{metric}: values differ by less than the "
                f"{round(tolerances_used[metric] * 100, 1)}% tolerance, so all "
                f"strategies are treated as equal (normalized 1.0, "
                f"contribution {contribution:.3f} for '{best}')."
            )
            continue
        best_value = (
            max(values.values())
            if METRIC_DIRECTIONS[metric] > 0
            else min(values.values())
        )
        winners = [s for s in order if values[s] == best_value]
        best_text = format_value(best_value)
        if best in winners:
            reasons.append(
                f"{metric}: '{best}' has the {direction} value ({best_text}); "
                f"normalized {normalized_value:.3f}, weight {weight:.2f}, "
                f"contribution {contribution:.3f}."
            )
        else:
            reasons.append(
                f"{metric}: {direction} value is {best_text} "
                f"({', '.join(winners)}); '{best}' has "
                f"{format_value(values[best])}, normalized "
                f"{normalized_value:.3f}, weight {weight:.2f}, contribution "
                f"{contribution:.3f}."
            )
    if tie:
        reasons.append(
            f"Top scores are tied between {', '.join(s for s in ranking if scores[s] == scores[best])}. "
            f"'{best}' is selected by the fixed strategy order."
        )
    for strategy in ranking[1:]:
        reasons.append(
            f"'{strategy}' ranks lower with score {scores[strategy]:.4f}."
        )

    limitations: list[str] = [
        "The recommendation uses a small sample document set and only the "
        "measured results of this collection. It is not proof that a strategy "
        "is the fastest or most accurate choice for every collection.",
        "Scores depend on the chosen metric weights and on min-max "
        "normalization within the compared strategies.",
        "Time and storage metrics use a relative tolerance (default 5%); "
        "values within the tolerance are treated as equal.",
        "Average similarity scores are diagnostic only and are not used.",
    ]
    if equal_within_tolerance:
        reasons.append(
            "Values within tolerance and treated as equal: "
            + ", ".join(equal_within_tolerance)
            + "."
        )
    if skipped_missing:
        limitations.append(
            "Metrics skipped because a value was missing or invalid: "
            + ", ".join(skipped_missing)
            + ". Remaining weights were rescaled to sum to 1."
        )
    if tie:
        limitations.append(
            "A score tie was broken by the fixed strategy order "
            f"({', '.join(order)})."
        )

    return StrategyRecommendation(
        mode=mode,
        recommended_strategy=best,
        ranking=ranking,
        scores=scores,
        weights_used=used_weights,
        normalized_metrics=normalized,
        raw_metrics=raw,
        reasons=reasons,
        limitations=limitations,
        tie=tie,
        tolerances_used=tolerances_used,
        equal_within_tolerance=equal_within_tolerance,
    )


def recommend_all_modes(
    strategy_metrics: Mapping[str, Mapping[str, float | None]],
    weights: Mapping[str, Mapping[str, float]] | None = None,
    strategy_order: tuple[str, ...] = ("fixed", "recursive", "semantic"),
    tolerances: Mapping[str, float] | None = None,
) -> dict[str, StrategyRecommendation]:
    """Run all three recommendation modes on the same metrics."""
    custom = weights or {}
    return {
        mode: recommend(
            strategy_metrics,
            mode=mode,
            weights=custom.get(mode),
            strategy_order=strategy_order,
            tolerances=tolerances,
        )
        for mode in RECOMMENDATION_MODES
    }


__all__ = [
    "DEFAULT_TOLERANCES",
    "DEFAULT_WEIGHTS",
    "DIAGNOSTIC_ONLY_METRICS",
    "METRIC_DIRECTIONS",
    "RECOMMENDATION_MODES",
    "RecommendationError",
    "StrategyRecommendation",
    "normalize_metric",
    "recommend",
    "recommend_all_modes",
]
