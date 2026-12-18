"""Recommendation package for DocuMind AI (Phase 5)."""

from documind.recommendation.recommender import (
    DEFAULT_TOLERANCES,
    DEFAULT_WEIGHTS,
    METRIC_DIRECTIONS,
    RECOMMENDATION_MODES,
    RecommendationError,
    StrategyRecommendation,
    normalize_metric,
    recommend,
    recommend_all_modes,
)

__all__ = [
    "DEFAULT_TOLERANCES",
    "DEFAULT_WEIGHTS",
    "METRIC_DIRECTIONS",
    "RECOMMENDATION_MODES",
    "RecommendationError",
    "StrategyRecommendation",
    "normalize_metric",
    "recommend",
    "recommend_all_modes",
]
