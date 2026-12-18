"""Phase 5 tests: metric normalization and recommendation modes."""

import pytest

from documind.recommendation import (
    DEFAULT_WEIGHTS,
    RECOMMENDATION_MODES,
    RecommendationError,
    normalize_metric,
    recommend,
    recommend_all_modes,
)


def base_metrics():
    return {
        "fixed": {
            "mrr": 0.90,
            "hit_rate@1": 0.90,
            "hit_rate@5": 1.0,
            "avg_retrieval_latency_ms": 5.0,
            "chunking_seconds": 0.001,
            "embedding_seconds": 1.0,
            "index_storage_bytes": 1000,
        },
        "recursive": {
            "mrr": 0.80,
            "hit_rate@1": 0.80,
            "hit_rate@5": 1.0,
            "avg_retrieval_latency_ms": 4.0,
            "chunking_seconds": 0.002,
            "embedding_seconds": 1.2,
            "index_storage_bytes": 1200,
        },
        "semantic": {
            "mrr": 0.70,
            "hit_rate@1": 0.60,
            "hit_rate@5": 0.90,
            "avg_retrieval_latency_ms": 6.0,
            "chunking_seconds": 2.0,
            "embedding_seconds": 1.5,
            "index_storage_bytes": 1800,
        },
    }


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def test_normalize_metric_higher_and_lower_is_better():
    values = {"a": 10, "b": 20, "c": 30}
    assert normalize_metric(values, higher_is_better=True) == {
        "a": 0.0,
        "b": 0.5,
        "c": 1.0,
    }
    assert normalize_metric(values, higher_is_better=False) == {
        "a": 1.0,
        "b": 0.5,
        "c": 0.0,
    }


def test_normalize_metric_identical_and_zero_values():
    assert normalize_metric({"a": 5, "b": 5}, True) == {"a": 1.0, "b": 1.0}
    assert normalize_metric({"a": 0, "b": 0}, False) == {"a": 1.0, "b": 1.0}
    assert normalize_metric({"a": 0, "b": 10}, True) == {"a": 0.0, "b": 1.0}
    assert normalize_metric({"a": 0, "b": 10}, False) == {"a": 1.0, "b": 0.0}


def test_normalize_metric_handles_missing_and_invalid_values():
    assert normalize_metric({"a": 1, "b": None}, True) is None
    assert normalize_metric({"a": 1}, True) == {"a": 1.0}
    assert normalize_metric({"a": float("nan"), "b": 1}, True) is None
    assert normalize_metric({"a": True, "b": 1}, True) is None
    assert normalize_metric({}, True) is None


# ---------------------------------------------------------------------------
# Recommendation modes
# ---------------------------------------------------------------------------

def test_accuracy_first_picks_best_retrieval_quality():
    rec = recommend(base_metrics(), mode="accuracy_first")
    assert rec.recommended_strategy == "fixed"
    assert rec.ranking[0] == "fixed"
    assert rec.scores["fixed"] == pytest.approx(1.0)
    assert rec.scores["recursive"] < rec.scores["fixed"]
    assert rec.scores["semantic"] < rec.scores["recursive"]
    assert rec.weights_used == {"mrr": 0.4, "hit_rate@1": 0.3, "hit_rate@5": 0.3}
    assert not rec.tie
    assert any("highest weighted score" in reason for reason in rec.reasons)
    assert any("small sample" in limitation.lower() for limitation in rec.limitations)


def test_accuracy_first_does_not_hardcode_semantic():
    metrics = base_metrics()
    metrics["fixed"].update({"mrr": 0.5, "hit_rate@1": 0.5, "hit_rate@5": 0.8})
    metrics["recursive"].update({"mrr": 0.6, "hit_rate@1": 0.6, "hit_rate@5": 0.8})
    metrics["semantic"].update({"mrr": 1.0, "hit_rate@1": 1.0, "hit_rate@5": 1.0})
    rec = recommend(metrics, mode="accuracy_first")
    assert rec.recommended_strategy == "semantic"

    # Now make semantic clearly worse; it must not win.
    metrics["semantic"].update({"mrr": 0.1, "hit_rate@1": 0.1, "hit_rate@5": 0.2})
    rec = recommend(metrics, mode="accuracy_first")
    assert rec.recommended_strategy == "recursive"


def test_speed_first_prefers_low_latency_with_quality_considered():
    metrics = {
        "slow_but_accurate": {
            "mrr": 1.0,
            "avg_retrieval_latency_ms": 30.0,
            "embedding_seconds": 2.0,
            "chunking_seconds": 2.0,
        },
        "fast_and_good": {
            "mrr": 0.9,
            "avg_retrieval_latency_ms": 5.0,
            "embedding_seconds": 1.0,
            "chunking_seconds": 0.5,
        },
        "fast_but_poor": {
            "mrr": 0.1,
            "avg_retrieval_latency_ms": 4.0,
            "embedding_seconds": 1.0,
            "chunking_seconds": 0.5,
        },
    }
    rec = recommend(metrics, mode="speed_first")
    assert rec.recommended_strategy == "fast_and_good"
    assert rec.ranking[0] == "fast_and_good"
    # Latency has the largest weight in this mode.
    assert rec.weights_used["avg_retrieval_latency_ms"] == pytest.approx(0.5)
    assert rec.weights_used["mrr"] == pytest.approx(0.2)


def test_balanced_mode_matches_manual_weighted_calculation():
    metrics = {
        "a": {
            "mrr": 1.0,
            "hit_rate@5": 1.0,
            "avg_retrieval_latency_ms": 20.0,
            "embedding_seconds": 2.0,
            "chunking_seconds": 2.0,
            "index_storage_bytes": 2000,
        },
        "b": {
            "mrr": 0.5,
            "hit_rate@5": 1.0,
            "avg_retrieval_latency_ms": 10.0,
            "embedding_seconds": 1.0,
            "chunking_seconds": 1.0,
            "index_storage_bytes": 1000,
        },
    }
    rec = recommend(metrics, mode="balanced")
    # a: 0.25*1 + 0.15*1 + 0 + 0 + 0 + 0 = 0.40
    # b: 0.25*0 + 0.15*1 + 0.25*1 + 0.12*1 + 0.08*1 + 0.15*1 = 0.75
    assert rec.scores["a"] == pytest.approx(0.40)
    assert rec.scores["b"] == pytest.approx(0.75)
    assert rec.recommended_strategy == "b"
    assert rec.weights_used == pytest.approx(
        {
            "mrr": 0.25,
            "hit_rate@5": 0.15,
            "avg_retrieval_latency_ms": 0.25,
            "embedding_seconds": 0.12,
            "chunking_seconds": 0.08,
            "index_storage_bytes": 0.15,
        }
    )


def test_identical_metrics_tie_breaks_by_strategy_order():
    same = {"mrr": 0.8, "hit_rate@1": 0.8, "hit_rate@5": 1.0}
    metrics = {name: dict(same) for name in ("fixed", "recursive", "semantic")}
    rec = recommend(metrics, mode="accuracy_first", strategy_order=("fixed", "recursive", "semantic"))
    assert rec.tie is True
    assert rec.recommended_strategy == "fixed"
    assert len({rec.scores[s] for s in metrics}) == 1
    assert any("tied" in reason.lower() for reason in rec.reasons)
    assert any("tie" in limitation.lower() for limitation in rec.limitations)

    # A different order must change the tie winner; semantic is not special.
    rec2 = recommend(
        metrics,
        mode="accuracy_first",
        strategy_order=("semantic", "recursive", "fixed"),
    )
    assert rec2.recommended_strategy == "semantic"
    assert rec2.tie is True


def test_tie_at_second_place_does_not_mark_winner_tie():
    metrics = {
        "fixed": {"mrr": 1.0, "hit_rate@1": 1.0, "hit_rate@5": 1.0},
        "recursive": {"mrr": 0.5, "hit_rate@1": 0.5, "hit_rate@5": 0.5},
        "semantic": {"mrr": 0.5, "hit_rate@1": 0.5, "hit_rate@5": 0.5},
    }
    rec = recommend(metrics, mode="accuracy_first")
    assert rec.recommended_strategy == "fixed"
    assert rec.tie is False


def test_missing_metrics_are_skipped_and_weights_rescaled():
    metrics = {
        "fixed": {"mrr": 1.0, "hit_rate@1": 1.0, "hit_rate@5": 1.0, "embedding_seconds": None},
        "recursive": {"mrr": 0.5, "hit_rate@1": 0.5, "hit_rate@5": 0.5, "embedding_seconds": 1.0},
    }
    rec = recommend(metrics, mode="balanced")
    assert "embedding_seconds" in rec.normalized_metrics["fixed"]
    assert rec.normalized_metrics["fixed"]["embedding_seconds"] is None
    assert "embedding_seconds" not in rec.weights_used
    assert sum(rec.weights_used.values()) == pytest.approx(1.0, abs=1e-4)
    assert any("skipped" in limitation.lower() for limitation in rec.limitations)
    assert rec.recommended_strategy in ("fixed", "recursive")


def test_missing_metrics_for_all_strategies_are_skipped_safely():
    metrics = {
        "fixed": {"mrr": 0.8, "embedding_seconds": None},
        "recursive": {"mrr": 0.6, "embedding_seconds": 1.0},
        "semantic": {"mrr": 0.9, "embedding_seconds": 2.0},
    }
    rec = recommend(metrics, mode="speed_first")
    # Only mrr and embedding_seconds are in speed_first weights and usable? No:
    # avg_retrieval_latency_ms and chunking_seconds are missing everywhere.
    assert "mrr" in rec.weights_used
    assert "avg_retrieval_latency_ms" not in rec.weights_used
    assert "chunking_seconds" not in rec.weights_used
    assert rec.recommended_strategy == "semantic"
    assert rec.scores["semantic"] == pytest.approx(1.0)


def test_all_metrics_missing_raises():
    metrics = {"fixed": {}, "recursive": {}}
    with pytest.raises(RecommendationError, match="No usable metrics"):
        recommend(metrics, mode="accuracy_first")
    metrics_none = {"fixed": {"mrr": None}, "recursive": {"mrr": None}}
    with pytest.raises(RecommendationError, match="No usable metrics"):
        recommend(metrics_none, mode="accuracy_first")


def test_zero_values_are_handled():
    metrics = {
        "a": {"mrr": 0.0, "hit_rate@1": 0.0, "hit_rate@5": 0.0},
        "b": {"mrr": 0.0, "hit_rate@1": 0.0, "hit_rate@5": 0.0},
    }
    rec = recommend(metrics, mode="accuracy_first")
    assert rec.tie is True
    assert rec.recommended_strategy == "a"

    latency_metrics = {
        "a": {"mrr": 0.5, "avg_retrieval_latency_ms": 10.0, "embedding_seconds": 1.0, "chunking_seconds": 1.0},
        "b": {"mrr": 0.5, "avg_retrieval_latency_ms": 0.0, "embedding_seconds": 1.0, "chunking_seconds": 1.0},
    }
    rec = recommend(latency_metrics, mode="speed_first")
    assert rec.recommended_strategy == "b"
    assert rec.normalized_metrics["b"]["avg_retrieval_latency_ms"] == 1.0
    assert rec.normalized_metrics["a"]["avg_retrieval_latency_ms"] == 0.0


def test_custom_weights_are_normalized_and_zero_weights_ignored():
    metrics = base_metrics()
    rec = recommend(
        metrics,
        mode="balanced",
        weights={"mrr": 2.0, "hit_rate@1": 0.0, "avg_retrieval_latency_ms": 2.0},
    )
    assert rec.weights_used == {"mrr": 0.5, "avg_retrieval_latency_ms": 0.5}
    assert "hit_rate@1" not in rec.weights_used


def test_invalid_recommendation_inputs_raise():
    metrics = base_metrics()
    with pytest.raises(RecommendationError, match="Unknown recommendation mode"):
        recommend(metrics, mode="magic")
    with pytest.raises(RecommendationError):
        recommend({}, mode="balanced")
    with pytest.raises(RecommendationError):
        recommend(metrics, mode="balanced", weights={})
    with pytest.raises(RecommendationError):
        recommend(metrics, mode="balanced", weights={"mrr": -1.0})
    with pytest.raises(RecommendationError):
        recommend(metrics, mode="balanced", weights={"mrr": 0.0})
    with pytest.raises(RecommendationError):
        recommend(metrics, mode="balanced", weights={"unknown": 1.0})
    with pytest.raises(RecommendationError, match="diagnostic only"):
        recommend(metrics, mode="balanced", weights={"avg_similarity": 1.0})
    with pytest.raises(RecommendationError):
        recommend(metrics, mode="balanced", weights={"mrr": "high"})
    with pytest.raises(RecommendationError):
        recommend(metrics, mode="balanced", weights={"mrr": True})


def test_diagnostic_similarity_metric_is_ignored():
    metrics = {
        "a": {"mrr": 0.8, "hit_rate@1": 0.8, "hit_rate@5": 1.0, "avg_similarity": 0.1},
        "b": {"mrr": 0.8, "hit_rate@1": 0.8, "hit_rate@5": 1.0, "avg_similarity": 0.9},
    }
    rec = recommend(metrics, mode="accuracy_first")
    assert rec.tie is True
    assert rec.recommended_strategy == "a"


def test_recommend_all_modes_returns_all_modes():
    recommendations = recommend_all_modes(base_metrics())
    assert set(recommendations) == set(RECOMMENDATION_MODES) == {
        "accuracy_first",
        "speed_first",
        "balanced",
    }
    for mode, rec in recommendations.items():
        assert rec.mode == mode
        assert rec.recommended_strategy in base_metrics()
        assert sum(rec.weights_used.values()) == pytest.approx(1.0, abs=1e-3)
        assert DEFAULT_WEIGHTS[mode]  # documented default weights exist
        as_dict = rec.to_dict()
        assert as_dict["mode"] == mode
        assert as_dict["recommended_strategy"] == rec.recommended_strategy


# ---------------------------------------------------------------------------
# Phase 6: tolerance-aware normalization and truthful explanations
# ---------------------------------------------------------------------------

def test_normalize_metric_relative_tolerance_treats_close_values_as_equal():
    from documind.recommendation import DEFAULT_TOLERANCES

    assert DEFAULT_TOLERANCES["mrr"] == 0.0
    assert DEFAULT_TOLERANCES["avg_retrieval_latency_ms"] > 0.0
    # 1% spread with 5% tolerance is not a real difference.
    close = {"a": 10.0, "b": 10.1, "c": 10.2}
    assert normalize_metric(close, higher_is_better=False, relative_tolerance=0.05) == {
        "a": 1.0,
        "b": 1.0,
        "c": 1.0,
    }
    # Without tolerance the same values get different scores.
    strict = normalize_metric(close, higher_is_better=False, relative_tolerance=0.0)
    assert strict == {"a": 1.0, "b": 0.5, "c": 0.0}
    # A large spread still differentiates with tolerance.
    spread = {"a": 10.0, "b": 15.0, "c": 20.0}
    assert normalize_metric(spread, higher_is_better=False, relative_tolerance=0.05) == {
        "a": 1.0,
        "b": 0.5,
        "c": 0.0,
    }


def test_tolerance_collapses_tiny_latency_noise_but_not_quality():
    metrics = base_metrics()
    # Make quality equal and latencies nearly equal.
    for strategy in metrics:
        metrics[strategy].update(
            {"mrr": 0.8, "hit_rate@1": 0.8, "hit_rate@5": 1.0}
        )
    metrics["fixed"]["avg_retrieval_latency_ms"] = 10.0
    metrics["recursive"]["avg_retrieval_latency_ms"] = 10.1
    metrics["semantic"]["avg_retrieval_latency_ms"] = 10.2
    metrics["recursive"]["chunking_seconds"] = 0.002
    metrics["fixed"]["chunking_seconds"] = 0.002
    metrics["semantic"]["chunking_seconds"] = 0.002
    metrics["recursive"]["embedding_seconds"] = 1.0
    metrics["fixed"]["embedding_seconds"] = 1.0
    metrics["semantic"]["embedding_seconds"] = 1.0
    metrics["recursive"]["index_storage_bytes"] = 1000
    metrics["fixed"]["index_storage_bytes"] = 1000
    metrics["semantic"]["index_storage_bytes"] = 1000

    rec = recommend(metrics, mode="balanced")
    # Tiny latency noise must not pick a winner.
    assert rec.tie is True
    # equal_within_tolerance lists the metrics whose spread is folded away.
    assert "avg_retrieval_latency_ms" in rec.equal_within_tolerance
    assert rec.recommended_strategy == "fixed"  # strategy order tie-break
    assert rec.normalized_metrics["fixed"]["avg_retrieval_latency_ms"] == 1.0
    assert rec.normalized_metrics["recursive"]["avg_retrieval_latency_ms"] == 1.0
    assert rec.normalized_metrics["semantic"]["avg_retrieval_latency_ms"] == 1.0

    # A real quality difference still wins.
    metrics["semantic"]["mrr"] = 0.95
    metrics["semantic"]["hit_rate@1"] = 0.95
    rec2 = recommend(metrics, mode="accuracy_first")
    assert rec2.tie is False
    assert rec2.recommended_strategy == "semantic"


def test_explanations_show_contributions_and_do_not_claim_universal_speed():
    metrics = base_metrics()
    # semantic is slowest; fixed is fastest. Check speed_first reasons.
    rec = recommend(metrics, mode="speed_first")
    joined = " ".join(rec.reasons).lower()
    # Reasons must show weighted contributions for the winner.
    assert "contribution" in joined or "weighted" in joined
    assert "fastest" not in joined
    assert "always" not in joined
    assert rec.tolerances_used != {}
    data = rec.to_dict()
    assert data["tolerances_used"] == rec.tolerances_used
    assert data["equal_within_tolerance"] == rec.equal_within_tolerance
    # The winner of speed_first must be a real leader, not a fixed name.
    assert rec.recommended_strategy == rec.ranking[0]
