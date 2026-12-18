"""Evaluation report building, JSON/CSV export and table formatting."""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

from documind.evaluation.dataset import EvaluationDataset
from documind.evaluation.evaluator import StrategyEvaluation
from documind.recommendation.recommender import StrategyRecommendation

CSV_COLUMNS = [
    "strategy",
    "strategy_label",
    "chunk_count",
    "average_chunk_size",
    "min_chunk_size",
    "max_chunk_size",
    "hit_rate@1",
    "hit_rate@3",
    "hit_rate@5",
    "mrr",
    "precision@1",
    "precision@3",
    "precision@5",
    "recall@1",
    "recall@3",
    "recall@5",
    "avg_similarity",
    "direct_hit_rate@1",
    "direct_mrr",
    "direct_recall@5",
    "paraphrased_hit_rate@1",
    "paraphrased_mrr",
    "paraphrased_recall@5",
    "chunking_seconds",
    "embedding_seconds",
    "index_build_seconds",
    "avg_retrieval_latency_ms",
    "median_retrieval_latency_ms",
    "index_storage_bytes",
    "embedding_backend",
    "embedding_id",
    "vector_store_backend",
]


def _round_metrics(metrics: dict | None) -> dict | None:
    if metrics is None:
        return None
    rounded = {}
    for key, value in metrics.items():
        if isinstance(value, float):
            rounded[key] = round(value, 6)
        else:
            rounded[key] = value
    return rounded


def build_recommendation_input(
    evaluations: dict[str, StrategyEvaluation],
) -> dict[str, dict]:
    """Collect measured values used by the recommendation engine."""
    data: dict[str, dict] = {}
    for strategy, evaluation in evaluations.items():
        metrics = evaluation.metrics
        performance = evaluation.performance
        raw = {
            "mrr": metrics.get("mrr"),
            "hit_rate@1": metrics.get("hit_rate@1"),
            "hit_rate@3": metrics.get("hit_rate@3"),
            "hit_rate@5": metrics.get("hit_rate@5"),
            "avg_retrieval_latency_ms": performance.get("avg_retrieval_latency_ms"),
            "chunking_seconds": performance.get("chunking_seconds"),
            "embedding_seconds": performance.get("embedding_seconds"),
            "index_build_seconds": performance.get("index_build_seconds"),
            "index_storage_bytes": performance.get("index_storage_bytes"),
        }
        data[strategy] = {
            key: (round(value, 6) if isinstance(value, float) else value)
            for key, value in raw.items()
        }
    return data


def build_report(
    dataset: EvaluationDataset,
    evaluations: dict[str, StrategyEvaluation],
    recommendations: dict[str, StrategyRecommendation],
    metadata: dict,
) -> dict:
    """Build a JSON-safe report dictionary from measured results."""
    report = {
        "metadata": dict(metadata),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": {
            "version": dataset.version,
            "description": dataset.description,
            "answerable_count": dataset.answerable_count,
            "unanswerable_count": dataset.unanswerable_count,
            "category_counts": dataset.category_counts(),
            "question_type_counts": dataset.question_type_counts(),
            "documents": list(dataset.documents),
        },
        "strategies": {},
        "recommendations": {},
    }
    for strategy, evaluation in evaluations.items():
        evaluation_dict = evaluation.to_dict()
        evaluation_dict["metrics"] = _round_metrics(evaluation_dict["metrics"])
        evaluation_dict["metrics_direct"] = _round_metrics(evaluation_dict["metrics_direct"])
        evaluation_dict["metrics_paraphrased"] = _round_metrics(
            evaluation_dict["metrics_paraphrased"]
        )
        report["strategies"][strategy] = evaluation_dict

    for mode, recommendation in recommendations.items():
        report["recommendations"][mode] = recommendation.to_dict()

    report["recommendation_input"] = build_recommendation_input(evaluations)
    return report


def comparison_rows(report: dict) -> list[dict]:
    """Return one plain CSV row per strategy from a report dictionary."""
    rows: list[dict] = []
    for strategy, data in report.get("strategies", {}).items():
        metrics = data.get("metrics") or {}
        direct = data.get("metrics_direct") or {}
        paraphrased = data.get("metrics_paraphrased") or {}
        performance = data.get("performance") or {}
        rows.append(
            {
                "strategy": strategy,
                "strategy_label": data.get("strategy_label", strategy),
                "chunk_count": performance.get("chunk_count"),
                "average_chunk_size": performance.get("average_chunk_size"),
                "min_chunk_size": performance.get("min_chunk_size"),
                "max_chunk_size": performance.get("max_chunk_size"),
                "hit_rate@1": metrics.get("hit_rate@1"),
                "hit_rate@3": metrics.get("hit_rate@3"),
                "hit_rate@5": metrics.get("hit_rate@5"),
                "mrr": metrics.get("mrr"),
                "precision@1": metrics.get("precision@1"),
                "precision@3": metrics.get("precision@3"),
                "precision@5": metrics.get("precision@5"),
                "recall@1": metrics.get("recall@1"),
                "recall@3": metrics.get("recall@3"),
                "recall@5": metrics.get("recall@5"),
                "avg_similarity": metrics.get("avg_similarity"),
                "direct_hit_rate@1": direct.get("hit_rate@1"),
                "direct_mrr": direct.get("mrr"),
                "direct_recall@5": direct.get("recall@5"),
                "paraphrased_hit_rate@1": paraphrased.get("hit_rate@1"),
                "paraphrased_mrr": paraphrased.get("mrr"),
                "paraphrased_recall@5": paraphrased.get("recall@5"),
                "chunking_seconds": performance.get("chunking_seconds"),
                "embedding_seconds": performance.get("embedding_seconds"),
                "index_build_seconds": performance.get("index_build_seconds"),
                "avg_retrieval_latency_ms": performance.get("avg_retrieval_latency_ms"),
                "median_retrieval_latency_ms": performance.get(
                    "median_retrieval_latency_ms"
                ),
                "index_storage_bytes": performance.get("index_storage_bytes"),
                "embedding_backend": data.get("embedding_backend"),
                "embedding_id": data.get("embedding_id"),
                "vector_store_backend": data.get("vector_store_backend"),
            }
        )
    return rows


def write_reports(
    report: dict,
    output_dir: str | Path,
    json_name: str = "evaluation_report.json",
    csv_name: str = "metrics_comparison.csv",
) -> dict[str, str]:
    """Write the JSON report and the CSV comparison table. Returns paths."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)
    json_path = folder / json_name
    csv_path = folder / csv_name

    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in comparison_rows(report):
            writer.writerow(row)
    return {"json": str(json_path), "csv": str(csv_path)}


def _format_value(value) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def format_comparison_table(report: dict) -> str:
    """Return a readable text table of the strategy comparison."""
    columns = [
        ("Strategy", "strategy"),
        ("Hit@1", "hit_rate@1"),
        ("Hit@3", "hit_rate@3"),
        ("Hit@5", "hit_rate@5"),
        ("MRR", "mrr"),
        ("P@5", "precision@5"),
        ("R@5", "recall@5"),
        ("AvgSim", "avg_similarity"),
        ("Chunks", "chunk_count"),
        ("AvgSize", "average_chunk_size"),
        ("ChunkS", "chunking_seconds"),
        ("EmbedS", "embedding_seconds"),
        ("IndexS", "index_build_seconds"),
        ("LatMs", "median_retrieval_latency_ms"),
        ("StoreKB", "index_storage_bytes"),
    ]
    rows = comparison_rows(report)
    table: list[list[str]] = []
    for row in rows:
        line: list[str] = []
        for _, key in columns:
            value = row.get(key)
            if key == "index_storage_bytes" and value is not None:
                value = round(value / 1024.0, 1)
            elif key in ("chunking_seconds", "embedding_seconds", "index_build_seconds"):
                value = None if value is None else round(float(value), 3)
            elif key == "median_retrieval_latency_ms":
                value = None if value is None else round(float(value), 2)
            elif key == "average_chunk_size":
                value = None if value is None else round(float(value), 1)
            line.append(_format_value(value))
        table.append(line)

    headers = [title for title, _ in columns]
    widths = [len(header) for header in headers]
    for line in table:
        for index, cell in enumerate(line):
            widths[index] = max(widths[index], len(cell))

    def format_line(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    separator = "-+-".join("-" * width for width in widths)
    output = [format_line(headers), separator] + [format_line(line) for line in table]
    return "\n".join(output)


__all__ = [
    "CSV_COLUMNS",
    "build_recommendation_input",
    "build_report",
    "comparison_rows",
    "format_comparison_table",
    "write_reports",
]
