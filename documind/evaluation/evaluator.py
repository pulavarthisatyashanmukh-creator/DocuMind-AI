"""Evaluation engine for DocuMind AI (Phase 5).

Compares chunking strategies under comparable conditions:
    - same documents and evaluation questions,
    - same embedding model and vector store backend,
    - same chunk_size and overlap.

Model initialization time is measured separately from steady-state
processing. Repeated timing runs are used for chunking, embedding and index
creation. Query embeddings are cached per unique question and shared by all
strategies, so retrieval latency = measured query embedding time + vector
search time.
"""

import statistics
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from documind.chunking.base import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from documind.embeddings.embedder import EmbeddingModel
from documind.evaluation.dataset import (
    EvaluationDataset,
    ResolvedEvidence,
    resolve_dataset_evidence,
)
from documind.evaluation.matching import (
    DEFAULT_OVERLAP_THRESHOLD,
    chunk_matches_evidence,
    overlap_ratio,
)
from documind.evaluation.metrics import (
    DEFAULT_K_VALUES,
    QuestionMatch,
    compute_metrics,
    mean,
    median,
)
from documind.pipeline import RAGPipeline, SUPPORTED_STRATEGIES, build_chunker
from documind.vectorstore import create_vector_store

TIMING_METHODOLOGY = (
    "Chunking, chunk embedding and index creation use the median of repeated "
    "timing runs on CPU. Model initialization is measured once and reported "
    "separately. Query embeddings are cached per unique question and shared "
    "by all strategies. Retrieval latency per question = measured query "
    "embedding time + time of one vector store search. Responses use an index "
    "built once per strategy and reused for every question."
)


@dataclass
class StrategyEvaluation:
    """Evaluation results for one chunking strategy."""

    strategy: str
    strategy_label: str
    embedding_backend: str
    embedding_id: str
    vector_store_backend: str
    k_values: tuple[int, ...]
    metrics: dict
    metrics_direct: dict | None
    metrics_paraphrased: dict | None
    performance: dict
    unanswerable: dict
    question_results: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "strategy_label": self.strategy_label,
            "embedding_backend": self.embedding_backend,
            "embedding_id": self.embedding_id,
            "vector_store_backend": self.vector_store_backend,
            "k_values": list(self.k_values),
            "metrics": self.metrics,
            "metrics_direct": self.metrics_direct,
            "metrics_paraphrased": self.metrics_paraphrased,
            "performance": self.performance,
            "unanswerable": self.unanswerable,
            "question_results": self.question_results,
        }


def folder_size_bytes(path: str | Path) -> int:
    """Return the total size of all files in a folder, in bytes."""
    folder = Path(path)
    if not folder.is_dir():
        return 0
    return sum(
        item.stat().st_size for item in folder.rglob("*") if item.is_file()
    )


def _query_vector(model: EmbeddingModel, query: str, cache: dict):
    """Return (vector, embedding_seconds) from a per-process query cache."""
    if query not in cache:
        start = time.perf_counter()
        vector = model.embed_query(query)
        elapsed = time.perf_counter() - start
        cache[query] = (vector, elapsed)
    return cache[query]


def benchmark_indexing(
    documents,
    strategies=SUPPORTED_STRATEGIES,
    embedding_model: EmbeddingModel | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    store_backend: str = "auto",
    runs: int = 3,
) -> dict[str, dict]:
    """Measure chunking, embedding and index creation times over several runs.

    Returns:
        Mapping strategy -> timing dictionary with medians, individual run
        values, chunk statistics and the index storage size in bytes.
    """
    if isinstance(runs, bool) or not isinstance(runs, int) or runs <= 0:
        raise ValueError("runs must be a positive integer")
    model = embedding_model or EmbeddingModel(backend="auto")
    docs = list(documents)
    results: dict[str, dict] = {}

    for strategy in strategies:
        chunk_runs: list[float] = []
        embed_runs: list[float] = []
        build_runs: list[float] = []
        last_chunks = []
        last_store = None

        for _ in range(runs):
            chunker = build_chunker(
                strategy,
                chunk_size=chunk_size,
                overlap=overlap,
                embedder=model.embedder,
            )
            start = time.perf_counter()
            chunking_result = chunker.chunk_documents(docs)
            chunk_runs.append(time.perf_counter() - start)

            start = time.perf_counter()
            vectors = model.embed_chunks(chunking_result.chunks)
            embed_runs.append(time.perf_counter() - start)

            start = time.perf_counter()
            store = create_vector_store(
                vectors,
                chunking_result.chunks,
                embedding_config=model.config.to_dict(),
                chunking_config={
                    "strategy": chunker.strategy_name,
                    "chunk_size": chunker.chunk_size,
                    "overlap": chunker.overlap,
                },
                backend=store_backend,
                dimension=model.dimension,
            )
            build_runs.append(time.perf_counter() - start)
            last_chunks = chunking_result.chunks
            last_store = store

        sizes = [len(chunk.text) for chunk in last_chunks]
        results[strategy] = {
            "timing_runs": runs,
            "chunking_seconds": round(median(chunk_runs), 6),
            "embedding_seconds": round(median(embed_runs), 6),
            "index_build_seconds": round(median(build_runs), 6),
            "chunking_runs_seconds": [round(v, 6) for v in chunk_runs],
            "embedding_runs_seconds": [round(v, 6) for v in embed_runs],
            "index_build_runs_seconds": [round(v, 6) for v in build_runs],
            "chunk_count": len(last_chunks),
            "average_chunk_size": round(mean(sizes), 2) if sizes else 0.0,
            "min_chunk_size": min(sizes) if sizes else 0,
            "max_chunk_size": max(sizes) if sizes else 0,
            "index_storage_bytes": (
                _measure_store_size(last_store) if last_store is not None else None
            ),
        }
    return results


def _measure_store_size(store) -> int:
    """Save a store to a temporary folder and return the folder size."""
    with tempfile.TemporaryDirectory() as temp_dir:
        folder = store.save(Path(temp_dir) / "index")
        return folder_size_bytes(folder)


def evaluate_pipeline(
    pipeline: RAGPipeline,
    dataset: EvaluationDataset,
    documents,
    top_k: int = 5,
    k_values: tuple[int, ...] = DEFAULT_K_VALUES,
    timing_runs: int = 2,
    index_timings: dict[str, dict] | None = None,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    resolved_evidence: dict[str, ResolvedEvidence] | None = None,
) -> dict[str, StrategyEvaluation]:
    """Evaluate every indexed strategy in the pipeline on the dataset.

    Raises:
        ValueError: No answerable questions or invalid evaluation settings.
        DatasetValidationError: Evidence does not match the documents.
        KeyError: The pipeline has no index for a strategy.
    """
    if isinstance(timing_runs, bool) or not isinstance(timing_runs, int) or timing_runs <= 0:
        raise ValueError("timing_runs must be a positive integer")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    ks = sorted({int(k) for k in k_values})
    if not ks:
        raise ValueError("k_values must contain at least one value")
    if any(k <= 0 for k in ks):
        raise ValueError("k_values must be positive integers")
    if max(ks) > top_k:
        raise ValueError("top_k must be at least the largest value in k_values")
    if not dataset.questions:
        raise ValueError("evaluation dataset has no answerable questions")

    resolved = resolved_evidence
    if resolved is None:
        resolved = resolve_dataset_evidence(dataset, documents)

    model = pipeline.embedding_model
    query_cache: dict = {}
    evaluations: dict[str, StrategyEvaluation] = {}

    for strategy in pipeline.strategies:
        indexed = pipeline.get_index(strategy)
        matches: list[QuestionMatch] = []
        question_results: list[dict] = []
        latencies: list[float] = []
        query_embed_times: list[float] = []

        for question in dataset.questions:
            evidence = resolved[question.id]
            vector, embed_seconds = _query_vector(model, question.question, query_cache)
            query_embed_times.append(embed_seconds)

            samples: list[float] = []
            results = []
            for _ in range(timing_runs):
                start = time.perf_counter()
                results = indexed.store.search(vector, top_k=top_k)
                search_seconds = time.perf_counter() - start
                samples.append(embed_seconds + search_seconds)
            latencies.extend(samples)

            matched_per_rank: list[set[str]] = []
            similarity_scores: list[float] = []
            top_results: list[dict] = []
            for result in results:
                chunk = result.chunk
                matched = set()
                if chunk_matches_evidence(chunk, evidence, overlap_threshold):
                    matched.add(evidence.evidence_id)
                matched_per_rank.append(matched)
                similarity_scores.append(result.score)
                top_results.append(
                    {
                        "rank": result.rank,
                        "chunk_id": chunk.chunk_id,
                        "source": chunk.source,
                        "page_number": chunk.page_number,
                        "score": round(result.score, 6),
                        "relevant": bool(matched),
                        "evidence_overlap": round(overlap_ratio(chunk, evidence), 4),
                    }
                )

            first_relevant_rank = None
            for rank, matched in enumerate(matched_per_rank, start=1):
                if matched:
                    first_relevant_rank = rank
                    break

            match = QuestionMatch(
                question_id=question.id,
                question_type=question.question_type,
                category=question.category,
                matched_evidence_per_rank=[set(m) for m in matched_per_rank],
                total_evidence=1,
                similarity_scores=similarity_scores,
            )
            matches.append(match)
            reciprocal = 0.0 if first_relevant_rank is None else 1.0 / first_relevant_rank
            question_results.append(
                {
                    "question_id": question.id,
                    "question": question.question,
                    "category": question.category,
                    "question_type": question.question_type,
                    "source": question.source,
                    "page_number": question.page_number,
                    "expected_evidence_start": evidence.start_char,
                    "expected_evidence_end": evidence.end_char,
                    "first_relevant_rank": first_relevant_rank,
                    "reciprocal_rank": round(reciprocal, 6),
                    "evidence_found_at_k": {
                        str(k): any(matched_per_rank[:k]) for k in ks
                    },
                    "latency_ms": round(statistics.mean(samples) * 1000.0, 4),
                    "top_results": top_results,
                }
            )

        metrics = compute_metrics(matches, ks)
        direct_matches = [m for m in matches if m.question_type != "paraphrased"]
        paraphrased_matches = [
            m for m in matches if m.question_type == "paraphrased"
        ]
        metrics_direct = compute_metrics(direct_matches, ks) if direct_matches else None
        metrics_paraphrased = (
            compute_metrics(paraphrased_matches, ks) if paraphrased_matches else None
        )

        # Unanswerable questions: diagnostic only, never part of the metrics.
        unanswerable_results = []
        top_scores = []
        for question in dataset.unanswerable:
            vector, _ = _query_vector(model, question.question, query_cache)
            results = indexed.store.search(vector, top_k=1)
            score = float(results[0].score) if results else None
            if score is not None:
                top_scores.append(score)
            unanswerable_results.append(
                {
                    "question_id": question.id,
                    "question": question.question,
                    "reason": question.reason,
                    "top_score": round(score, 6) if score is not None else None,
                    "top_chunk_id": results[0].chunk.chunk_id if results else None,
                    "top_source": results[0].chunk.source if results else None,
                }
            )
        unanswerable_summary = {
            "note": "Unanswerable questions are diagnostic only and are not part of retrieval metrics.",
            "count": len(unanswerable_results),
            "average_top_score": round(mean(top_scores), 6) if top_scores else None,
            "questions": unanswerable_results,
        }

        # Performance record.
        timing = dict((index_timings or {}).get(strategy, {}))
        chunk_stats = indexed.chunking_stats
        chunks = indexed.chunks
        if chunk_stats is not None:
            chunk_count = chunk_stats.total_chunks
            avg_size = round(chunk_stats.average_chunk_size, 2)
            min_size = chunk_stats.min_chunk_size
            max_size = chunk_stats.max_chunk_size
        else:
            sizes = [len(chunk.text) for chunk in chunks]
            chunk_count = len(sizes)
            avg_size = round(mean(sizes), 2) if sizes else 0.0
            min_size = min(sizes) if sizes else 0
            max_size = max(sizes) if sizes else 0

        def _timing_value(key: str, fallback):
            if key in timing and timing[key] is not None:
                return timing[key]
            return fallback

        chunking_seconds = _timing_value("chunking_seconds", indexed.chunking_seconds or None)
        embedding_seconds = _timing_value("embedding_seconds", indexed.embedding_seconds or None)
        index_build_seconds = _timing_value("index_build_seconds", indexed.index_build_seconds or None)

        # Storage size: measured timing first, then saved index size, then a
        # temporary save so an in-memory index also gets a real size.
        storage_bytes = timing.get("index_storage_bytes")
        if storage_bytes is None:
            storage_bytes = indexed.index_storage_bytes
        if storage_bytes is None and len(indexed.store) > 0:
            storage_bytes = _measure_store_size(indexed.store)

        performance = {
            "chunk_count": timing.get("chunk_count", chunk_count),
            "average_chunk_size": timing.get("average_chunk_size", avg_size),
            "min_chunk_size": timing.get("min_chunk_size", min_size),
            "max_chunk_size": timing.get("max_chunk_size", max_size),
            "chunking_seconds": chunking_seconds,
            "embedding_seconds": embedding_seconds,
            "index_build_seconds": index_build_seconds,
            "timing_runs": timing.get("timing_runs", 1 if chunking_seconds is not None else None),
            "avg_retrieval_latency_ms": round(mean(latencies) * 1000.0, 4),
            "median_retrieval_latency_ms": round(median(latencies) * 1000.0, 4),
            "avg_query_embedding_ms": round(mean(query_embed_times) * 1000.0, 4),
            "index_storage_bytes": storage_bytes,
        }

        evaluations[strategy] = StrategyEvaluation(
            strategy=strategy,
            strategy_label=indexed.strategy_label,
            embedding_backend=model.name,
            embedding_id=model.config.embedding_id,
            vector_store_backend=indexed.store.backend_name,
            k_values=tuple(ks),
            metrics=metrics,
            metrics_direct=metrics_direct,
            metrics_paraphrased=metrics_paraphrased,
            performance=performance,
            unanswerable=unanswerable_summary,
            question_results=question_results,
        )

    return evaluations


__all__ = [
    "TIMING_METHODOLOGY",
    "StrategyEvaluation",
    "benchmark_indexing",
    "evaluate_pipeline",
    "folder_size_bytes",
]
