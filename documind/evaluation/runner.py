"""Reusable evaluation runner for scripts and the Streamlit interface."""

from documind.chunking.base import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from documind.embeddings.embedder import EmbeddingModel
from documind.evaluation.dataset import resolve_dataset_evidence
from documind.evaluation.evaluator import (
    TIMING_METHODOLOGY,
    evaluate_pipeline,
)
from documind.evaluation.report import (
    build_recommendation_input,
    build_report,
)
from documind.pipeline import RAGPipeline, SUPPORTED_STRATEGIES
from documind.recommendation import recommend_all_modes


def evaluate_documents(
    documents,
    dataset,
    embedding_model: EmbeddingModel,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    top_k: int = 5,
    query_runs: int = 2,
    store_backend: str = "auto",
    pipeline: RAGPipeline | None = None,
    resolved_evidence: dict | None = None,
    collection_label: str = "sample",
    persist_dir=None,
) -> dict:
    """Evaluate three chunking strategies on documents with a labeled dataset.

    When `pipeline` is given, its existing indexes are reused (they must
    already contain all three strategies and use the same embedding model).
    Otherwise a new in-memory pipeline is built for all three strategies.

    Returns:
        Dictionary with "report", "evaluations", "recommendations", "pipeline".
    """
    docs = list(documents)
    if not docs:
        raise ValueError("documents must not be empty")
    if not dataset.questions:
        raise ValueError("evaluation dataset has no answerable questions")

    model = embedding_model
    resolved = resolved_evidence
    if resolved is None:
        resolved = resolve_dataset_evidence(dataset, docs)

    if pipeline is None:
        pipeline = RAGPipeline(embedding_model=model, store_backend=store_backend)
        pipeline.index_all_strategies(
            docs,
            chunk_size=chunk_size,
            overlap=overlap,
            store_backend=store_backend,
            persist_dir=persist_dir,
        )
        chunk_config = {"chunk_size": chunk_size, "overlap": overlap}
        reused = False
    else:
        if pipeline.embedding_model.config.embedding_id != model.config.embedding_id:
            raise ValueError(
                "Pipeline embedding configuration does not match the embedding model"
            )
        missing = [
            strategy
            for strategy in SUPPORTED_STRATEGIES
            if strategy not in pipeline.strategies
        ]
        if missing:
            raise ValueError(
                "All three chunking strategies must be indexed for evaluation. "
                f"Missing: {', '.join(missing)}"
            )
        first_index = pipeline.get_index(SUPPORTED_STRATEGIES[0])
        config = dict(first_index.store.chunking_config)
        chunk_config = {
            "chunk_size": int(config.get("chunk_size", chunk_size)),
            "overlap": int(config.get("overlap", overlap)),
        }
        reused = True
        model = pipeline.embedding_model

    evaluations = evaluate_pipeline(
        pipeline,
        dataset,
        docs,
        top_k=top_k,
        timing_runs=query_runs,
        resolved_evidence=resolved,
    )
    recommendation_input = build_recommendation_input(evaluations)
    recommendations = recommend_all_modes(recommendation_input)
    first_evaluation = next(iter(evaluations.values()))

    metadata = {
        "project": "DocuMind AI",
        "phase": "Phase 6 - evaluation (reusable runner)",
        "collection": collection_label,
        "dataset_version": dataset.version,
        "documents": [doc.source for doc in docs],
        "document_count": len(docs),
        "chunk_size": chunk_config["chunk_size"],
        "overlap": chunk_config["overlap"],
        "top_k": top_k,
        "k_values": list(first_evaluation.k_values),
        "embedding_backend": model.name,
        "embedding_id": model.config.embedding_id,
        "embedding_config": model.config.to_dict(),
        "vector_store_backend": first_evaluation.vector_store_backend,
        "model_initialization_seconds": round(model.initialization_seconds, 4),
        "timing_runs": None,
        "query_timing_runs": query_runs,
        "timing_methodology": TIMING_METHODOLOGY
        + (
            " Indexes were reused from the existing pipeline; chunking, "
            "embedding and index creation timings are not measured in this run."
            if reused
            else " Chunking, embedding and index creation were measured in one "
            "build of the in-memory indexes."
        ),
        "reused_indexes": reused,
        "notes": [
            "Hit Rate@K and Recall@K use distinct verified evidence passages per question.",
            "Precision@K = distinct evidence matched in top K / K.",
            "Average similarity is a diagnostic value and is not retrieval accuracy.",
            "Unanswerable questions are reported separately and are not part of metrics.",
        ],
    }

    report = build_report(dataset, evaluations, recommendations, metadata)
    return {
        "report": report,
        "evaluations": evaluations,
        "recommendations": recommendations,
        "pipeline": pipeline,
    }


__all__ = ["evaluate_documents"]
