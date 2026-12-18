"""Phase 5 evaluation script: compare chunking strategies and recommend one.

Usage from the project root:

    .venv/Scripts/python.exe -m scripts.run_evaluation
    .venv/Scripts/python.exe -m scripts.run_evaluation --reuse-indexes
    .venv/Scripts/python.exe -m scripts.run_evaluation --timing-runs 3

The script:
    1. loads the sample documents,
    2. loads and validates the labeled evaluation questions,
    3. builds (or reuses) one vector index per chunking strategy,
    4. measures retrieval quality and performance,
    5. compares the strategies,
    6. creates accuracy-first, speed-first and balanced recommendations,
    7. prints a readable table and writes JSON and CSV reports.
"""

import argparse
import time
from pathlib import Path

from documind.chunking.base import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from documind.config import PROJECT_ROOT, SAMPLE_DOCS_DIR
from documind.embeddings.embedder import EmbeddingModel
from documind.evaluation import (
    DEFAULT_DATASET_PATH,
    DEFAULT_OVERLAP_THRESHOLD,
    TIMING_METHODOLOGY,
    benchmark_indexing,
    build_recommendation_input,
    build_report,
    evaluate_pipeline,
    format_comparison_table,
    load_eval_dataset,
    resolve_dataset_evidence,
    write_reports,
)
from documind.ingestion.loaders import load_directory
from documind.pipeline import RAGPipeline, SUPPORTED_STRATEGIES
from documind.recommendation import recommend_all_modes
from documind.vectorstore import VectorStoreError

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "evaluation"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate chunking strategies for DocuMind AI.")
    parser.add_argument("--dataset", default=str(DEFAULT_DATASET_PATH), help="Path to eval JSON")
    parser.add_argument("--docs-dir", default=str(SAMPLE_DOCS_DIR), help="Document folder")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Report folder")
    parser.add_argument(
        "--indexes-dir",
        default=None,
        help="Index folder (default: <output-dir>/indexes)",
    )
    parser.add_argument("--backend", default="auto", help="Embedding backend")
    parser.add_argument("--store-backend", default="auto", help="Vector store backend")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--timing-runs", type=int, default=3)
    parser.add_argument("--query-runs", type=int, default=3)
    parser.add_argument(
        "--reuse-indexes",
        action="store_true",
        help="Load saved indexes from <output-dir>/indexes instead of rebuilding them",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    indexes_dir = Path(args.indexes_dir) if args.indexes_dir else output_dir / "indexes"

    started = time.perf_counter()
    documents = load_directory(args.docs_dir, skip_errors=False)
    dataset = load_eval_dataset(args.dataset)
    resolved_evidence = resolve_dataset_evidence(dataset, documents)
    print(
        f"Dataset v{dataset.version}: {dataset.answerable_count} answerable questions, "
        f"{dataset.unanswerable_count} unanswerable questions"
    )
    print(f"Categories: {dataset.category_counts()}")
    print(f"Question types: {dataset.question_type_counts()}")
    print(f"Documents: {len(documents)}")

    # Model initialization is measured separately from steady-state processing.
    model = EmbeddingModel(backend=args.backend)
    print(f"Embedding backend : {model.name}")
    print(f"Embedding identity: {model.config.embedding_id}")
    print(f"Model init time   : {model.initialization_seconds:.4f}s")

    pipeline = RAGPipeline(embedding_model=model, store_backend=args.store_backend)

    index_timings = None
    if args.reuse_indexes:
        try:
            for strategy in SUPPORTED_STRATEGIES:
                folder = indexes_dir / strategy
                pipeline.load_index(folder, strategy=strategy)
        except (VectorStoreError, KeyError) as exc:
            print(f"Cannot reuse saved indexes in {indexes_dir}: {exc}")
            return 1
        print(f"Reused saved indexes from {indexes_dir}. Indexing timings are not measured in this run.")
    else:
        index_timings = benchmark_indexing(
            documents,
            strategies=SUPPORTED_STRATEGIES,
            embedding_model=model,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            store_backend=args.store_backend,
            runs=args.timing_runs,
        )
        pipeline.index_all_strategies(
            documents,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            store_backend=args.store_backend,
            persist_dir=indexes_dir,
        )
        print(
            f"Built and saved indexes under {indexes_dir} "
            f"({args.timing_runs} timing runs)."
        )

    evaluations = evaluate_pipeline(
        pipeline,
        dataset,
        documents,
        top_k=args.top_k,
        timing_runs=args.query_runs,
        index_timings=index_timings,
        resolved_evidence=resolved_evidence,
    )

    recommendation_input = build_recommendation_input(evaluations)
    recommendations = recommend_all_modes(recommendation_input)

    first_eval = next(iter(evaluations.values()))
    metadata = {
        "project": "DocuMind AI",
        "phase": "Phase 5 - evaluation and recommendation",
        "dataset_version": dataset.version,
        "documents": [doc.source for doc in documents],
        "document_count": len(documents),
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "top_k": args.top_k,
        "k_values": list(first_eval.k_values),
        "embedding_backend": model.name,
        "embedding_id": model.config.embedding_id,
        "embedding_config": model.config.to_dict(),
        "vector_store_backend": first_eval.vector_store_backend,
        "model_initialization_seconds": round(model.initialization_seconds, 4),
        "timing_runs": None if args.reuse_indexes else args.timing_runs,
        "query_timing_runs": args.query_runs,
        "timing_methodology": TIMING_METHODOLOGY,
        "reused_indexes": bool(args.reuse_indexes),
        "total_script_seconds": round(time.perf_counter() - started, 4),
        "evidence_overlap_threshold": DEFAULT_OVERLAP_THRESHOLD,
        "notes": [
            "Hit Rate@K and Recall@K use distinct verified evidence passages per question.",
            "Precision@K = distinct evidence matched in top K / K, so overlapping chunks that contain the same evidence do not inflate precision.",
            "Average similarity is a diagnostic value and is not retrieval accuracy.",
            "Unanswerable questions are reported separately and are not part of retrieval metrics.",
        ],
    }

    report = build_report(dataset, evaluations, recommendations, metadata)
    paths = write_reports(report, output_dir)

    print()
    print(format_comparison_table(report))
    print()
    print("Direct vs paraphrased questions:")
    for strategy, evaluation in evaluations.items():
        direct = evaluation.metrics_direct or {}
        paraphrased = evaluation.metrics_paraphrased or {}
        print(
            f"  {strategy:<9} direct(n={direct.get('question_count', 0)}): "
            f"Hit@1={direct.get('hit_rate@1', float('nan')):.3f} "
            f"MRR={direct.get('mrr', float('nan')):.3f} "
            f"| paraphrased(n={paraphrased.get('question_count', 0)}): "
            f"Hit@1={paraphrased.get('hit_rate@1', float('nan')):.3f} "
            f"MRR={paraphrased.get('mrr', float('nan')):.3f} "
            f"R@5={paraphrased.get('recall@5', float('nan')):.3f}"
        )
    print()
    for mode in ("accuracy_first", "speed_first", "balanced"):
        rec = recommendations[mode]
        print(f"[{mode}] recommended: {rec.recommended_strategy} (score {rec.scores[rec.recommended_strategy]:.4f})")
        print(f"  ranking: {', '.join(f'{name}={rec.scores[name]:.4f}' for name in rec.ranking)}")
        for reason in rec.reasons[:4]:
            print(f"  - {reason}")
        for limitation in rec.limitations[:2]:
            print(f"  limitation: {limitation}")
    print()
    print(f"JSON report: {paths['json']}")
    print(f"CSV report : {paths['csv']}")
    print(f"Total time : {metadata['total_script_seconds']:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
