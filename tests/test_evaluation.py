"""Phase 5 tests: metrics, evidence matching, evaluator and reports."""

import csv
import json

import pytest

from documind.chunking import Chunk
from documind.config import SAMPLE_DOCS_DIR
from documind.embeddings import EmbeddingModel
from documind.evaluation import (
    DEFAULT_DATASET_PATH,
    QuestionMatch,
    DatasetValidationError,
    benchmark_indexing,
    build_recommendation_input,
    build_report,
    chunk_matches_evidence,
    comparison_rows,
    compute_metrics,
    evaluate_pipeline,
    find_evidence_span,
    format_comparison_table,
    hit_at_k,
    load_eval_dataset,
    overlap_ratio,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    resolve_dataset_evidence,
    write_reports,
)
from documind.evaluation.dataset import ResolvedEvidence
from documind.evaluation.metrics import mean, median
from documind.ingestion.loaders import load_directory
from documind.models import Document
from documind.pipeline import RAGPipeline, SUPPORTED_STRATEGIES
from documind.recommendation import recommend_all_modes


# ---------------------------------------------------------------------------
# Evidence matching
# ---------------------------------------------------------------------------

def make_chunk(source="doc.txt", page_number=None, start=0, end=10, text="x" * 10):
    return Chunk(
        chunk_id=f"fixed:{source}:p{page_number or 0}:c0",
        text=text,
        source=source,
        page_number=page_number,
        strategy="fixed",
        start_char=start,
        end_char=end,
        metadata={},
    )


def make_evidence(source="doc.txt", page_number=None, start=0, end=10):
    return ResolvedEvidence(
        question_id="q1",
        evidence_id="q1",
        source=source,
        page_number=page_number,
        start_char=start,
        end_char=end,
        text="evidence",
    )


def test_overlap_ratio_and_threshold_matching():
    evidence = make_evidence(start=100, end=200)  # 100 characters
    full = make_chunk(start=50, end=250)
    half = make_chunk(start=40, end=150)  # 50 of 100 characters
    small = make_chunk(start=0, end=120)  # 20 of 100 characters
    assert overlap_ratio(full, evidence) == pytest.approx(1.0)
    assert overlap_ratio(half, evidence) == pytest.approx(0.5)
    assert overlap_ratio(small, evidence) == pytest.approx(0.2)
    assert chunk_matches_evidence(full, evidence)
    assert chunk_matches_evidence(half, evidence)  # >= 0.5
    assert not chunk_matches_evidence(half, evidence, overlap_threshold=0.51)
    assert not chunk_matches_evidence(small, evidence)
    assert make_chunk(start=100, end=200) and overlap_ratio(
        make_chunk(start=100, end=200), evidence
    ) == pytest.approx(1.0)


def test_matching_rejects_other_source_or_page():
    evidence = make_evidence(source="a.pdf", page_number=1, start=0, end=10)
    assert not chunk_matches_evidence(
        make_chunk(source="b.pdf", page_number=1, start=0, end=10), evidence
    )
    assert not chunk_matches_evidence(
        make_chunk(source="a.pdf", page_number=2, start=0, end=10), evidence
    )
    assert chunk_matches_evidence(
        make_chunk(source="a.pdf", page_number=1, start=0, end=10), evidence
    )
    with pytest.raises(ValueError):
        chunk_matches_evidence(make_chunk(), evidence, overlap_threshold=0.0)
    with pytest.raises(ValueError):
        chunk_matches_evidence(make_chunk(), evidence, overlap_threshold=1.5)


def test_evidence_span_matches_chunk_from_real_document():
    doc = Document(text="Alpha beta gamma delta epsilon zeta eta.", source="d.txt", doc_type="txt")
    span = find_evidence_span(doc.text, "gamma delta epsilon")
    assert span is not None
    evidence = make_evidence(source="d.txt", page_number=None, start=span[0], end=span[1])
    chunk = make_chunk(source="d.txt", page_number=None, start=0, end=len(doc.text), text=doc.text)
    assert chunk_matches_evidence(chunk, evidence)


# ---------------------------------------------------------------------------
# Metric functions with small hand-checked examples
# ---------------------------------------------------------------------------

def test_hit_rate_calculations():
    assert hit_at_k([{"e1"}, set(), set()], 1) == 1.0
    assert hit_at_k([set(), {"e1"}, set()], 1) == 0.0
    assert hit_at_k([set(), {"e1"}, set()], 3) == 1.0
    assert hit_at_k([set(), set(), set()], 5) == 0.0
    assert hit_at_k([], 1) == 0.0


def test_reciprocal_rank_calculations():
    assert reciprocal_rank([{"e1"}, set()]) == pytest.approx(1.0)
    assert reciprocal_rank([set(), {"e1"}, set()]) == pytest.approx(0.5)
    assert reciprocal_rank([set(), set(), {"e1"}]) == pytest.approx(1 / 3)
    assert reciprocal_rank([set(), set()]) == 0.0
    assert reciprocal_rank([]) == 0.0


def test_precision_and_recall_with_duplicate_evidence():
    # One evidence passage appears at rank 1 and again at rank 3 (duplicate).
    ranks = [{"e1"}, set(), {"e1"}]
    assert recall_at_k(ranks, 1, total_evidence=2) == pytest.approx(0.5)
    assert recall_at_k(ranks, 3, total_evidence=2) == pytest.approx(0.5)
    assert recall_at_k(ranks, 5, total_evidence=2) == pytest.approx(0.5)
    # Duplicate chunk must not count twice in precision.
    assert precision_at_k(ranks, 2) == pytest.approx(0.5)
    assert precision_at_k(ranks, 3) == pytest.approx(1 / 3)
    # Two distinct evidence passages both found before rank 3.
    ranks_two = [{"e1"}, {"e2", "e1"}, set()]
    assert recall_at_k(ranks_two, 1, total_evidence=2) == pytest.approx(0.5)
    assert recall_at_k(ranks_two, 2, total_evidence=2) == pytest.approx(1.0)
    assert precision_at_k(ranks_two, 2) == pytest.approx(1.0)
    assert precision_at_k(ranks_two, 3) == pytest.approx(2 / 3)


def test_compute_metrics_matches_manual_calculation():
    matches = [
        QuestionMatch(
            question_id="q1",
            matched_evidence_per_rank=[{"e1"}, set(), {"e1"}],
            total_evidence=2,
            similarity_scores=[0.8, 0.4, 0.2],
        ),
        QuestionMatch(
            question_id="q2",
            matched_evidence_per_rank=[set(), {"e2"}, set()],
            total_evidence=1,
            similarity_scores=[0.5, 0.6, 0.1],
        ),
    ]
    metrics = compute_metrics(matches, (1, 3, 5))
    assert metrics["question_count"] == 2
    assert metrics["hit_rate@1"] == pytest.approx(0.5)
    assert metrics["hit_rate@3"] == pytest.approx(1.0)
    assert metrics["hit_rate@5"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx((1.0 + 0.5) / 2)
    # precision@1: (1.0 + 0.0) / 2
    assert metrics["precision@1"] == pytest.approx(0.5)
    # recall@1: (0.5 + 0.0) / 2
    assert metrics["recall@1"] == pytest.approx(0.25)
    # precision@3: (1/3 + 1/3) / 2
    assert metrics["precision@3"] == pytest.approx(1 / 3)
    # recall@3: (0.5 + 1.0) / 2
    assert metrics["recall@3"] == pytest.approx(0.75)
    assert metrics["precision@5"] == pytest.approx(0.2)
    assert metrics["recall@5"] == pytest.approx(0.75)
    # avg similarity: mean of [mean(0.8,0.4,0.2), mean(0.5,0.6,0.1)]
    # = (0.466667 + 0.4) / 2 = 0.433333
    assert metrics["avg_similarity"] == pytest.approx(2.6 / 6)


def test_compute_metrics_for_single_perfect_question():
    match = QuestionMatch(
        question_id="q",
        matched_evidence_per_rank=[{"e1"}, set(), set()],
        total_evidence=1,
        similarity_scores=[1.0],
    )
    metrics = compute_metrics([match], (1, 3))
    assert metrics["hit_rate@1"] == 1.0
    assert metrics["recall@1"] == 1.0
    assert metrics["precision@1"] == 1.0
    assert metrics["precision@3"] == pytest.approx(1 / 3)
    assert metrics["mrr"] == 1.0
    assert metrics["avg_similarity"] == 1.0


def test_invalid_metric_inputs_raise():
    with pytest.raises(ValueError):
        hit_at_k([set()], 0)
    with pytest.raises(ValueError):
        hit_at_k([set()], True)
    with pytest.raises(ValueError):
        hit_at_k([["e1"]], 1)  # list is not a set
    with pytest.raises(ValueError):
        hit_at_k("not ranks", 1)
    with pytest.raises(ValueError):
        hit_at_k([{1}], 1)
    with pytest.raises(ValueError):
        recall_at_k([set()], 1, 0)
    with pytest.raises(ValueError):
        recall_at_k([set()], 1, -2)
    with pytest.raises(ValueError):
        precision_at_k([set()], -1)
    with pytest.raises(ValueError):
        compute_metrics([])
    with pytest.raises(ValueError):
        compute_metrics([QuestionMatch("q")], ())
    with pytest.raises(ValueError):
        compute_metrics([QuestionMatch("q", total_evidence=0)])
    with pytest.raises(ValueError):
        compute_metrics(
            [QuestionMatch("q", matched_evidence_per_rank=[{"e"}], similarity_scores=[float("nan")])]
        )
    with pytest.raises(ValueError):
        compute_metrics(
            [QuestionMatch("q", matched_evidence_per_rank=[{"e"}], similarity_scores=[1.5])]
        )
    with pytest.raises(ValueError):
        compute_metrics([QuestionMatch("q", matched_evidence_per_rank=[{"e"}], similarity_scores=["high"])])
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(ValueError):
        mean([1.0, float("inf")])
    with pytest.raises(ValueError):
        median([])
    assert median([1.0, 3.0, 2.0]) == 2.0
    assert median([1.0, 2.0, 3.0, 4.0]) == 2.5


# ---------------------------------------------------------------------------
# Evaluator on a small in-memory corpus
# ---------------------------------------------------------------------------

SMALL_TEXT = (
    "Python is a programming language used for data analysis.\n\n"
    "Lists store ordered items that can be changed.\n\n"
    "Machine learning learns patterns from data.\n\n"
    "Retrieval augmented generation finds text and gives it to a model."
)


def small_corpus():
    doc = Document(text=SMALL_TEXT, source="small.txt", doc_type="txt")
    raw = {
        "version": "test-1",
        "description": "tiny dataset",
        "documents": ["small.txt"],
        "questions": [
            {
                "id": "q-python",
                "category": "python",
                "question_type": "factual",
                "question": "What is Python used for?",
                "answer": "Data analysis.",
                "source": "small.txt",
                "page_number": None,
                "evidence": "Python is a programming language used for data analysis.",
            },
            {
                "id": "q-lists",
                "category": "python",
                "question_type": "paraphrased",
                "question": "What keeps items in order and allows changes?",
                "answer": "Lists.",
                "source": "small.txt",
                "page_number": None,
                "evidence": "Lists store ordered items that can be changed.",
            },
            {
                "id": "q-rag",
                "category": "rag",
                "question_type": "conceptual",
                "question": "What does retrieval augmented generation do?",
                "answer": "It finds text and gives it to a model.",
                "source": "small.txt",
                "page_number": None,
                "evidence": "Retrieval augmented generation finds text and gives it to a model.",
            },
        ],
        "unanswerable": [
            {
                "id": "unans-x",
                "question": "What is the capital of France?",
                "reason": "Not in the small document.",
            }
        ],
    }
    from documind.evaluation import parse_dataset

    return [doc], parse_dataset(raw)


def small_pipeline(docs):
    model = EmbeddingModel(backend="lexical")
    pipeline = RAGPipeline(embedding_model=model, store_backend="numpy")
    for strategy in SUPPORTED_STRATEGIES:
        pipeline.index_documents(docs, strategy=strategy, chunk_size=70, overlap=10)
    return pipeline


def test_evaluate_pipeline_small_corpus():
    docs, dataset = small_corpus()
    resolved = resolve_dataset_evidence(dataset, docs)
    pipeline = small_pipeline(docs)
    evaluations = evaluate_pipeline(
        pipeline, dataset, docs, top_k=5, timing_runs=2, resolved_evidence=resolved
    )
    assert set(evaluations) == set(SUPPORTED_STRATEGIES)
    for strategy, evaluation in evaluations.items():
        assert evaluation.strategy == strategy
        assert evaluation.embedding_backend == "lexical-hash-fallback (bag-of-words hashing, not neural)"
        assert evaluation.embedding_id == "lexical:lexical-hash:512"
        assert evaluation.vector_store_backend == "numpy"
        assert evaluation.k_values == (1, 3, 5)
        metrics = evaluation.metrics
        assert metrics["question_count"] == 3
        for key in (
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
        ):
            assert key in metrics
            assert 0.0 <= metrics[key] <= 1.0
        assert evaluation.metrics_direct is not None
        assert evaluation.metrics_direct["question_count"] == 2
        assert evaluation.metrics_paraphrased is not None
        assert evaluation.metrics_paraphrased["question_count"] == 1
        # Unanswerable question stays out of the metrics.
        assert evaluation.unanswerable["count"] == 1
        assert "not part of retrieval metrics" in evaluation.unanswerable["note"]
        assert len(evaluation.question_results) == 3
        for result in evaluation.question_results:
            assert result["latency_ms"] >= 0.0
            assert 1 <= len(result["top_results"]) <= 5
            for top in result["top_results"]:
                assert top["chunk_id"].startswith(strategy + ":")
        performance = evaluation.performance
        assert performance["chunk_count"] > 0
        assert 0 < performance["average_chunk_size"] <= 70
        assert performance["max_chunk_size"] <= 70
        assert performance["avg_retrieval_latency_ms"] >= 0.0
        assert performance["median_retrieval_latency_ms"] >= 0.0
        assert performance["index_storage_bytes"] is not None and performance["index_storage_bytes"] > 0


def test_evaluator_rejects_invalid_settings():
    docs, dataset = small_corpus()
    pipeline = small_pipeline(docs)
    with pytest.raises(ValueError):
        evaluate_pipeline(pipeline, dataset, docs, top_k=2, k_values=(1, 3))
    with pytest.raises(ValueError):
        evaluate_pipeline(pipeline, dataset, docs, timing_runs=0)
    with pytest.raises(ValueError):
        evaluate_pipeline(pipeline, dataset, docs, top_k=0)
    with pytest.raises(ValueError):
        evaluate_pipeline(pipeline, dataset, docs, k_values=())

    from documind.evaluation import EvaluationDataset

    empty = EvaluationDataset(version="1", description="", documents=("small.txt",), questions=())
    with pytest.raises(ValueError, match="no answerable questions"):
        evaluate_pipeline(pipeline, empty, docs)

    with pytest.raises(DatasetValidationError):
        broken = EvaluationDataset(
            version="1",
            description="",
            documents=("small.txt",),
            questions=(dataset.questions[0].__class__(
                id="bad",
                question="q",
                category="python",
                question_type="factual",
                answer="a",
                source="small.txt",
                page_number=None,
                evidence="text that is absent from the document",
            ),),
        )
        evaluate_pipeline(pipeline, broken, docs)


def test_benchmark_indexing_measures_repeated_runs():
    docs, _ = small_corpus()
    model = EmbeddingModel(backend="lexical")
    timings = benchmark_indexing(
        docs,
        strategies=("fixed", "recursive"),
        embedding_model=model,
        chunk_size=70,
        overlap=10,
        store_backend="numpy",
        runs=2,
    )
    assert set(timings) == {"fixed", "recursive"}
    for timing in timings.values():
        assert timing["timing_runs"] == 2
        assert len(timing["chunking_runs_seconds"]) == 2
        assert len(timing["embedding_runs_seconds"]) == 2
        assert len(timing["index_build_runs_seconds"]) == 2
        assert timing["chunking_seconds"] >= 0.0
        assert timing["embedding_seconds"] >= 0.0
        assert timing["index_build_seconds"] >= 0.0
        assert timing["chunk_count"] > 0
        assert timing["max_chunk_size"] <= 70
        assert timing["index_storage_bytes"] > 0
    with pytest.raises(ValueError):
        benchmark_indexing(docs, embedding_model=model, runs=0)


# ---------------------------------------------------------------------------
# Reports (JSON / CSV) and end-to-end evaluation on sample documents
# ---------------------------------------------------------------------------

def test_end_to_end_evaluation_and_reports(tmp_path):
    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
    model = EmbeddingModel(backend="lexical")
    pipeline = RAGPipeline(embedding_model=model, store_backend="numpy")
    for strategy in SUPPORTED_STRATEGIES:
        pipeline.index_documents(docs, strategy=strategy, chunk_size=250, overlap=50)

    evaluations = evaluate_pipeline(
        pipeline, dataset, docs, top_k=5, timing_runs=1
    )
    assert set(evaluations) == set(SUPPORTED_STRATEGIES)
    for evaluation in evaluations.values():
        assert evaluation.metrics["question_count"] == dataset.answerable_count == 30
        assert evaluation.metrics_paraphrased["question_count"] == 7
        assert evaluation.metrics_direct["question_count"] == 23

    recommendation_input = build_recommendation_input(evaluations)
    recommendations = recommend_all_modes(recommendation_input)
    assert set(recommendations) == {"accuracy_first", "speed_first", "balanced"}
    for mode, rec in recommendations.items():
        assert rec.recommended_strategy in SUPPORTED_STRATEGIES
        assert set(rec.ranking) == set(SUPPORTED_STRATEGIES)
        assert all(0.0 <= score <= 1.0 for score in rec.scores.values())
        assert rec.reasons and rec.limitations

    metadata = {
        "embedding_backend": model.name,
        "embedding_id": model.config.embedding_id,
        "vector_store_backend": "numpy",
        "chunk_size": 250,
        "overlap": 50,
        "dataset_version": dataset.version,
        "timing_methodology": "test methodology",
    }
    report = build_report(dataset, evaluations, recommendations, metadata)
    # The report must be JSON serializable.
    json.dumps(report)
    assert report["metadata"]["dataset_version"] == "1.0"
    assert report["dataset"]["answerable_count"] == 30
    assert report["dataset"]["unanswerable_count"] == 5
    assert set(report["strategies"]) == set(SUPPORTED_STRATEGIES)
    assert set(report["recommendations"]) == {"accuracy_first", "speed_first", "balanced"}

    rows = comparison_rows(report)
    assert len(rows) == 3
    for row in rows:
        assert row["embedding_backend"] == model.name
        assert row["vector_store_backend"] == "numpy"
        assert 0.0 <= row["mrr"] <= 1.0
        assert row["chunk_count"] > 0

    paths = write_reports(report, tmp_path / "reports")
    loaded = json.loads(open(paths["json"], encoding="utf-8").read())
    assert loaded["metadata"]["embedding_id"] == "lexical:lexical-hash:512"
    assert loaded["strategies"]["fixed"]["metrics"]["question_count"] == 30
    assert loaded["recommendations"]["balanced"]["recommended_strategy"] in SUPPORTED_STRATEGIES

    with open(paths["csv"], newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 3
    assert {row["strategy"] for row in csv_rows} == set(SUPPORTED_STRATEGIES)
    for row in csv_rows:
        assert float(row["mrr"]) >= 0.0
        assert int(row["chunk_count"]) > 0
        assert row["embedding_backend"] == model.name
        assert row["vector_store_backend"] == "numpy"

    table = format_comparison_table(report)
    for strategy in SUPPORTED_STRATEGIES:
        assert strategy in table
    assert "MRR" in table and "Hit@1" in table and "LatMs" in table


def test_onnx_evaluation_on_real_dataset_if_available():
    from documind.embeddings.onnx_embedder import ONNX_MODEL_DIR, missing_onnx_files

    if missing_onnx_files(ONNX_MODEL_DIR):
        pytest.skip("ONNX model files are not available")
    try:
        import onnxruntime  # noqa: F401
    except Exception as exc:
        pytest.skip(f"ONNX Runtime is not available: {exc}")
    try:
        import faiss  # noqa: F401
    except Exception as exc:
        pytest.skip(f"FAISS is not available: {exc}")

    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
    # Use three questions for speed; the full run is done by scripts/run_evaluation.py.
    raw = json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))
    raw["questions"] = raw["questions"][:3]
    raw["unanswerable"] = raw["unanswerable"][:1]
    from documind.evaluation import parse_dataset

    small = parse_dataset(raw)
    model = EmbeddingModel(backend="onnx")
    pipeline = RAGPipeline(embedding_model=model, store_backend="faiss")
    for strategy in SUPPORTED_STRATEGIES:
        pipeline.index_documents(docs, strategy=strategy)
    evaluations = evaluate_pipeline(pipeline, small, docs, top_k=5, timing_runs=1)
    for strategy, evaluation in evaluations.items():
        assert evaluation.embedding_id == "onnx:all-MiniLM-L6-v2:384"
        assert evaluation.vector_store_backend == "faiss"
        assert evaluation.metrics["question_count"] == 3
        assert 0.0 <= evaluation.metrics["mrr"] <= 1.0
        assert evaluation.metrics_paraphrased is None  # no paraphrased questions in this subset
