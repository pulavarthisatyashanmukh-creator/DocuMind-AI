"""Phase 6 tests: UI service helpers, upload validation and evaluation runner."""

import csv
import io
import json
from types import SimpleNamespace

import pytest

from documind.embeddings import EmbeddingModel
from documind.evaluation import parse_dataset
from documind.evaluation.runner import evaluate_documents
from documind.models import Document
from documind.pipeline import RAGPipeline
from documind.ui.service import (
    UploadValidationError,
    check_pipeline_freshness,
    document_overview,
    fingerprint_documents,
    index_fingerprint,
    load_sample_documents,
    load_uploaded_documents,
    ollama_status,
    report_download_bytes,
    sample_file_names,
    sanitize_filename,
    shorten_text,
    validate_chunk_settings,
    validate_upload,
)
from documind.ui.state import (
    DEFAULT_STATE,
    get_valid_recommendation,
    init_session_state,
    invalidate_indexes,
)
from scripts.make_sample_pdf import build_pdf


# ---------------------------------------------------------------------------
# Upload validation and safe loading
# ---------------------------------------------------------------------------

def test_validate_upload_accepts_pdf_and_txt():
    assert validate_upload("notes.txt", b"Hello world") == "notes.txt"
    assert validate_upload("report.PDF", b"%PDF-1.4 fake") == "report.PDF"
    # Path components are removed.
    assert validate_upload("C:\\Users\\me\\private\\notes.txt", b"Hello") == "notes.txt"
    assert validate_upload("../../etc/passwd.txt", b"Hello") == "passwd.txt"


def test_validate_upload_rejects_bad_files():
    with pytest.raises(UploadValidationError, match="no name"):
        validate_upload("", b"data")
    with pytest.raises(UploadValidationError, match="invalid file name"):
        sanitize_filename("..")
    with pytest.raises(UploadValidationError, match="unsupported file type"):
        validate_upload("script.exe", b"MZ")
    with pytest.raises(UploadValidationError, match="empty"):
        validate_upload("empty.txt", b"")
    with pytest.raises(UploadValidationError, match="too large"):
        validate_upload("big.txt", b"x" * 101, max_bytes=100)
    with pytest.raises(UploadValidationError, match="invalid file data"):
        validate_upload("notes.txt", "not bytes")


def test_load_uploaded_documents_loads_txt_and_pdf():
    pdf_bytes = build_pdf([["Page one content about RAG."], ["Page two content."]])
    documents = load_uploaded_documents(
        [("notes.txt", b"Python is a programming language."), ("paper.pdf", pdf_bytes)]
    )
    sources = {doc.source for doc in documents}
    assert sources == {"notes.txt", "paper.pdf"}
    pdf_docs = [doc for doc in documents if doc.source == "paper.pdf"]
    assert [doc.page_number for doc in pdf_docs] == [1, 2]
    overview = document_overview(documents)
    by_name = {row["file_name"]: row for row in overview}
    assert by_name["notes.txt"]["file_type"] == "TXT"
    assert by_name["notes.txt"]["pages"] is None
    assert by_name["notes.txt"]["characters"] == len("Python is a programming language.")
    assert by_name["paper.pdf"]["pages"] == 2
    assert "RAG" in by_name["paper.pdf"]["preview"]


def test_load_uploaded_documents_errors():
    with pytest.raises(UploadValidationError, match="No files"):
        load_uploaded_documents([])
    with pytest.raises(UploadValidationError, match="Too many files"):
        load_uploaded_documents(
            [(f"f{i}.txt", b"text") for i in range(3)], max_files=2
        )
    with pytest.raises(UploadValidationError, match="Duplicate file name"):
        load_uploaded_documents([("a.txt", b"one"), ("A.TXT", b"two")])
    with pytest.raises(UploadValidationError, match="bad.pdf"):
        load_uploaded_documents([("bad.pdf", b"this is not a pdf file")])
    with pytest.raises(UploadValidationError, match="unsupported file type"):
        load_uploaded_documents([("image.png", b"png bytes")])


def test_document_overview_and_preview_helpers():
    doc = Document(
        text="Line one.\n\nLine two " + ("word " * 100),
        source="a.txt",
        doc_type="txt",
    )
    overview = document_overview([doc])
    assert len(overview) == 1
    assert overview[0]["characters"] == len(doc.text)
    assert overview[0]["preview"].endswith("...")
    assert len(overview[0]["preview"]) <= 300
    assert shorten_text(" short   text ", 50) == "short text"
    assert sample_file_names() == [
        "artificial_intelligence.txt",
        "machine_learning.txt",
        "python_basics.txt",
        "retrieval_augmented_generation.pdf",
    ]
    sample_docs = load_sample_documents()
    assert len({doc.source for doc in sample_docs}) == 4


# ---------------------------------------------------------------------------
# Chunk settings, fingerprints, freshness
# ---------------------------------------------------------------------------

def test_validate_chunk_settings():
    assert validate_chunk_settings(500, 100) == (500, 100)
    for size, overlap in ((0, 0), (500, 500), (500, -1), (500, 600)):
        with pytest.raises(ValueError):
            validate_chunk_settings(size, overlap)


def test_fingerprints_are_deterministic_and_sensitive():
    docs = [Document(text="Alpha text.", source="a.txt", doc_type="txt")]
    other = [Document(text="Beta text.", source="a.txt", doc_type="txt")]
    assert fingerprint_documents(docs) == fingerprint_documents(docs)
    assert fingerprint_documents(docs) != fingerprint_documents(other)
    base = index_fingerprint(docs, 500, 100, "lexical:lexical-hash:512", "faiss")
    assert base == index_fingerprint(docs, 500, 100, "lexical:lexical-hash:512", "faiss")
    assert base != index_fingerprint(docs, 300, 100, "lexical:lexical-hash:512", "faiss")
    assert base != index_fingerprint(docs, 500, 50, "lexical:lexical-hash:512", "faiss")
    assert base != index_fingerprint(docs, 500, 100, "onnx:all-MiniLM-L6-v2:384", "faiss")
    assert base != index_fingerprint(docs, 500, 100, "lexical:lexical-hash:512", "numpy")


def test_check_pipeline_freshness_detects_changes():
    docs = [Document(text="Alpha text.", source="a.txt", doc_type="txt")]
    config = {
        "embedding_id": "lexical:lexical-hash:512",
        "store_backend": "faiss",
        "doc_fingerprint": fingerprint_documents(docs),
    }
    assert check_pipeline_freshness(None, docs, "lexical:lexical-hash:512", "faiss").fresh
    assert check_pipeline_freshness(config, docs, "lexical:lexical-hash:512", "faiss").fresh
    changed_embedding = check_pipeline_freshness(
        config, docs, "onnx:all-MiniLM-L6-v2:384", "faiss"
    )
    assert changed_embedding.fresh is False
    assert "embedding configuration changed" in changed_embedding.reason
    changed_store = check_pipeline_freshness(config, docs, "lexical:lexical-hash:512", "numpy")
    assert changed_store.fresh is False
    assert "vector store backend changed" in changed_store.reason
    changed_docs = check_pipeline_freshness(
        config,
        [Document(text="Changed text.", source="a.txt", doc_type="txt")],
        "lexical:lexical-hash:512",
        "faiss",
    )
    assert changed_docs.fresh is False
    assert "document collection changed" in changed_docs.reason


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def test_session_state_helpers_and_invalidation():
    state = {}
    init_session_state(state)
    assert set(DEFAULT_STATE) <= set(state)
    state["pipeline"] = object()
    state["pipeline_config"] = {"embedding_id": "x"}
    state["evaluation"] = {"report": {}}
    state["chat_history"] = [{"q": 1}]
    invalidate_indexes(state, "Settings changed.")
    assert state["pipeline"] is None
    assert state["pipeline_config"] is None
    assert state["evaluation"] is None
    assert state["chat_history"] == []
    assert state["invalidation_message"] == "Settings changed."


def test_get_valid_recommendation_requires_matching_collection():
    docs = [Document(text="Alpha text.", source="a.txt", doc_type="txt")]
    pipeline = SimpleNamespace(strategies=["fixed", "recursive", "semantic"])
    report = {"recommendations": {"balanced": {"recommended_strategy": "recursive"}}}
    state = {
        "docs": docs,
        "pipeline": pipeline,
        "evaluation": {
            "collection_fingerprint": fingerprint_documents(docs),
            "report": report,
        },
    }
    assert get_valid_recommendation(state) == "recursive"

    other_state = dict(state)
    other_state["docs"] = [Document(text="Other text.", source="a.txt", doc_type="txt")]
    assert get_valid_recommendation(other_state) is None

    no_rec_state = dict(state)
    no_rec_state["evaluation"] = {
        "collection_fingerprint": fingerprint_documents(docs),
        "report": {"recommendations": {}},
    }
    assert get_valid_recommendation(no_rec_state) is None

    missing_strategy = dict(state)
    missing_strategy["pipeline"] = SimpleNamespace(strategies=["fixed"])
    assert get_valid_recommendation(missing_strategy) is None
    assert get_valid_recommendation({}) is None


# ---------------------------------------------------------------------------
# Report downloads and Ollama status
# ---------------------------------------------------------------------------

def test_report_download_bytes_are_valid_json_and_csv():
    report = {
        "metadata": {"embedding_backend": "lexical"},
        "strategies": {
            "fixed": {
                "strategy_label": "fixed",
                "metrics": {"hit_rate@1": 0.8, "mrr": 0.9},
                "metrics_direct": None,
                "metrics_paraphrased": None,
                "performance": {"chunk_count": 3, "average_chunk_size": 100.0},
                "embedding_backend": "lexical",
                "embedding_id": "lexical:lexical-hash:512",
                "vector_store_backend": "numpy",
            }
        },
    }
    downloads = report_download_bytes(report)
    loaded = json.loads(downloads["json"].decode("utf-8"))
    assert loaded["metadata"]["embedding_backend"] == "lexical"
    rows = list(csv.DictReader(io.StringIO(downloads["csv"].decode("utf-8"))))
    assert len(rows) == 1
    assert rows[0]["strategy"] == "fixed"
    assert rows[0]["hit_rate@1"] == "0.8"
    assert rows[0]["vector_store_backend"] == "numpy"


def test_ollama_status_when_unavailable(monkeypatch):
    import requests

    def raise_error(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr("documind.generation.ollama_client.requests.get", raise_error)
    status = ollama_status()
    assert status["available"] is False
    assert status["models"] == []
    assert status["error"]


# ---------------------------------------------------------------------------
# Reusable evaluation runner
# ---------------------------------------------------------------------------

RUNNER_TEXT = (
    "Python is a programming language used for data analysis.\n\n"
    "Lists store ordered items that can be changed.\n\n"
    "Retrieval augmented generation finds text and gives it to a model."
)


def runner_inputs():
    doc = Document(text=RUNNER_TEXT, source="small.txt", doc_type="txt")
    raw = {
        "version": "runner-test",
        "description": "tiny",
        "documents": ["small.txt"],
        "questions": [
            {
                "id": "q1",
                "category": "python",
                "question_type": "factual",
                "question": "What is Python used for?",
                "answer": "Data analysis.",
                "source": "small.txt",
                "page_number": None,
                "evidence": "Python is a programming language used for data analysis.",
            },
            {
                "id": "q2",
                "category": "rag",
                "question_type": "paraphrased",
                "question": "What does retrieval augmented generation do?",
                "answer": "It finds text for a model.",
                "source": "small.txt",
                "page_number": None,
                "evidence": "Retrieval augmented generation finds text and gives it to a model.",
            },
        ],
    }
    return [doc], parse_dataset(raw)


def test_evaluate_documents_builds_and_reuses_pipeline():
    docs, dataset = runner_inputs()
    model = EmbeddingModel(backend="lexical")
    result = evaluate_documents(
        docs,
        dataset,
        model,
        chunk_size=80,
        overlap=10,
        query_runs=1,
        store_backend="numpy",
        collection_label="unit test",
    )
    report = result["report"]
    assert set(result["evaluations"]) == {"fixed", "recursive", "semantic"}
    assert set(result["recommendations"]) == {"accuracy_first", "speed_first", "balanced"}
    assert report["metadata"]["collection"] == "unit test"
    assert report["metadata"]["reused_indexes"] is False
    assert report["metadata"]["embedding_id"] == "lexical:lexical-hash:512"
    assert report["metadata"]["chunk_size"] == 80
    assert report["metadata"]["overlap"] == 10
    assert report["strategies"]["fixed"]["metrics"]["question_count"] == 2
    assert report["recommendations"]["balanced"]["recommended_strategy"] in {
        "fixed",
        "recursive",
        "semantic",
    }
    pipeline = result["pipeline"]
    assert set(pipeline.strategies) == {"fixed", "recursive", "semantic"}

    reused = evaluate_documents(
        docs, dataset, model, pipeline=pipeline, query_runs=1
    )
    assert reused["report"]["metadata"]["reused_indexes"] is True
    assert reused["pipeline"] is pipeline
    assert reused["report"]["metadata"]["chunk_size"] == 80


def test_evaluate_documents_validates_inputs():
    from documind.evaluation.dataset import EvaluationDataset

    docs, dataset = runner_inputs()
    model = EmbeddingModel(backend="lexical")
    with pytest.raises(ValueError):
        evaluate_documents([], dataset, model)
    empty = EvaluationDataset(version="x", description="", documents=(), questions=())
    with pytest.raises(ValueError):
        evaluate_documents(docs, empty, model)

    partial = RAGPipeline(embedding_model=model, store_backend="numpy")
    partial.index_documents(docs, strategy="fixed", chunk_size=80, overlap=10)
    with pytest.raises(ValueError, match="All three chunking strategies"):
        evaluate_documents(docs, dataset, model, pipeline=partial)

    other_model = EmbeddingModel(backend="lexical")
    full = evaluate_documents(docs, dataset, model, chunk_size=80, overlap=10, query_runs=1)["pipeline"]
    mismatched = SimpleNamespace(
        embedding_model=SimpleNamespace(config=SimpleNamespace(embedding_id="different")),
        strategies=full.strategies,
    )
    with pytest.raises(ValueError, match="embedding configuration"):
        evaluate_documents(docs, dataset, other_model, pipeline=mismatched)
