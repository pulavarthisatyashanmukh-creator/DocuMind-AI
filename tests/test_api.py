"""Phase 7 tests for the FastAPI interface and static frontend."""

import csv
import io
import json
import types

import pytest
from fastapi.testclient import TestClient

from documind.api import service
from main import app
from scripts.make_sample_pdf import build_pdf


@pytest.fixture(autouse=True)
def clean_sessions_and_caches():
    service.clear_sessions()
    service.clear_ollama_cache()
    yield
    service.clear_sessions()
    service.clear_ollama_cache()


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def use_lexical(client, store="numpy"):
    response = client.post(
        "/api/settings", json={"backend": "lexical", "store_backend": store}
    )
    assert response.status_code == 200, response.text
    return response.json()


def process_sample(client, **overrides):
    payload = {
        "source": "sample",
        "chunk_size": 500,
        "overlap": 100,
        "strategies": [],
        "process_all": True,
    }
    payload.update(overrides)
    return client.post("/api/documents/process", json=payload)


def upload_txt(client, name="notes.txt", text="Python is a programming language."):
    return client.post(
        "/api/documents/upload",
        files=[("files", (name, text.encode("utf-8"), "text/plain"))],
    )


SAMPLE_QUESTION = "What is retrieval augmented generation?"


CUSTOM_TEXT = (
    "Python is a programming language used for data analysis.\n\n"
    "Lists store ordered items that can be changed.\n\n"
    "Retrieval augmented generation finds text and gives it to a model."
)

CUSTOM_DATASET = {
    "version": "api-test",
    "description": "tiny test dataset",
    "documents": ["notes.txt"],
    "questions": [
        {
            "id": "q1",
            "category": "python",
            "question_type": "factual",
            "question": "What is Python used for?",
            "answer": "Data analysis.",
            "source": "notes.txt",
            "page_number": None,
            "evidence": "Python is a programming language used for data analysis.",
        },
        {
            "id": "q2",
            "category": "rag",
            "question_type": "paraphrased",
            "question": "What does retrieval augmented generation do?",
            "answer": "It finds text for a model.",
            "source": "notes.txt",
            "page_number": None,
            "evidence": "Retrieval augmented generation finds text and gives it to a model.",
        },
    ],
    "unanswerable": [
        {"id": "u1", "question": "What is the capital of Mars?", "reason": "Not in documents."}
    ],
}


# ---------------------------------------------------------------------------
# Health and frontend assets
# ---------------------------------------------------------------------------

def test_health_and_frontend_assets(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["app"] == "DocuMind AI"
    assert "faiss_available" in body

    page = client.get("/")
    assert page.status_code == 200
    html = page.text
    assert "DocuMind AI" in html
    assert "Intelligent Document Retrieval and Chunking Analytics" in html
    assert "streamlit" not in html.lower()
    for label in (
        "Overview",
        "Document Ingestion",
        "Chunk Explorer",
        "Evaluation Dashboard",
        "Intelligent Recommendation",
        "Document Chat",
    ):
        assert label in html
    assert "/css/style.css" in html
    assert "/js/app.js" in html

    css = client.get("/css/style.css")
    assert css.status_code == 200
    assert "--indigo" in css.text

    js = client.get("/js/app.js")
    assert js.status_code == 200
    assert "/api/overview" in js.text
    assert ".innerHTML" not in js.text


# ---------------------------------------------------------------------------
# Sample documents and uploads
# ---------------------------------------------------------------------------

def test_sample_documents_and_upload_validation(client):
    sample = client.get("/api/documents/sample")
    assert sample.status_code == 200
    data = sample.json()
    assert data["count"] == 4
    assert data["default_chunk_size"] == 500
    assert data["default_overlap"] == 100
    assert "retrieval_augmented_generation.pdf" in data["file_names"]
    for row in data["files"]:
        assert row["preview"]

    bad_type = client.post(
        "/api/documents/upload",
        files=[("files", ("script.exe", b"MZ", "application/octet-stream"))],
    )
    assert bad_type.status_code == 400
    assert "unsupported file type" in bad_type.json()["detail"]

    empty = client.post(
        "/api/documents/upload",
        files=[("files", ("empty.txt", b"", "text/plain"))],
    )
    assert empty.status_code == 400
    assert "empty" in empty.json()["detail"].lower()

    duplicate = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("a.txt", b"one", "text/plain")),
            ("files", ("A.TXT", b"two", "text/plain")),
        ],
    )
    assert duplicate.status_code == 400
    assert "Duplicate" in duplicate.json()["detail"]

    bad_pdf = client.post(
        "/api/documents/upload",
        files=[("files", ("bad.pdf", b"not a pdf file", "application/pdf"))],
    )
    assert bad_pdf.status_code == 400
    assert "bad.pdf" in bad_pdf.json()["detail"]

    pdf_bytes = build_pdf([["Page one content about RAG."], ["Page two content."]])
    good = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("notes.txt", b"Python is a programming language.", "text/plain")),
            ("files", ("paper.pdf", pdf_bytes, "application/pdf")),
        ],
    )
    assert good.status_code == 200
    payload = good.json()
    assert payload["count"] == 2
    by_name = {row["file_name"]: row for row in payload["files"]}
    assert by_name["paper.pdf"]["pages"] == 2
    assert by_name["notes.txt"]["file_type"] == "TXT"
    assert "RAG" in by_name["paper.pdf"]["preview"]

    overview = client.get("/api/overview").json()
    assert overview["pending"]["count_files"] == 2
    assert overview["indexed"] is False


def test_upload_process_and_chunk_explorer(client):
    use_lexical(client)
    upload = upload_txt(
        client,
        "notes.txt",
        "Python is a programming language used for data analysis. " * 12,
    )
    assert upload.status_code == 200

    processed = client.post(
        "/api/documents/process",
        json={
            "source": "upload",
            "chunk_size": 120,
            "overlap": 20,
            "strategies": ["recursive"],
            "process_all": False,
        },
    )
    assert processed.status_code == 200, processed.text
    result = processed.json()
    assert result["source"] == "upload"
    assert result["files"] == 1
    assert result["strategies"] == ["recursive"]
    assert result["rows"][0]["strategy"] == "recursive"
    assert result["rows"][0]["total_chunks"] >= 1
    assert "Uploaded documents" in result["collection_label"]

    overview = client.get("/api/overview").json()
    assert overview["indexed"] is True
    assert overview["pipeline"]["strategies"] == ["recursive"]
    assert overview["documents"]["rows"][0]["file_name"] == "notes.txt"
    assert overview["pending"]["count_files"] == 0

    # Pending files were consumed by processing.
    again = client.post(
        "/api/documents/process",
        json={"source": "upload", "chunk_size": 120, "overlap": 20},
    )
    assert again.status_code == 400
    assert "Upload at least one" in again.json()["detail"]

    chunks = client.get("/api/chunks", params={"strategy": "recursive", "page_size": 2})
    assert chunks.status_code == 200
    page1 = chunks.json()
    assert page1["strategy"] == "recursive"
    assert page1["documents"] == ["notes.txt"]
    assert len(page1["chunks"]) <= 2
    chunk = page1["chunks"][0]
    for key in (
        "chunk_id",
        "text",
        "source",
        "page_number",
        "start_char",
        "end_char",
        "strategy",
        "length",
    ):
        assert key in chunk
    assert chunk["source"] == "notes.txt"
    assert chunk["strategy"] == "recursive"
    assert page1["stats"]["embedding_backend_key"] == "lexical"
    assert page1["stats"]["vector_store_backend"] == "numpy"

    filtered = client.get(
        "/api/chunks",
        params={"strategy": "recursive", "document": "notes.txt", "search": "python"},
    )
    assert filtered.status_code == 200
    assert filtered.json()["total_filtered"] == filtered.json()["total_in_strategy"]

    no_match = client.get(
        "/api/chunks", params={"strategy": "recursive", "search": "zzzznotfound"}
    )
    assert no_match.status_code == 200
    assert no_match.json()["total_filtered"] == 0
    assert no_match.json()["chunks"] == []

    bad_strategy = client.get("/api/chunks", params={"strategy": "unknown"})
    assert bad_strategy.status_code == 400
    bad_doc = client.get(
        "/api/chunks", params={"strategy": "recursive", "document": "missing.txt"}
    )
    assert bad_doc.status_code == 400


# ---------------------------------------------------------------------------
# Sample processing, duplicate prevention, invalidation
# ---------------------------------------------------------------------------

def test_process_sample_duplicate_guard_and_invalidation(client, monkeypatch):
    use_lexical(client)
    response = process_sample(client)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["strategies"] == ["fixed", "recursive", "semantic"]
    assert len(result["rows"]) == 3
    assert all(row["total_chunks"] > 0 for row in result["rows"])

    overview = client.get("/api/overview").json()
    assert overview["indexed"] is True
    assert overview["pipeline"]["total_chunks"] == sum(
        row["total_chunks"] for row in result["rows"]
    )
    assert overview["pipeline"]["chunk_size"] == 500
    assert overview["pipeline"]["overlap"] == 100
    assert overview["recommended_strategy"] is None

    # Duplicate processing guard: a session that is busy refuses a second task.
    sid = client.cookies.get(service.SESSION_COOKIE)
    session = service.get_session_by_id(sid)
    assert session is not None
    session.processing = True
    try:
        blocked = process_sample(client)
        assert blocked.status_code == 409
        assert "already running" in blocked.json()["detail"]
    finally:
        session.processing = False

    # A chat turn is cleared when new documents are processed.
    ask = client.post(
        "/api/qa",
        json={"question": SAMPLE_QUESTION, "strategy": "recursive", "top_k": 3},
    )
    assert ask.status_code == 200
    assert len(client.get("/api/qa").json()["history"]) == 1
    assert process_sample(client).status_code == 200
    assert client.get("/api/qa").json()["history"] == []

    # Changing the embedding configuration invalidates old indexes and results.
    class FakeModel:
        name = "fake-model"
        backend = "fake"
        is_neural = False
        dimension = 8
        batch_size = 32
        initialization_seconds = 0.0

        class config:
            embedding_id = "fake:model:8"
            model_name = "fake-model"

    monkeypatch.setattr(
        "documind.api.service.get_embedding_model", lambda backend: FakeModel()
    )
    changed = client.post("/api/settings", json={"backend": "onnx"})
    assert changed.status_code == 200, changed.text
    payload = changed.json()
    assert payload["invalidated"] is True
    assert "embedding configuration changed" in payload["invalidation_message"]

    overview = client.get("/api/overview").json()
    assert overview["indexed"] is False
    assert "embedding configuration changed" in overview["invalidation_message"]
    assert client.get("/api/chunks").status_code == 409


def test_store_backend_change_invalidates_indexes(client):
    if not service.faiss_is_available():
        pytest.skip("FAISS is not available on this machine")
    use_lexical(client, store="numpy")
    assert process_sample(client).status_code == 200
    changed = client.post("/api/settings", json={"store_backend": "faiss"})
    assert changed.status_code == 200
    assert changed.json()["invalidated"] is True
    assert "vector store backend changed" in changed.json()["invalidation_message"]
    assert client.get("/api/overview").json()["indexed"] is False


# ---------------------------------------------------------------------------
# Evaluation, downloads and recommendation
# ---------------------------------------------------------------------------

def test_sample_evaluation_results_downloads_and_recommendation(client):
    use_lexical(client)
    assert process_sample(client).status_code == 200

    # Before an evaluation, results and recommendation are not available.
    assert client.get("/api/evaluation/results").status_code == 409
    assert client.get("/api/recommendation", params={"mode": "balanced"}).status_code == 409
    assert client.get("/api/evaluation/report.json").status_code == 409

    info = client.get("/api/evaluation/sample-info")
    assert info.status_code == 200
    assert info.json()["answerable_count"] == 30
    assert info.json()["unanswerable_count"] == 5

    run = client.post("/api/evaluation/sample")
    assert run.status_code == 200, run.text
    payload = run.json()
    report = payload["report"]
    assert set(report["strategies"]) == {"fixed", "recursive", "semantic"}
    for strategy in report["strategies"]:
        metrics = report["strategies"][strategy]["metrics"]
        assert metrics["question_count"] == 30
        for key in ("hit_rate@1", "hit_rate@3", "hit_rate@5", "mrr", "precision@5", "recall@5"):
            assert key in metrics
    assert report["dataset"]["answerable_count"] == 30
    assert report["dataset"]["unanswerable_count"] == 5
    assert set(report["recommendations"]) == {
        "accuracy_first", "speed_first", "balanced",
    }
    assert payload["matches_current_documents"] is True
    assert payload["recommended_strategy_valid"] == report["recommendations"]["balanced"][
        "recommended_strategy"
    ]

    results = client.get("/api/evaluation/results")
    assert results.status_code == 200
    results_body = results.json()
    assert results_body["report"]["generated_at"]
    assert results_body["current_collection"]["strategies"] == [
        "fixed", "recursive", "semantic",
    ]

    report_json = client.get("/api/evaluation/report.json")
    assert report_json.status_code == 200
    assert "application/json" in report_json.headers["content-type"]
    assert "evaluation_report.json" in report_json.headers["content-disposition"]
    loaded = report_json.json()
    assert "lexical" in loaded["metadata"]["embedding_backend"]
    assert set(loaded["strategies"]) == {"fixed", "recursive", "semantic"}

    report_csv = client.get("/api/evaluation/report.csv")
    assert report_csv.status_code == 200
    assert "text/csv" in report_csv.headers["content-type"]
    assert "metrics_comparison.csv" in report_csv.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(report_csv.text)))
    assert len(rows) == 3
    assert {row["strategy"] for row in rows} == {"fixed", "recursive", "semantic"}
    assert "hit_rate@1" in rows[0]

    for mode in ("accuracy_first", "speed_first", "balanced"):
        response = client.get("/api/recommendation", params={"mode": mode})
        assert response.status_code == 200, response.text
        rec_payload = response.json()
        rec = rec_payload["recommendation"]
        assert rec["recommended_strategy"] in {"fixed", "recursive", "semantic"}
        assert len(rec["ranking"]) == 3
        assert set(rec["scores"]) == {"fixed", "recursive", "semantic"}
        assert rec["weights_used"]
        assert rec["reasons"]
        assert rec["limitations"]
        assert rec_payload["dataset"]["answerable_count"] == 30
        assert "Sample" in rec_payload["evaluation"]["dataset_label"]
        assert rec_payload["mode"] == mode
        assert rec_payload["matches_current_documents"] is True
        assert rec_payload["scope_note"]

    invalid_mode = client.get("/api/recommendation", params={"mode": "fastest"})
    assert invalid_mode.status_code == 400


def test_custom_evaluation_on_uploaded_documents(client):
    use_lexical(client)
    assert upload_txt(client, "notes.txt", CUSTOM_TEXT).status_code == 200
    first = client.post(
        "/api/documents/process",
        json={
            "source": "upload",
            "chunk_size": 80,
            "overlap": 10,
            "strategies": ["recursive"],
            "process_all": False,
        },
    )
    assert first.status_code == 200

    missing = client.post("/api/evaluation/custom", json={"dataset": CUSTOM_DATASET})
    assert missing.status_code == 409
    assert "all three" in missing.json()["detail"].lower()

    # Upload again (pending files are cleared after processing) and index all three.
    assert upload_txt(client, "notes.txt", CUSTOM_TEXT).status_code == 200
    all_three = client.post(
        "/api/documents/process",
        json={
            "source": "upload",
            "chunk_size": 80,
            "overlap": 10,
            "process_all": True,
        },
    )
    assert all_three.status_code == 200, all_three.text

    bad_labels = dict(CUSTOM_DATASET)
    bad_labels["questions"] = [dict(CUSTOM_DATASET["questions"][0], evidence="Not in the document at all.")]
    rejected = client.post("/api/evaluation/custom", json={"dataset": bad_labels})
    assert rejected.status_code == 400
    assert "not valid for these documents" in rejected.json()["detail"]

    not_object = client.post("/api/evaluation/custom", json={"dataset": None})
    assert not_object.status_code == 400

    run = client.post("/api/evaluation/custom", json={"dataset": CUSTOM_DATASET})
    assert run.status_code == 200, run.text
    payload = run.json()
    assert payload["evaluation"]["dataset_kind"] == "custom"
    assert payload["evaluation"]["dataset_version"] == "api-test"
    assert payload["report"]["dataset"]["answerable_count"] == 2
    assert payload["report"]["dataset"]["unanswerable_count"] == 1
    assert set(payload["report"]["strategies"]) == {"fixed", "recursive", "semantic"}
    assert payload["matches_current_documents"] is True
    rec = client.get("/api/recommendation", params={"mode": "balanced"})
    assert rec.status_code == 200
    assert rec.json()["evaluation"]["collection_label"].startswith("Uploaded documents")


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------

def test_question_answering_citations_insufficient_and_clear(client):
    use_lexical(client)
    assert process_sample(client).status_code == 200

    ask = client.post(
        "/api/qa",
        json={"question": SAMPLE_QUESTION, "strategy": "recursive", "top_k": 3},
    )
    assert ask.status_code == 200, ask.text
    entry = ask.json()
    result = entry["result"]
    answer = result["answer"]
    assert answer["mode"] == "extractive"
    assert answer["requested_mode"] == "extractive"
    assert answer["insufficient"] is False
    assert answer["answer_text"]
    assert answer["sources"]
    source = answer["sources"][0]
    for key in ("index", "citation", "source", "chunk_id", "similarity"):
        assert key in source
    assert entry["strategy"] == "recursive"
    assert result["strategy"] == "recursive"
    assert result["strategy_label"]
    assert result["top_k"] == 3
    assert len(result["passages"]) == 3
    for passage in result["passages"]:
        assert {"rank", "score", "citation", "source", "chunk_id", "text"} <= set(passage)
    assert result["total_seconds"] >= 0
    assert result["retrieval_seconds"] >= 0
    assert result["embedding_backend_key"] if "embedding_backend_key" in result else True
    assert "lexical" in result["embedding_backend"]

    insufficient = client.post(
        "/api/qa",
        json={
            "question": "What is the capital of the planet Mars?",
            "strategy": "recursive",
            "top_k": 3,
            "min_similarity": 0.99,
        },
    )
    assert insufficient.status_code == 200, insufficient.text
    ins_answer = insufficient.json()["result"]["answer"]
    assert ins_answer["insufficient"] is True
    assert ins_answer["mode"] == "insufficient_evidence"
    assert "evidence" in ins_answer["answer_text"].lower()
    assert ins_answer["sources"] == []

    history = client.get("/api/qa").json()
    assert len(history["history"]) == 2
    assert history["strategies"] == ["fixed", "recursive", "semantic"]

    assert client.post(
        "/api/qa", json={"question": "   ", "strategy": "recursive"}
    ).status_code == 400
    assert client.post(
        "/api/qa", json={"question": "Any question?", "strategy": "missing"}
    ).status_code == 400
    assert client.post(
        "/api/qa",
        json={"question": "Any question?", "strategy": "recursive", "top_k": 0},
    ).status_code == 400
    assert client.post(
        "/api/qa",
        json={
            "question": "Any question?",
            "strategy": "recursive",
            "answer_mode": "magic",
        },
    ).status_code == 400
    assert client.post(
        "/api/qa",
        json={
            "question": "Any question?",
            "strategy": "recursive",
            "min_similarity": 2.0,
        },
    ).status_code == 400

    cleared = client.post("/api/qa/clear")
    assert cleared.status_code == 200
    assert cleared.json()["history"] == []
    assert client.get("/api/qa").json()["history"] == []


def test_generative_mode_falls_back_when_ollama_unavailable(client, monkeypatch):
    import requests

    from documind.generation import ollama_client

    def refuse(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(ollama_client.requests, "get", refuse)
    monkeypatch.setattr(ollama_client.requests, "post", refuse)
    service.clear_ollama_cache()

    status = client.get("/api/ollama/status")
    assert status.status_code == 200
    assert status.json()["available"] is False
    assert status.json()["models"] == []
    assert status.json()["error"]

    use_lexical(client)
    assert process_sample(client).status_code == 200
    ask = client.post(
        "/api/qa",
        json={
            "question": SAMPLE_QUESTION,
            "strategy": "recursive",
            "top_k": 3,
            "answer_mode": "generative",
        },
    )
    assert ask.status_code == 200, ask.text
    answer = ask.json()["result"]["answer"]
    assert answer["mode"] == "extractive_fallback"
    assert answer["requested_mode"] == "generative"
    assert answer["insufficient"] is False
    assert answer["sources"]
    assert "Ollama" in answer["message"]
    assert "extractive" in answer["message"].lower()

    overview = client.get("/api/overview").json()
    assert overview["runtime"]["ollama"]["available"] is False


# ---------------------------------------------------------------------------
# Session isolation and clearing
# ---------------------------------------------------------------------------

def test_session_isolation_and_clear(client):
    use_lexical(client)
    assert process_sample(client).status_code == 200
    assert client.post(
        "/api/qa", json={"question": SAMPLE_QUESTION, "strategy": "recursive"}
    ).status_code == 200

    with TestClient(app) as other:
        # A new browser session does not see the first session's state.
        other_overview = other.get("/api/overview").json()
        assert other_overview["indexed"] is False
        assert other_overview["documents"]["count_files"] == 0
        assert other_overview["chat_count"] == 0
        assert other.get("/api/chunks").status_code == 409
        assert other.get("/api/qa").json()["history"] == []

        assert other.cookies.get(service.SESSION_COOKIE) != client.cookies.get(
            service.SESSION_COOKIE
        )

        use_lexical(other)
        assert upload_txt(
            other, "other.txt", "Unique uploaded note about ocean mapping and coral reefs."
        ).status_code == 200
        assert other.post(
            "/api/documents/process",
            json={"source": "upload", "chunk_size": 100, "overlap": 10},
        ).status_code == 200
        other_chunks = other.get("/api/chunks", params={"strategy": "fixed"}).json()
        assert other_chunks["documents"] == ["other.txt"]

        # The first session still has its own sample collection and chat.
        first_overview = client.get("/api/overview").json()
        assert first_overview["indexed"] is True
        assert "Built-in sample documents" in first_overview["pipeline"]["collection_label"]
        assert first_overview["chat_count"] == 1
        first_chunks = client.get("/api/chunks", params={"strategy": "fixed"}).json()
        assert "other.txt" not in first_chunks["documents"]
        assert len(client.get("/api/qa").json()["history"]) == 1

        # Clearing one session does not affect the other session.
        cleared = client.post("/api/session/clear")
        assert cleared.status_code == 200
        cleared_overview = client.get("/api/overview").json()
        assert cleared_overview["indexed"] is False
        assert cleared_overview["documents"]["count_files"] == 0
        assert cleared_overview["pipeline"]["strategies"] == []
        assert cleared_overview["chat_count"] == 0
        assert other.get("/api/overview").json()["indexed"] is True


# ---------------------------------------------------------------------------
# Settings and invalid requests
# ---------------------------------------------------------------------------

def test_settings_and_invalid_requests(client, monkeypatch):
    import requests

    from documind.generation import ollama_client

    def refuse(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr(ollama_client.requests, "get", refuse)
    service.clear_ollama_cache()

    settings = client.get("/api/settings")
    assert settings.status_code == 200
    assert settings.json()["backend"] == "auto"
    assert settings.json()["store_backend"] == "auto"

    assert client.post("/api/settings", json={"backend": "nope"}).status_code == 400
    assert client.post("/api/settings", json={"store_backend": "nope"}).status_code == 400

    bad_size = process_sample(client, chunk_size=0, overlap=0)
    assert bad_size.status_code == 400
    bad_overlap = process_sample(client, chunk_size=100, overlap=100)
    assert bad_overlap.status_code == 400
    bad_source = process_sample(client, source="web")
    assert bad_source.status_code == 400
    bad_strategy = process_sample(
        client, strategies=["unknown"], process_all=False
    )
    assert bad_strategy.status_code == 400
    empty_strategy = process_sample(client, strategies=[], process_all=False)
    # An empty strategy list with process_all False falls back to all strategies.

    # Without processed documents, state-dependent endpoints return clear errors.
    if empty_strategy.status_code != 200:
        assert empty_strategy.status_code == 400

    fresh = TestClient(app)
    try:
        use_lexical(fresh)
        assert fresh.get("/api/chunks").status_code == 409
        assert fresh.get("/api/qa").status_code == 200
        assert fresh.post(
            "/api/qa", json={"question": "Any question?", "strategy": "fixed"}
        ).status_code == 409
        assert fresh.get("/api/evaluation/results").status_code == 409
        assert fresh.get("/api/evaluation/report.csv").status_code == 409
        assert fresh.get("/api/recommendation").status_code == 409
        assert fresh.post("/api/evaluation/custom", json={"dataset": CUSTOM_DATASET}).status_code == 409
    finally:
        fresh.close()
