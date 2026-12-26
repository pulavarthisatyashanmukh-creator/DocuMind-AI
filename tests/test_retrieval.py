"""Week 2 tests: semantic, BM25, hybrid (RRF) and MMR retrieval pipelines."""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from documind.api import service
from documind.chunking.base import Chunk
from documind.embeddings import EmbeddingModel
from documind.generation.qa import ask_question
from documind.models import Document
from documind.pipeline import RAGPipeline
from documind.retrieval import (
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RRF_K,
    RETRIEVAL_METHODS,
    BM25Index,
    bm25_search,
    mmr_select,
    rrf_fuse,
    tokenize,
    validate_mmr_lambda,
    validate_retrieval_method,
)
from main import app

DOC_A = (
    "Python is a programming language. Python lists store ordered items. "
    "Python is used for data analysis and machine learning."
)
DOC_B = (
    "Retrieval augmented generation finds text and gives it to a model. "
    "BM25 is a keyword retrieval method. Semantic search uses embeddings."
)
SAMPLE_QUERY = "What is retrieval augmented generation?"


def make_chunk(chunk_id, text, source="doc.txt", strategy="fixed", start=0):
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        page_number=None,
        strategy=strategy,
        start_char=start,
        end_char=start + len(text),
    )


@pytest.fixture(scope="module")
def pipeline():
    model = EmbeddingModel(backend="lexical")
    pipe = RAGPipeline(embedding_model=model, store_backend="numpy")
    docs = [
        Document(text=DOC_A, source="python.txt", doc_type="txt"),
        Document(text=DOC_B, source="rag.txt", doc_type="txt"),
    ]
    for strategy in ("fixed", "recursive"):
        pipe.index_documents(docs, strategy=strategy, chunk_size=60, overlap=10)
    return pipe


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


def process_sample(client):
    response = client.post(
        "/api/documents/process",
        json={
            "source": "sample",
            "chunk_size": 500,
            "overlap": 100,
            "strategies": [],
            "process_all": True,
        },
    )
    assert response.status_code == 200, response.text
    return response


# ---------------------------------------------------------------------------
# BM25
# ---------------------------------------------------------------------------

def test_bm25_keyword_ranking_and_hand_calculated_score():
    chunks = [
        make_chunk("a", "Python is a programming language. Python is popular."),
        make_chunk("b", "Lists store ordered items."),
        make_chunk("c", "Python lists and Python code."),
    ]
    index = BM25Index(chunks)
    assert index.k1 == 1.5
    assert index.b == 0.75
    assert tokenize("Python, lists!") == ["python", "lists"]

    results = index.search("python", top_k=3)
    assert [result.chunk.chunk_id for result in results] == ["c", "a"]
    assert [result.rank for result in results] == [1, 2]
    assert results[0].score > results[1].score > 0.0

    # Hand calculation for chunk c: N=3, df=2, tf=2, dl=5, avgdl=(8+4+5)/3.
    avgdl = (8 + 4 + 5) / 3
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    expected = idf * 2.0 * (1.5 + 1.0) / (
        2.0 + 1.5 * (1 - 0.75 + 0.75 * 5 / avgdl)
    )
    assert results[0].score == pytest.approx(expected)

    # Both terms in the query help the matching chunk.
    assert index.search("python lists", top_k=1)[0].chunk.chunk_id == "c"
    assert bm25_search("ordered items", chunks, top_k=1)[0].chunk.chunk_id == "b"


def test_bm25_handles_empty_query_missing_terms_and_empty_index():
    empty = BM25Index([])
    assert empty.document_count == 0
    assert empty.average_document_length == 0.0
    assert empty.idf("python") == 0.0
    assert empty.search("python", top_k=3) == []
    assert empty.ranked_indices("python", 3) == []

    chunks = [make_chunk("a", "Python lists."), make_chunk("b", "Semantic search.")]
    index = BM25Index(chunks)
    assert index.search("", top_k=3) == []
    assert index.search("   ", top_k=3) == []
    assert index.search("zzzznotfound", top_k=3) == []
    assert index.search("python zzzznotfound", top_k=3)[0].chunk.chunk_id == "a"
    assert index.scores("python").shape == (2,)
    assert np.all(index.scores("") == 0.0)

    with pytest.raises(TypeError):
        index.scores(None)
    with pytest.raises(TypeError):
        tokenize(None)
    with pytest.raises(ValueError):
        index.search("python", top_k=0)
    with pytest.raises(ValueError):
        BM25Index(chunks, k1=0.0)
    with pytest.raises(ValueError):
        BM25Index(chunks, b=1.5)


# ---------------------------------------------------------------------------
# Hybrid (RRF)
# ---------------------------------------------------------------------------

def test_rrf_fuse_equal_weights_and_rank_constant():
    assert DEFAULT_RRF_K == 60
    fused = rrf_fuse([[7, 8, 9], [8, 7]])
    scores = dict(fused)
    assert [item[0] for item in fused] == [7, 8, 9]
    assert scores[7] == pytest.approx(1 / 61 + 1 / 62)
    assert scores[8] == pytest.approx(1 / 62 + 1 / 61)
    assert scores[9] == pytest.approx(1 / 63)
    # An item in both lists outranks an item in one list only.
    assert scores[7] > scores[9]

    weighted = dict(rrf_fuse([[1, 2]], k=10, weights=[2.0]))
    assert weighted[1] == pytest.approx(2 / 11)
    assert weighted[2] == pytest.approx(2 / 12)
    assert rrf_fuse([]) == []
    assert rrf_fuse([[], []]) == []

    with pytest.raises(ValueError):
        rrf_fuse([[1]], k=-1)
    with pytest.raises(ValueError):
        rrf_fuse([[1]], weights=[1.0, 2.0])
    with pytest.raises(ValueError):
        rrf_fuse([[1]], weights=[-1.0])


# ---------------------------------------------------------------------------
# MMR
# ---------------------------------------------------------------------------

def test_mmr_balances_relevance_and_diversity():
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    candidates = np.array(
        [
            [0.8, 0.6, 0.0],      # 0: most relevant
            [0.79, 0.613, 0.0],   # 1: near duplicate of 0
            [0.6, 0.0, 0.8],      # 2: less relevant, different direction
        ],
        dtype=np.float32,
    )
    assert DEFAULT_MMR_LAMBDA == 0.5

    default = mmr_select(query, candidates, top_k=2)
    assert [position for position, _ in default] == [0, 2]
    assert default[0][1] == pytest.approx(0.8, abs=1e-3)

    pure_relevance = mmr_select(query, candidates, top_k=2, lambda_=1.0)
    assert [position for position, _ in pure_relevance] == [0, 1]

    pure_diversity = mmr_select(query, candidates, top_k=2, lambda_=0.0)
    assert [position for position, _ in pure_diversity] == [0, 2]

    limited = mmr_select(query, candidates, top_k=10)
    assert len(limited) == 3
    assert mmr_select(query, np.zeros((0, 3), dtype=np.float32), top_k=2) == []

    with pytest.raises(ValueError):
        mmr_select(query, candidates, top_k=0)
    for bad in (-0.1, 1.1, "0.5", True, float("nan")):
        with pytest.raises(ValueError):
            mmr_select(query, candidates, top_k=2, lambda_=bad)
    with pytest.raises(ValueError):
        mmr_select(np.array([1.0, 0.0], dtype=np.float32), candidates, top_k=1)
    with pytest.raises(ValueError):
        mmr_select(np.array([np.nan, 0.0, 0.0], dtype=np.float32), candidates, top_k=1)


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------

def test_pipeline_supports_all_four_methods(pipeline):
    for method in RETRIEVAL_METHODS:
        response = pipeline.search(
            "Python programming language",
            strategy="fixed",
            top_k=2,
            method=method,
        )
        assert response.retrieval_method == method
        assert response.retrieval_method_label
        assert response.score_label
        assert len(response.results) == 2
        assert [result.rank for result in response.results] == [1, 2]
        scores = [result.score for result in response.results]
        assert scores == sorted(scores, reverse=True)
        assert response.query_embedding_seconds >= 0.0
        assert response.search_seconds >= 0.0
        assert response.mmr_lambda == (0.5 if method == "mmr" else None)

        payload = response.to_dict()
        assert payload["retrieval_method"] == method
        assert payload["retrieval_method_label"] == response.retrieval_method_label
        assert payload["score_label"] == response.score_label
        assert payload["mmr_lambda"] == response.mmr_lambda
        for key in (
            "rank", "score", "score_label", "chunk_id", "source", "page_number",
            "citation", "start_char", "end_char", "strategy", "text",
        ):
            assert key in payload["results"][0]


def test_semantic_is_default_and_method_specific_behaviour(pipeline):
    default = pipeline.search("Python programming language", strategy="fixed", top_k=3)
    explicit = pipeline.search(
        "Python programming language", strategy="fixed", top_k=3, method="semantic"
    )
    assert default.retrieval_method == "semantic"
    assert [r.chunk.chunk_id for r in default.results] == [
        r.chunk.chunk_id for r in explicit.results
    ]
    assert [r.score for r in default.results] == [r.score for r in explicit.results]
    assert "Cosine" in default.score_label
    assert explicit.mmr_lambda is None

    bm25 = pipeline.search(
        "Python programming language", strategy="fixed", top_k=3, method="bm25"
    )
    assert bm25.query_embedding_seconds == 0.0
    assert "BM25" in bm25.score_label
    assert bm25.results
    assert all(result.score > 0.0 for result in bm25.results)
    assert "Python" in bm25.results[0].chunk.text

    missing = pipeline.search(
        "zzzznotfound", strategy="fixed", top_k=3, method="bm25"
    )
    assert missing.results == []

    mmr = pipeline.search(
        "Python programming language",
        strategy="fixed",
        top_k=3,
        method="mmr",
        mmr_lambda=0.2,
    )
    assert mmr.mmr_lambda == 0.2
    assert "lambda=0.2" in mmr.score_label
    assert "RRF" in pipeline.search(
        "Python", strategy="fixed", top_k=2, method="hybrid"
    ).score_label


def test_retrieval_reuses_existing_indexes_and_embeddings(pipeline):
    indexed = pipeline.get_index("fixed")
    store_before = indexed.store
    vector_count = len(store_before)
    bm25_before = pipeline.get_bm25_index("fixed")
    for method in RETRIEVAL_METHODS:
        pipeline.search(
            "Python programming language", strategy="fixed", top_k=2, method=method
        )
    assert pipeline.get_index("fixed").store is store_before
    assert len(indexed.store) == vector_count
    assert pipeline.get_bm25_index("fixed") is bm25_before


def test_pipeline_rejects_invalid_retrieval_inputs(pipeline):
    for bad_method in ("", "magic", None, 5):
        with pytest.raises(ValueError):
            pipeline.search("Python", strategy="fixed", method=bad_method)
    for bad_lambda in (-0.1, 1.1, "0.5", True, float("nan")):
        with pytest.raises(ValueError):
            pipeline.search(
                "Python", strategy="fixed", method="mmr", mmr_lambda=bad_lambda
            )
    with pytest.raises(ValueError):
        pipeline.search("   ", strategy="fixed", method="bm25")
    with pytest.raises(ValueError):
        pipeline.search("Python", strategy="fixed", method="semantic", top_k=0)
    with pytest.raises(KeyError):
        pipeline.search("Python", strategy="missing", method="hybrid")

    assert validate_retrieval_method(" BM25 ") == "bm25"
    assert validate_mmr_lambda(0) == 0.0
    with pytest.raises(ValueError):
        validate_retrieval_method("magic")
    with pytest.raises(ValueError):
        validate_mmr_lambda(2.0)


def test_empty_collection_returns_empty_results_for_all_methods():
    model = EmbeddingModel(backend="lexical")
    pipe = RAGPipeline(embedding_model=model, store_backend="numpy")
    pipe.index_documents([], strategy="fixed")
    for method in RETRIEVAL_METHODS:
        response = pipe.search("anything here", strategy="fixed", method=method)
        assert response.results == []
        assert response.retrieval_method == method


# ---------------------------------------------------------------------------
# Question answering with retrieval methods
# ---------------------------------------------------------------------------

def test_ask_question_supports_all_methods_and_returns_method_metadata(pipeline):
    question = "What does retrieval augmented generation do?"
    for method in RETRIEVAL_METHODS:
        result = ask_question(
            pipeline,
            question,
            strategy="fixed",
            top_k=2,
            retrieval_method=method,
        )
        assert result.retrieval_method == method
        data = result.to_dict()
        assert data["retrieval_method"] == method
        assert data["retrieval_method_label"]
        assert data["score_label"] == result.response.score_label
        assert data["mmr_lambda"] == (0.5 if method == "mmr" else None)
        assert len(data["passages"]) == 2
        for passage in data["passages"]:
            assert passage["score_label"] == result.response.score_label
        assert data["embedding_backend"] == result.response.embedding_backend
        assert result.retrieval_seconds >= 0.0


def test_min_similarity_threshold_applies_to_semantic_only(pipeline):
    question = "What does retrieval augmented generation do?"
    semantic = pipeline.search(question, "fixed", top_k=2, method="semantic")
    assert 0.0 <= semantic.results[0].score < 1.0

    strict = ask_question(
        pipeline,
        question,
        "fixed",
        top_k=4,
        min_similarity=1.0,
        retrieval_method="semantic",
    )
    assert strict.answer.insufficient is True
    assert strict.answer.mode == "insufficient_evidence"

    for method in ("bm25", "hybrid", "mmr"):
        loose = ask_question(
            pipeline,
            question,
            "fixed",
            top_k=4,
            min_similarity=1.0,
            retrieval_method=method,
        )
        assert loose.answer.insufficient is False
        assert loose.answer.mode == "extractive"


# ---------------------------------------------------------------------------
# API endpoint and chat
# ---------------------------------------------------------------------------

def test_retrieval_search_endpoint_all_methods(client):
    use_lexical(client)
    process_sample(client)
    for method in RETRIEVAL_METHODS:
        response = client.post(
            "/api/retrieval/search",
            json={
                "query": SAMPLE_QUERY,
                "strategy": "recursive",
                "top_k": 4,
                "retrieval_method": method,
                "mmr_lambda": 0.5,
            },
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["query"] == SAMPLE_QUERY
        assert payload["strategy"] == "recursive"
        assert payload["retrieval_method"] == method
        assert payload["retrieval_method_label"]
        assert payload["score_label"]
        assert payload["top_k"] == 4
        assert payload["count"] == len(payload["results"]) == 4
        assert payload["query_embedding_seconds"] >= 0.0
        assert payload["search_seconds"] >= 0.0
        assert payload["retrieval_seconds"] >= 0.0
        assert payload["retrieval_seconds"] == pytest.approx(
            payload["query_embedding_seconds"] + payload["search_seconds"], abs=1e-3
        )
        if method == "semantic":
            assert "Cosine" in payload["score_label"]
            assert payload["mmr_lambda"] is None
        elif method == "bm25":
            assert "BM25" in payload["score_label"]
            assert payload["query_embedding_seconds"] == 0.0
            assert payload["mmr_lambda"] is None
        elif method == "hybrid":
            assert "RRF" in payload["score_label"]
            assert payload["mmr_lambda"] is None
        else:
            assert "MMR" in payload["score_label"]
            assert payload["mmr_lambda"] == 0.5
        assert [row["rank"] for row in payload["results"]] == [1, 2, 3, 4]
        scores = [row["score"] for row in payload["results"]]
        assert scores == sorted(scores, reverse=True)
        for row in payload["results"]:
            assert {
                "rank", "score", "score_label", "chunk_id", "source",
                "page_number", "citation", "start_char", "end_char",
                "strategy", "text",
            } <= set(row)
            assert row["score_label"] == payload["score_label"]
            assert row["text"]
            assert row["source"]


def test_retrieval_search_defaults_and_validation(client):
    use_lexical(client)
    process_sample(client)
    default = client.post(
        "/api/retrieval/search", json={"query": SAMPLE_QUERY, "strategy": "recursive"}
    )
    assert default.status_code == 200, default.text
    data = default.json()
    assert data["retrieval_method"] == "semantic"
    assert data["top_k"] == 5
    assert len(data["results"]) == 5
    explicit = client.post(
        "/api/retrieval/search",
        json={
            "query": SAMPLE_QUERY,
            "strategy": "recursive",
            "retrieval_method": "semantic",
        },
    )
    assert [row["chunk_id"] for row in explicit.json()["results"]] == [
        row["chunk_id"] for row in data["results"]
    ]

    missing = client.post(
        "/api/retrieval/search",
        json={
            "query": "zzzznotfound quantum",
            "strategy": "recursive",
            "retrieval_method": "bm25",
        },
    )
    assert missing.status_code == 200
    assert missing.json()["results"] == []
    assert missing.json()["count"] == 0

    bad_cases = [
        ({"query": "   ", "strategy": "recursive"}, "type a query first"),
        ({"query": SAMPLE_QUERY, "strategy": ""}, "choose a chunking strategy"),
        ({"query": SAMPLE_QUERY, "strategy": "missing"}, "no index for strategy"),
        (
            {"query": SAMPLE_QUERY, "strategy": "recursive", "retrieval_method": "magic"},
            "unknown retrieval method",
        ),
        ({"query": SAMPLE_QUERY, "strategy": "recursive", "top_k": 0}, "top_k"),
        ({"query": SAMPLE_QUERY, "strategy": "recursive", "top_k": 11}, "top_k"),
        (
            {
                "query": SAMPLE_QUERY,
                "strategy": "recursive",
                "retrieval_method": "mmr",
                "mmr_lambda": 1.5,
            },
            "mmr_lambda",
        ),
        (
            {
                "query": SAMPLE_QUERY,
                "strategy": "recursive",
                "retrieval_method": "mmr",
                "mmr_lambda": -0.1,
            },
            "mmr_lambda",
        ),
    ]
    for body, expected in bad_cases:
        response = client.post("/api/retrieval/search", json=body)
        assert response.status_code == 400, (body, response.text)
        assert expected in response.json()["detail"].lower(), response.json()


def test_retrieval_search_requires_indexed_documents(client):
    use_lexical(client)
    response = client.post(
        "/api/retrieval/search",
        json={"query": SAMPLE_QUERY, "strategy": "recursive"},
    )
    assert response.status_code == 409
    assert "Process documents" in response.json()["detail"]


def test_chat_with_all_retrieval_methods_and_threshold_behaviour(client):
    use_lexical(client)
    process_sample(client)
    for method in RETRIEVAL_METHODS:
        response = client.post(
            "/api/qa",
            json={
                "question": SAMPLE_QUERY,
                "strategy": "recursive",
                "top_k": 3,
                "retrieval_method": method,
                "mmr_lambda": 0.5,
            },
        )
        assert response.status_code == 200, response.text
        entry = response.json()
        result = entry["result"]
        assert entry["retrieval_method"] == method
        assert result["retrieval_method"] == method
        assert result["retrieval_method_label"]
        assert result["score_label"]
        assert result["mmr_lambda"] == (0.5 if method == "mmr" else None)
        assert len(result["passages"]) == 3
        for passage in result["passages"]:
            assert passage["score_label"] == result["score_label"]
        assert result["answer"]["mode"] == "extractive"
    history = client.get("/api/qa").json()["history"]
    assert [entry["result"]["retrieval_method"] for entry in history] == list(
        RETRIEVAL_METHODS
    )

    legacy = client.post(
        "/api/qa", json={"question": SAMPLE_QUERY, "strategy": "recursive"}
    )
    assert legacy.status_code == 200
    assert legacy.json()["result"]["retrieval_method"] == "semantic"

    strict_semantic = client.post(
        "/api/qa",
        json={
            "question": SAMPLE_QUERY,
            "strategy": "recursive",
            "top_k": 3,
            "min_similarity": 1.0,
            "retrieval_method": "semantic",
        },
    )
    assert strict_semantic.status_code == 200
    assert strict_semantic.json()["result"]["answer"]["insufficient"] is True
    for method in ("bm25", "hybrid", "mmr"):
        loose = client.post(
            "/api/qa",
            json={
                "question": SAMPLE_QUERY,
                "strategy": "recursive",
                "top_k": 3,
                "min_similarity": 1.0,
                "retrieval_method": method,
            },
        )
        assert loose.status_code == 200, loose.text
        assert loose.json()["result"]["answer"]["insufficient"] is False

    assert client.post(
        "/api/qa",
        json={"question": SAMPLE_QUERY, "strategy": "recursive", "retrieval_method": "magic"},
    ).status_code == 400
    assert client.post(
        "/api/qa",
        json={
            "question": SAMPLE_QUERY,
            "strategy": "recursive",
            "retrieval_method": "mmr",
            "mmr_lambda": 2.0,
        },
    ).status_code == 400


def test_frontend_has_retrieval_comparison_and_method_controls(client):
    page = client.get("/")
    assert page.status_code == 200
    html = page.text
    for marker in (
        "Retrieval Comparison",
        "compareQuery",
        "compareStrategy",
        "compareTopK",
        "compareLambda",
        "compareBtn",
        "chatMethod",
        "chatLambda",
        "chatMinSim",
    ):
        assert marker in html
    script = client.get("/js/app.js")
    assert script.status_code == 200
    js = script.text
    for marker in (
        "/api/retrieval/search",
        "runComparison",
        "syncChatMethod",
        "chatMethod",
        "retrieval_method",
        "mmr_lambda",
        "Retrieval Comparison",
    ):
        assert marker in js
    assert ".innerHTML" not in js
    css = client.get("/css/style.css")
    assert css.status_code == 200
    assert ".compare-card" in css.text
