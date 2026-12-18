"""Phase 4 tests: end-to-end retrieval pipeline."""

import numpy as np
import pytest

from documind.config import SAMPLE_DOCS_DIR
from documind.embeddings import EmbeddingModel
from documind.embeddings.onnx_embedder import ONNX_MODEL_DIR, missing_onnx_files
from documind.ingestion.loaders import load_directory
from documind.models import Document
from documind.pipeline import SUPPORTED_STRATEGIES, RAGPipeline, build_chunker
from documind.vectorstore import IncompatibleIndexError


@pytest.fixture(scope="module")
def sample_docs():
    return load_directory(SAMPLE_DOCS_DIR, skip_errors=False)


def onnx_ready() -> bool:
    if missing_onnx_files(ONNX_MODEL_DIR):
        return False
    try:
        import onnxruntime  # noqa: F401
    except Exception:
        return False
    return True


@pytest.fixture(scope="module")
def lexical_pipeline(sample_docs):
    model = EmbeddingModel(backend="lexical")
    pipeline = RAGPipeline(embedding_model=model, store_backend="numpy")
    for strategy in SUPPORTED_STRATEGIES:
        pipeline.index_documents(sample_docs, strategy=strategy)
    return pipeline


# ---------------------------------------------------------------------------
# End-to-end retrieval with the lexical fallback (always available)
# ---------------------------------------------------------------------------

def test_pipeline_builds_one_index_per_strategy(lexical_pipeline):
    assert lexical_pipeline.strategies == list(SUPPORTED_STRATEGIES)
    for strategy in SUPPORTED_STRATEGIES:
        indexed = lexical_pipeline.get_index(strategy)
        assert indexed.strategy == strategy
        assert len(indexed.chunks) == len(indexed.store) > 0
        assert indexed.store.backend_name == "numpy"
        assert indexed.store.embedding_config["backend"] == "lexical"
        assert indexed.store.chunking_config == {
            "strategy": strategy,
            "chunk_size": 500,
            "overlap": 100,
        }
        assert all(c.strategy == strategy for c in indexed.chunks)


def test_pipeline_search_returns_ranked_results_with_citations(lexical_pipeline):
    response = lexical_pipeline.search("Python programming language", strategy="fixed", top_k=4)
    assert response.query == "Python programming language"
    assert response.strategy == "fixed"
    assert response.embedding_backend == lexical_pipeline.embedding_model.name
    assert response.embedding_id == "lexical:lexical-hash:512"
    assert response.vector_store_backend == "numpy"
    assert response.query_embedding_seconds >= 0.0
    assert response.search_seconds >= 0.0
    assert len(response.results) == 4
    scores = [r.score for r in response.results]
    assert scores == sorted(scores, reverse=True)
    assert [r.rank for r in response.results] == [1, 2, 3, 4]
    for result in response.results:
        chunk = result.chunk
        assert chunk.source.endswith((".txt", ".pdf"))
        assert chunk.start_char < chunk.end_char
        assert chunk.text == chunk.text.strip()
        if chunk.source.endswith(".pdf"):
            assert chunk.page_number in (1, 2, 3)
            assert chunk.citation == f"{chunk.source} (page {chunk.page_number})"
        else:
            assert chunk.page_number is None
            assert chunk.citation == chunk.source
    assert "Python" in response.results[0].chunk.text


def test_pipeline_results_are_deterministic(lexical_pipeline):
    first = lexical_pipeline.search("What is machine learning?", strategy="recursive", top_k=5)
    second = lexical_pipeline.search("What is machine learning?", strategy="recursive", top_k=5)
    assert [r.chunk.chunk_id for r in first.results] == [
        r.chunk.chunk_id for r in second.results
    ]
    assert [r.score for r in first.results] == [r.score for r in second.results]


def test_pipeline_reuses_indexes_and_same_embedding_for_chunks_and_queries(lexical_pipeline):
    indexed = lexical_pipeline.get_index("fixed")
    store_before = indexed.store
    vector_count = len(indexed.store)
    lexical_pipeline.search("Python lists", strategy="fixed")
    lexical_pipeline.search("Training a model", strategy="fixed")
    assert lexical_pipeline.get_index("fixed").store is store_before
    assert len(indexed.store) == vector_count
    assert lexical_pipeline.get_index("semantic").chunker.embedder is (
        lexical_pipeline.embedding_model.embedder
    )


def test_search_all_runs_every_strategy(lexical_pipeline):
    responses = lexical_pipeline.search_all("neural networks", top_k=2)
    assert set(responses) == set(SUPPORTED_STRATEGIES)
    for strategy, response in responses.items():
        assert response.strategy == strategy
        assert len(response.results) == 2
    assert responses["semantic"].strategy_label.startswith("lexical sentence-similarity")


def test_pipeline_rejects_invalid_queries_and_unknown_strategy(lexical_pipeline):
    for bad in ("", "   ", None, 42):
        with pytest.raises(ValueError):
            lexical_pipeline.search(bad, strategy="fixed")
    with pytest.raises(ValueError):
        lexical_pipeline.search("Python", strategy="fixed", top_k=0)
    with pytest.raises(KeyError):
        lexical_pipeline.search("Python", strategy="missing")
    with pytest.raises(ValueError):
        build_chunker("unknown")


def test_empty_document_collection_gives_empty_results():
    model = EmbeddingModel(backend="lexical")
    pipeline = RAGPipeline(embedding_model=model, store_backend="numpy")
    indexed = pipeline.index_documents([], strategy="fixed")
    assert len(indexed.store) == 0
    assert pipeline.search("anything here", strategy="fixed").results == []


def test_search_response_to_dict_is_json_friendly(lexical_pipeline):
    response = lexical_pipeline.search("Python", strategy="fixed", top_k=1)
    data = response.to_dict()
    assert data["results"][0]["score"] == round(response.results[0].score, 4)
    assert data["results"][0]["source"] == response.results[0].chunk.source


# ---------------------------------------------------------------------------
# Persistence and configuration compatibility
# ---------------------------------------------------------------------------

def test_pipeline_saves_and_loads_indexes(lexical_pipeline, tmp_path):
    model = EmbeddingModel(backend="lexical")
    pipeline = RAGPipeline(embedding_model=model, store_backend="numpy")
    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    pipeline.index_documents(docs, strategy="recursive", chunk_size=300, overlap=50, persist_dir=tmp_path)

    reloaded_pipeline = RAGPipeline(embedding_model=model, store_backend="auto")
    indexed = reloaded_pipeline.load_index(tmp_path / "recursive", strategy="recursive")
    assert indexed.store.backend_name == "numpy"
    assert indexed.chunker.chunk_size == 300
    assert indexed.chunker.overlap == 50
    assert len(indexed.chunks) == len(indexed.store)

    original = pipeline.search("retrieval", strategy="recursive", top_k=3)
    loaded = reloaded_pipeline.search("retrieval", strategy="recursive", top_k=3)
    assert [r.chunk.chunk_id for r in original.results] == [
        r.chunk.chunk_id for r in loaded.results
    ]
    assert [r.score for r in original.results] == pytest.approx(
        [r.score for r in loaded.results]
    )


def test_pipeline_rejects_index_with_other_embedding_config(lexical_pipeline, tmp_path):
    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    lexical_pipeline.index_documents(docs, strategy="fixed", persist_dir=tmp_path)

    # Same backend but different model identity.
    fake_config = dict(lexical_pipeline.embedding_model.config.to_dict())
    fake_config["embedding_id"] = "onnx:all-MiniLM-L6-v2:384"
    fake_config["backend"] = "onnx"
    fake_config["model_name"] = "all-MiniLM-L6-v2"
    fake_config["dimension"] = 384
    import json

    from documind.vectorstore.base import METADATA_FILE

    metadata_path = tmp_path / "fixed" / METADATA_FILE
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["embedding_config"] = fake_config
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    other_pipeline = RAGPipeline(
        embedding_model=EmbeddingModel(backend="lexical"), store_backend="auto"
    )
    with pytest.raises(IncompatibleIndexError, match="embedding"):
        other_pipeline.load_index(tmp_path / "fixed", strategy="fixed")


def test_pipeline_load_rejects_wrong_dimension(tmp_path):
    model = EmbeddingModel(backend="lexical")
    pipeline = RAGPipeline(embedding_model=model, store_backend="numpy")
    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    pipeline.index_documents(docs, strategy="fixed", persist_dir=tmp_path)

    import json

    from documind.vectorstore.base import METADATA_FILE

    metadata_path = tmp_path / "fixed" / METADATA_FILE
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["embedding_config"]["dimension"] = 384
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(IncompatibleIndexError):
        RAGPipeline(embedding_model=model).load_index(tmp_path / "fixed")


# ---------------------------------------------------------------------------
# Neural retrieval with ONNX Runtime (skipped when unavailable)
# ---------------------------------------------------------------------------

requires_onnx = pytest.mark.skipif(
    not onnx_ready(), reason="ONNX Runtime or ONNX model files are not available"
)


@requires_onnx
def test_neural_pipeline_retrieves_expected_sources(sample_docs):
    model = EmbeddingModel(backend="onnx")
    assert model.backend == "onnx"
    assert model.dimension == 384
    pipeline = RAGPipeline(embedding_model=model, store_backend="auto")
    for strategy in SUPPORTED_STRATEGIES:
        pipeline.index_documents(sample_docs, strategy=strategy)

    questions = [
        ("What is Python used for?", "python_basics.txt"),
        ("What is artificial intelligence?", "artificial_intelligence.txt"),
        ("What is machine learning?", "machine_learning.txt"),
        ("What is retrieval augmented generation?", "retrieval_augmented_generation.pdf"),
        (
            "How can a system find useful text pieces and give them to a language model?",
            "retrieval_augmented_generation.pdf",
        ),
    ]
    for query, expected_source in questions:
        for strategy in SUPPORTED_STRATEGIES:
            response = pipeline.search(query, strategy, top_k=3)
            assert response.vector_store_backend == (
                "faiss" if __import__("documind.vectorstore", fromlist=["faiss_is_available"]).faiss_is_available() else "numpy"
            )
            assert len(response.results) == 3
            sources = [result.chunk.source for result in response.results]
            assert expected_source in sources, (
                f"{strategy} did not retrieve {expected_source} for: {query}"
            )
            scores = [result.score for result in response.results]
            assert scores == sorted(scores, reverse=True)
            assert all(-1.0 <= score <= 1.0 for score in scores)
            assert all(isinstance(r.chunk.start_char, int) for r in response.results)


@requires_onnx
def test_neural_and_lexical_embeddings_are_never_mixed(tmp_path, sample_docs):
    docs = sample_docs[:2]
    neural = RAGPipeline(embedding_model=EmbeddingModel(backend="onnx"), store_backend="numpy")
    neural.index_documents(docs, strategy="fixed", persist_dir=tmp_path)

    lexical_pipeline = RAGPipeline(
        embedding_model=EmbeddingModel(backend="lexical"), store_backend="numpy"
    )
    with pytest.raises(IncompatibleIndexError):
        lexical_pipeline.load_index(tmp_path / "fixed")


@requires_onnx
def test_neural_embedding_model_is_deterministic_in_pipeline(sample_docs):
    model = EmbeddingModel(backend="onnx")
    pipeline = RAGPipeline(embedding_model=model, store_backend="numpy")
    pipeline.index_documents(sample_docs, strategy="fixed")
    first = pipeline.search("Python lists and tuples", strategy="fixed", top_k=3)
    second = pipeline.search("Python lists and tuples", strategy="fixed", top_k=3)
    assert [r.chunk.chunk_id for r in first.results] == [
        r.chunk.chunk_id for r in second.results
    ]
    assert [r.score for r in first.results] == pytest.approx(
        [r.score for r in second.results]
    )
