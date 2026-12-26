"""Phase 4 tests: embedding backends, normalization, batching and fallback."""

import builtins

import numpy as np
import pytest

from documind.chunking import FixedSizeChunker
from documind.embeddings import (
    EmbeddingConfig,
    EmbeddingModel,
    LexicalHashEmbedder,
    clear_embedder_cache,
    create_sentence_embedder,
    get_backend_error,
    normalize_rows,
)
from documind.embeddings.embedder import clear_embedding_model_cache, get_embedding_model
from documind.embeddings.onnx_embedder import ONNX_MODEL_DIR, missing_onnx_files
from documind.models import Document


def onnx_ready() -> bool:
    if missing_onnx_files(ONNX_MODEL_DIR):
        return False
    try:
        import onnxruntime  # noqa: F401
        from tokenizers import Tokenizer  # noqa: F401
    except Exception:
        return False
    return True


requires_onnx = pytest.mark.skipif(
    not onnx_ready(), reason="ONNX Runtime or ONNX model files are not available"
)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def test_normalize_rows_unit_length_and_zero_rows():
    matrix = np.array([[3.0, 4.0], [0.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    result = normalize_rows(matrix)
    assert result.dtype == np.float32
    assert np.linalg.norm(result[0]) == pytest.approx(1.0)
    assert np.linalg.norm(result[2]) == pytest.approx(1.0)
    assert np.all(result[1] == 0.0)


def test_normalize_rows_rejects_nan_and_inf():
    with pytest.raises(ValueError):
        normalize_rows(np.array([[np.nan, 1.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        normalize_rows(np.array([[np.inf, 1.0]], dtype=np.float32))


def test_normalize_rows_handles_empty_matrix():
    empty = np.zeros((0, 4), dtype=np.float32)
    assert normalize_rows(empty).shape == (0, 4)


# ---------------------------------------------------------------------------
# Lexical backend
# ---------------------------------------------------------------------------

def test_lexical_embedding_is_deterministic_across_instances():
    texts = ["Python lists hold ordered items", "Neural nets learn from data", ""]
    first = LexicalHashEmbedder().embed(texts)
    second = LexicalHashEmbedder().embed(texts)
    assert np.array_equal(first, second)
    assert first.shape == (3, 512)
    assert np.linalg.norm(first[2]) == 0.0


def test_lexical_model_is_labeled_and_marked_as_fallback():
    model = EmbeddingModel(backend="lexical")
    assert model.backend == "lexical"
    assert model.is_neural is False
    assert model.config.embedding_id == "lexical:lexical-hash:512"
    assert model.config.normalized is True
    assert "not neural" in model.name


def test_embedding_model_batch_size_gives_identical_vectors():
    texts = ["One sentence here.", "Another sentence.", "Third one.", "Fourth."]
    small = EmbeddingModel(backend="lexical", batch_size=1).embed_texts(texts)
    large = EmbeddingModel(backend="lexical", batch_size=10).embed_texts(texts)
    assert np.array_equal(small, large)
    assert small.shape == (4, 512)
    assert np.allclose(np.linalg.norm(small, axis=1), 1.0, atol=1e-5)


def test_embedding_model_handles_empty_inputs():
    model = EmbeddingModel(backend="lexical")
    assert model.embed_texts([]).shape == (0, 512)
    assert model.embed_chunks([]).shape == (0, 512)


def test_embedding_model_rejects_bad_inputs():
    model = EmbeddingModel(backend="lexical")
    with pytest.raises(TypeError):
        model.embed_texts(["ok", 3])
    with pytest.raises(ValueError):
        model.embed_query("")
    with pytest.raises(ValueError):
        model.embed_query("   ")
    with pytest.raises(TypeError):
        model.embed_query(None)
    with pytest.raises(ValueError):
        EmbeddingModel(backend="lexical", batch_size=0)
    with pytest.raises(ValueError):
        EmbeddingModel(backend="lexical", batch_size=True)


def test_embed_query_matches_embed_texts_and_is_normalized():
    model = EmbeddingModel(backend="lexical")
    query = "What is retrieval augmented generation?"
    query_vector = model.embed_query(query)
    batch_vector = model.embed_texts([query])[0]
    assert query_vector.shape == (512,)
    assert np.array_equal(query_vector, batch_vector)
    assert np.linalg.norm(query_vector) == pytest.approx(1.0, abs=1e-5)


def test_embed_chunks_uses_chunk_texts():
    doc = Document(text="Python Lists hold items. Python lists can change.", source="a.txt", doc_type="txt")
    chunks = FixedSizeChunker(chunk_size=500, overlap=0).chunk_document(doc)
    model = EmbeddingModel(backend="lexical")
    vectors = model.embed_chunks(chunks)
    assert vectors.shape == (len(chunks), 512)
    assert np.array_equal(vectors, model.embed_texts([c.text for c in chunks]))


def test_embedding_model_is_cached():
    first = get_embedding_model(backend="lexical")
    second = get_embedding_model(backend="lexical")
    assert first is second
    clear_embedding_model_cache()
    assert get_embedding_model(backend="lexical") is not first


def test_embedding_config_to_dict_has_identity_fields():
    config = EmbeddingModel(backend="lexical").config
    assert isinstance(config, EmbeddingConfig)
    data = config.to_dict()
    assert data == {
        "embedding_id": "lexical:lexical-hash:512",
        "backend": "lexical",
        "model_name": "lexical-hash",
        "dimension": 512,
        "normalized": True,
    }


# ---------------------------------------------------------------------------
# Backend selection, caching and fallback
# ---------------------------------------------------------------------------

def test_explicit_lexical_does_not_import_neural_backends(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith(("sentence_transformers", "torch", "onnxruntime")):
            raise AssertionError(f"lexical backend must not import {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    embedder = create_sentence_embedder("lexical")
    assert isinstance(embedder, LexicalHashEmbedder)


def test_unknown_backend_raises_value_error():
    with pytest.raises(ValueError, match="Unknown embedding backend"):
        create_sentence_embedder("magic")


def test_auto_uses_onnx_when_sentence_transformers_is_blocked(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith(("sentence_transformers", "torch")):
            raise ImportError("DLL load failed for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    embedder = create_sentence_embedder("auto")
    if onnx_ready():
        assert embedder.backend == "onnx"
        assert embedder.is_neural is True
    else:
        assert isinstance(embedder, LexicalHashEmbedder)
    assert "DLL load failed for test" in (get_backend_error("sentence_transformers") or "")


def test_failed_backend_is_not_tried_again(monkeypatch):
    import documind.embeddings.sentence_embedder as module

    calls = {"count": 0}

    def broken(model_name):
        calls["count"] += 1
        raise ImportError("blocked for test")

    monkeypatch.setattr(module, "_create_sentence_transformers", broken)
    monkeypatch.setattr(
        module, "_create_onnx", lambda *a, **k: (_ for _ in ()).throw(ImportError("blocked"))
    )

    first = create_sentence_embedder("auto")
    second = create_sentence_embedder("auto")
    assert isinstance(first, LexicalHashEmbedder)
    assert isinstance(second, LexicalHashEmbedder)
    assert calls["count"] == 1  # failure was remembered
    with pytest.raises(RuntimeError, match="not available"):
        create_sentence_embedder("onnx")


def test_required_sentence_transformers_raises_when_blocked(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith(("sentence_transformers", "torch")):
            raise ImportError("DLL load failed for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="not available"):
        create_sentence_embedder("sentence_transformers")


def test_required_onnx_raises_when_blocked(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("onnxruntime"):
            raise ImportError("onnxruntime blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="onnx"):
        create_sentence_embedder("onnx")


def test_auto_onnx_missing_files_falls_back_without_download(monkeypatch, tmp_path):
    import documind.embeddings.sentence_embedder as module

    monkeypatch.setattr(
        module,
        "_create_sentence_transformers",
        lambda model_name: (_ for _ in ()).throw(ImportError("blocked")),
    )
    real_import = builtins.__import__
    # Force the ONNX embedder to look in an empty folder.
    from documind.embeddings import onnx_embedder

    monkeypatch.setattr(onnx_embedder, "ONNX_MODEL_DIR", tmp_path)
    monkeypatch.setattr(module, "_create_onnx", lambda *a, **k: onnx_embedder.OnnxSentenceEmbedder(model_dir=tmp_path))
    embedder = create_sentence_embedder("auto")
    assert isinstance(embedder, LexicalHashEmbedder)
    clear_embedder_cache()


# ---------------------------------------------------------------------------
# ONNX Runtime backend (real neural embeddings)
# ---------------------------------------------------------------------------

@requires_onnx
def test_onnx_backend_returns_normalized_384_vectors():
    embedder = create_sentence_embedder("onnx")
    assert embedder.backend == "onnx"
    assert embedder.is_neural is True
    assert embedder.is_fallback is False
    assert embedder.dimension == 384
    vectors = embedder.embed(["Python is a programming language.", "Cats sleep."])
    assert vectors.shape == (2, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)


@requires_onnx
def test_onnx_related_sentences_are_closer_than_unrelated():
    embedder = create_sentence_embedder("onnx")
    vectors = embedder.embed(
        [
            "Python is a programming language for data science.",
            "Python is a popular language for building software.",
            "Neural networks have many layers of connected nodes.",
            "A dog barks in the garden.",
        ]
    )
    sims = vectors @ vectors.T
    assert sims[0, 1] > 0.5
    assert sims[0, 1] > sims[0, 2] + 0.3
    assert sims[0, 1] > sims[0, 3] + 0.3


@requires_onnx
def test_onnx_neural_handles_paraphrase_better_than_lexical():
    neural = create_sentence_embedder("onnx")
    lexical = create_sentence_embedder("lexical")
    original = "Dogs are loyal pets that love to run outside."
    paraphrase = "Canines are faithful companions that enjoy playing outdoors."
    unrelated = "The stock market fell after the central bank raised rates."
    vectors = neural.embed([original, paraphrase, unrelated])
    neural_sim = float(vectors[0] @ vectors[1])
    neural_off = float(vectors[0] @ vectors[2])
    assert neural_sim > neural_off
    assert neural_sim > 0.3
    lexical_vectors = lexical.embed([original, paraphrase, unrelated])
    lexical_sim = float(lexical_vectors[0] @ lexical_vectors[1])
    assert neural_sim > lexical_sim  # neural models understand the paraphrase


@requires_onnx
def test_onnx_backend_handles_empty_inputs_and_zero_vectors():
    embedder = create_sentence_embedder("onnx")
    assert embedder.embed([]).shape == (0, 384)
    vectors = embedder.embed(["", "   ", "Python lists."])
    assert vectors.shape == (3, 384)
    assert np.linalg.norm(vectors[0]) == 0.0
    assert np.linalg.norm(vectors[1]) == 0.0
    assert np.linalg.norm(vectors[2]) == pytest.approx(1.0, abs=1e-5)


@requires_onnx
def test_onnx_backend_is_deterministic_and_batches_match():
    first = create_sentence_embedder("onnx")
    texts = [f"Sentence number {i} about topic {i % 3}." for i in range(10)]
    a = first.embed(texts)
    clear_embedder_cache()
    second = create_sentence_embedder("onnx")
    b = second.embed(texts)
    assert np.allclose(a, b, atol=1e-5)
    model = EmbeddingModel(backend="onnx", batch_size=3)
    assert model.dimension == 384
    assert model.config.embedding_id == "onnx:all-MiniLM-L6-v2:384"
    batched = model.embed_texts(texts)
    single = EmbeddingModel(backend="onnx", batch_size=10).embed_texts(texts)
    assert np.allclose(batched, single, atol=1e-5)


@requires_onnx
def test_auto_backend_chooses_a_neural_backend_on_this_machine():
    # Documented auto order: Sentence Transformers first when PyTorch works,
    # then ONNX Runtime. The blocked-ST case is tested separately above.
    embedder = create_sentence_embedder("auto")
    assert embedder.backend in ("sentence_transformers", "onnx")
    assert embedder.is_neural is True
