"""Phase 4 tests: vector store interface, search, persistence and validation."""

import json
from pathlib import Path

import numpy as np
import pytest

from documind.chunking import FixedSizeChunker, RecursiveChunker
from documind.models import Document
from documind.vectorstore import (
    CorruptedIndexError,
    FaissVectorStore,
    IncompatibleIndexError,
    NumpyVectorStore,
    VectorStoreError,
    create_vector_store,
    faiss_is_available,
    load_vector_store,
    read_index_metadata,
)
from documind.vectorstore.base import CHUNKS_FILE, METADATA_FILE, VECTORS_FILE

EMBEDDING_CONFIG = {
    "embedding_id": "lexical:lexical-hash:8",
    "backend": "lexical",
    "model_name": "lexical-hash",
    "dimension": 8,
    "normalized": True,
}
CHUNKING_CONFIG = {"strategy": "recursive", "chunk_size": 50, "overlap": 10}


def make_chunks(count: int = 3):
    doc = Document(
        text="\n\n".join(f"Paragraph number {i} has some words." for i in range(count)),
        source="notes.pdf",
        doc_type="pdf",
        page_number=2,
        metadata={"path": "data/notes.pdf"},
    )
    return RecursiveChunker(chunk_size=40, overlap=0).chunk_document(doc)


def unit_vector(dimension: int, index: int) -> list[float]:
    vector = [0.0] * dimension
    vector[index] = 1.0
    return vector


STORE_CLASSES = [NumpyVectorStore]
if faiss_is_available():
    STORE_CLASSES.append(FaissVectorStore)


def build_store(store_class, vectors=None, chunks=None, dimension=4):
    chunks = make_chunks(3) if chunks is None else chunks
    if vectors is None:
        vectors = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32
        )[: len(chunks)]
    store = store_class(
        dimension=dimension,
        embedding_config=EMBEDDING_CONFIG,
        chunking_config=CHUNKING_CONFIG,
    )
    store.add(vectors, chunks)
    return store


# ---------------------------------------------------------------------------
# Construction and search
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_search_returns_ranked_chunks_with_scores(store_class):
    store = build_store(store_class)
    results = store.search([0.1, 0.9, 0.2, 0.0], top_k=2)

    assert len(results) == 2
    assert [r.rank for r in results] == [1, 2]
    assert results[0].chunk.text == "Paragraph number 1 has some words."
    assert results[1].chunk.text == "Paragraph number 2 has some words."
    assert results[0].score > results[1].score
    expected = 0.9 / float(np.linalg.norm([0.1, 0.9, 0.2, 0.0]))
    assert results[0].score == pytest.approx(expected, abs=1e-5)


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_search_preserves_chunk_metadata_and_offsets(store_class):
    store = build_store(store_class)
    result = store.search([1.0, 0.0, 0.0, 0.0], top_k=1)[0]
    chunk = result.chunk
    assert chunk.source == "notes.pdf"
    assert chunk.page_number == 2
    assert chunk.chunk_id.startswith("recursive:notes.pdf:p2:c")
    assert chunk.strategy == "recursive"
    assert chunk.start_char == 0
    assert chunk.end_char == len(chunk.text)
    assert chunk.metadata["path"] == "data/notes.pdf"
    assert result.score == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_tied_scores_are_ranked_deterministically_by_insertion_order(store_class):
    store = build_store(store_class)
    query = [1.0, 1.0, 0.0, 0.0]
    first = store.search(query, top_k=3)
    second = store.search(query, top_k=3)
    assert [r.chunk.chunk_id for r in first] == [r.chunk.chunk_id for r in second]
    # Chunks 0 and 1 tie at score ~0.7071; insertion order decides.
    assert first[0].chunk.chunk_id.endswith(":c0")
    assert first[1].chunk.chunk_id.endswith(":c1")
    assert first[0].score == pytest.approx(first[1].score)
    assert first[2].score == pytest.approx(0.0)


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_identical_vectors_keep_insertion_order(store_class):
    chunks = make_chunks(3)
    vectors = np.array([[1, 0, 0, 0]] * 3, dtype=np.float32)
    store = build_store(store_class, vectors=vectors, chunks=chunks)
    results = store.search([1, 0, 0, 0], top_k=3)
    assert [r.chunk.chunk_id.split(":")[-1] for r in results] == ["c0", "c1", "c2"]
    assert all(r.score == pytest.approx(1.0) for r in results)


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_empty_store_returns_no_results(store_class):
    store = store_class(dimension=4)
    assert len(store) == 0
    assert store.search([1.0, 0.0, 0.0, 0.0], top_k=5) == []
    assert store.metadata()["count"] == 0


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_zero_query_vector_returns_zero_scores_without_crash(store_class):
    store = build_store(store_class)
    results = store.search([0.0, 0.0, 0.0, 0.0], top_k=2)
    assert len(results) == 2
    assert all(result.score == 0.0 for result in results)
    assert results[0].chunk.chunk_id.endswith(":c0")


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_invalid_query_dimension_and_values_raise(store_class):
    store = build_store(store_class)
    with pytest.raises(ValueError, match="dimension"):
        store.search([1.0, 0.0], top_k=1)
    with pytest.raises(ValueError):
        store.search([[1.0, 0.0, 0.0, 0.0]], top_k=1)
    with pytest.raises(ValueError):
        store.search([np.nan, 0.0, 0.0, 0.0], top_k=1)
    for bad_top_k in (0, -1, 1.5, True, "3"):
        with pytest.raises(ValueError):
            store.search([1.0, 0.0, 0.0, 0.0], top_k=bad_top_k)


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_add_validates_dimension_count_type_and_values(store_class):
    store = build_store(store_class)
    chunks = make_chunks(1)
    with pytest.raises(ValueError, match="dimension"):
        store.add(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), chunks)
    with pytest.raises(ValueError, match="2D"):
        store.add(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), chunks)
    with pytest.raises(ValueError, match="number of vectors"):
        store.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), make_chunks(2))
    with pytest.raises(TypeError):
        store.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), ["not a chunk"])
    with pytest.raises(ValueError):
        store.add(
            np.array([[np.inf, 0.0, 0.0, 0.0]], dtype=np.float32), chunks
        )
    assert len(store) == 3  # nothing was added


def test_vectors_are_normalized_when_added():
    store = NumpyVectorStore(dimension=2)
    chunks = make_chunks(1)
    store.add(np.array([[3.0, 4.0]], dtype=np.float32), chunks)
    assert np.linalg.norm(store.vectors[0]) == pytest.approx(1.0)
    result = store.search([6.0, 8.0], top_k=1)[0]
    assert result.score == pytest.approx(1.0)


def test_zero_vector_added_stays_zero():
    store = NumpyVectorStore(dimension=2)
    store.add(np.zeros((1, 2), dtype=np.float32), make_chunks(1))
    assert np.all(store.vectors[0] == 0.0)
    assert store.search([1.0, 0.0], top_k=1)[0].score == pytest.approx(0.0)


def test_invalid_dimension_raises():
    for bad in (0, -5, 1.5, "8", True, None):
        with pytest.raises(ValueError):
            NumpyVectorStore(dimension=bad)


# ---------------------------------------------------------------------------
# Factory and backend selection
# ---------------------------------------------------------------------------

def test_create_vector_store_auto_and_explicit_backends():
    chunks = make_chunks(3)
    vectors = np.eye(4, dtype=np.float32)[:3]
    auto_store = create_vector_store(
        vectors,
        chunks,
        embedding_config=EMBEDDING_CONFIG,
        chunking_config=CHUNKING_CONFIG,
        backend="auto",
    )
    expected = "faiss" if faiss_is_available() else "numpy"
    assert auto_store.backend_name == expected

    numpy_store = create_vector_store(vectors, chunks, backend="numpy")
    assert isinstance(numpy_store, NumpyVectorStore)
    if faiss_is_available():
        faiss_store = create_vector_store(vectors, chunks, backend="faiss")
        assert isinstance(faiss_store, FaissVectorStore)
        assert faiss_store.search([1, 0, 0, 0], top_k=1)[0].score == pytest.approx(1.0)

    with pytest.raises(ValueError):
        create_vector_store(vectors, chunks, backend="unknown")


def test_faiss_and_numpy_results_match():
    if not faiss_is_available():
        pytest.skip("FAISS not available")
    chunks = make_chunks(3)
    vectors = np.array(
        [[0.6, 0.8, 0.0, 0.0], [0.0, 0.6, 0.8, 0.0], [0.0, 0.0, 0.6, 0.8]],
        dtype=np.float32,
    )
    faiss_store = build_store(FaissVectorStore, vectors=vectors, chunks=chunks)
    numpy_store = build_store(NumpyVectorStore, vectors=vectors, chunks=chunks)
    query = [0.2, 0.9, 0.3, 0.1]
    faiss_results = faiss_store.search(query, top_k=3)
    numpy_results = numpy_store.search(query, top_k=3)
    assert [r.chunk.chunk_id for r in faiss_results] == [
        r.chunk.chunk_id for r in numpy_results
    ]
    for a, b in zip(faiss_results, numpy_results):
        assert a.score == pytest.approx(b.score, abs=1e-5)


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_save_and_reload_preserves_index(store_class, tmp_path):
    store = build_store(store_class)
    folder = tmp_path / "index"
    store.save(folder)

    # Safe files only; no pickle files.
    files = sorted(path.name for path in folder.iterdir())
    assert files == sorted([METADATA_FILE, VECTORS_FILE, CHUNKS_FILE])

    metadata = read_index_metadata(folder)
    assert metadata["store_backend"] == store.backend_name
    assert metadata["dimension"] == 4
    assert metadata["count"] == 3
    assert metadata["embedding_config"] == EMBEDDING_CONFIG
    assert metadata["chunking_config"] == CHUNKING_CONFIG

    loaded = store_class.load(folder)
    assert loaded.backend_name == store_class.backend_name
    assert len(loaded) == len(store)
    assert loaded.embedding_config == EMBEDDING_CONFIG
    assert loaded.chunking_config == CHUNKING_CONFIG
    assert np.array_equal(loaded.vectors, store.vectors)

    original = store.search([0.1, 0.9, 0.2, 0.0], top_k=3)
    reloaded = loaded.search([0.1, 0.9, 0.2, 0.0], top_k=3)
    assert [r.chunk.chunk_id for r in original] == [r.chunk.chunk_id for r in reloaded]
    assert [r.score for r in original] == pytest.approx([r.score for r in reloaded])
    for a, b in zip(original, reloaded):
        assert a.chunk.text == b.chunk.text
        assert a.chunk.start_char == b.chunk.start_char
        assert a.chunk.end_char == b.chunk.end_char
        assert a.chunk.metadata == b.chunk.metadata


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_load_validates_expected_configuration(store_class, tmp_path):
    store = build_store(store_class)
    folder = store.save(tmp_path / "index")

    # Matching config is accepted.
    store_class.load(folder, expected_embedding_config=EMBEDDING_CONFIG, expected_dimension=4)

    with pytest.raises(IncompatibleIndexError, match="embedding"):
        store_class.load(
            folder,
            expected_embedding_config={"embedding_id": "onnx:all-MiniLM-L6-v2:384"},
        )
    with pytest.raises(IncompatibleIndexError, match="dimension"):
        store_class.load(folder, expected_dimension=384)
    with pytest.raises(IncompatibleIndexError, match="chunking"):
        store_class.load(
            folder,
            expected_chunking_config={"strategy": "semantic", "chunk_size": 50, "overlap": 10},
        )
    with pytest.raises(IncompatibleIndexError, match="chunking"):
        store_class.load(folder, expected_chunking_config={"chunk_size": 500})


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_load_rejects_other_store_backend(store_class, tmp_path):
    store = build_store(store_class)
    folder = store.save(tmp_path / "index")
    other = NumpyVectorStore if store_class is FaissVectorStore else FaissVectorStore
    if other is FaissVectorStore and not faiss_is_available():
        pytest.skip("FAISS not available")
    with pytest.raises(IncompatibleIndexError, match="store backend"):
        other.load(folder)


def test_load_vector_store_auto_and_explicit_backend(tmp_path):
    store = create_vector_store(
        np.eye(4, dtype=np.float32)[:3],
        make_chunks(3),
        embedding_config=EMBEDDING_CONFIG,
        chunking_config=CHUNKING_CONFIG,
        backend="numpy",
    )
    folder = store.save(tmp_path / "index")
    loaded = load_vector_store(folder, backend="auto")
    assert isinstance(loaded, NumpyVectorStore)
    with pytest.raises(IncompatibleIndexError):
        load_vector_store(folder, backend="faiss")
    with pytest.raises(IncompatibleIndexError):
        load_vector_store(
            folder,
            expected_embedding_config={"backend": "onnx", "model_name": "all-MiniLM-L6-v2"},
        )


@pytest.mark.parametrize("store_class", STORE_CLASSES)
def test_empty_store_save_and_load(store_class, tmp_path):
    store = store_class(
        dimension=4,
        embedding_config=EMBEDDING_CONFIG,
        chunking_config=CHUNKING_CONFIG,
    )
    folder = store.save(tmp_path / "empty")
    loaded = store_class.load(folder)
    assert len(loaded) == 0
    assert loaded.search([1.0, 0.0, 0.0, 0.0]) == []


# ---------------------------------------------------------------------------
# Corrupted index handling
# ---------------------------------------------------------------------------

def test_load_missing_folder_raises_corrupted(tmp_path):
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(tmp_path / "missing")


def test_load_missing_metadata_raises_corrupted(tmp_path):
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(tmp_path)


def test_load_invalid_metadata_json_raises_corrupted(tmp_path):
    (tmp_path / METADATA_FILE).write_text("{not json", encoding="utf-8")
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(tmp_path)


def test_load_unknown_format_version_raises_incompatible(tmp_path):
    store = build_store(NumpyVectorStore)
    folder = store.save(tmp_path / "index")
    metadata = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
    metadata["format_version"] = 999
    (folder / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(IncompatibleIndexError, match="format version"):
        NumpyVectorStore.load(folder)


def test_load_missing_vectors_file_raises_corrupted(tmp_path):
    store = build_store(NumpyVectorStore)
    folder = store.save(tmp_path / "index")
    (folder / VECTORS_FILE).unlink()
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(folder)


def test_load_corrupted_vectors_file_raises_corrupted(tmp_path):
    store = build_store(NumpyVectorStore)
    folder = store.save(tmp_path / "index")
    (folder / VECTORS_FILE).write_bytes(b"this is not a numpy file")
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(folder)


def test_load_wrong_vector_shape_raises_corrupted(tmp_path):
    store = build_store(NumpyVectorStore)
    folder = store.save(tmp_path / "index")
    np.save(folder / VECTORS_FILE, np.eye(2, dtype=np.float32), allow_pickle=False)
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(folder)


def test_load_nan_in_vectors_raises_corrupted(tmp_path):
    store = build_store(NumpyVectorStore)
    folder = store.save(tmp_path / "index")
    vectors = np.array([[np.nan, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
    np.save(folder / VECTORS_FILE, vectors, allow_pickle=False)
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(folder)


def test_load_chunk_count_mismatch_raises_corrupted(tmp_path):
    store = build_store(NumpyVectorStore)
    folder = store.save(tmp_path / "index")
    chunks = json.loads((folder / CHUNKS_FILE).read_text(encoding="utf-8"))
    (folder / CHUNKS_FILE).write_text(json.dumps(chunks[:2]), encoding="utf-8")
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(folder)


def test_load_invalid_chunk_record_raises_corrupted(tmp_path):
    store = build_store(NumpyVectorStore)
    folder = store.save(tmp_path / "index")
    chunks = json.loads((folder / CHUNKS_FILE).read_text(encoding="utf-8"))
    del chunks[0]["chunk_id"]
    (folder / CHUNKS_FILE).write_text(json.dumps(chunks), encoding="utf-8")
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(folder)


def test_load_metadata_with_bad_fields_raises_corrupted(tmp_path):
    store = build_store(NumpyVectorStore)
    folder = store.save(tmp_path / "index")
    metadata = json.loads((folder / METADATA_FILE).read_text(encoding="utf-8"))
    metadata["dimension"] = 0
    (folder / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(folder)

    metadata["dimension"] = 4
    metadata["embedding_config"] = "bad"
    (folder / METADATA_FILE).write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(CorruptedIndexError):
        NumpyVectorStore.load(folder)


def test_faiss_constructor_raises_when_package_missing(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "faiss" or name.startswith("faiss."):
            raise ImportError("faiss blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(VectorStoreError, match="FAISS is not available"):
        FaissVectorStore(dimension=4)
