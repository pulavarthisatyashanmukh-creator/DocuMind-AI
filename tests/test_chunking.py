"""Tests for chunking strategies, statistics and dependency fallback."""

import builtins

import pytest

from documind.chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    FixedSizeChunker,
    RecursiveChunker,
    SemanticChunker,
)
from documind.chunking.base import (
    Chunk,
    ChunkingStats,
    pack_spans,
    trim_span,
    validate_chunk_size,
    validate_overlap,
)
from documind.chunking.recursive import hard_split_span
from documind.chunking.semantic import split_sentences
from documind.embeddings.sentence_embedder import (
    LexicalHashEmbedder,
    SentenceTransformerEmbedder,
    consecutive_cosine_similarities,
    create_sentence_embedder,
)
from documind.ingestion.loaders import load_directory
from documind.models import Document


# ---------------------------------------------------------------------------
# Helpers and fixtures
# ---------------------------------------------------------------------------

def make_doc(text: str, source: str = "sample.txt", page_number=None, **metadata):
    return Document(
        text=text,
        source=source,
        doc_type="pdf" if source.endswith(".pdf") else "txt",
        page_number=page_number,
        metadata=metadata,
    )


ALL_CHUNKERS = [FixedSizeChunker, RecursiveChunker, SemanticChunker]


def assert_offsets_are_exact(doc, chunks):
    """Every chunk text must equal the document slice it points to."""
    assert chunks, "expected at least one chunk"
    previous_start = -1
    for chunk in chunks:
        assert chunk.text == doc.text[chunk.start_char:chunk.end_char]
        assert 0 <= chunk.start_char < chunk.end_char <= len(doc.text)
        assert chunk.start_char >= previous_start
        assert not chunk.text[0].isspace()
        assert not chunk.text[-1].isspace()
        previous_start = chunk.start_char


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [0, -1, -500, 1.5, "500", None, True])
def test_invalid_chunk_size_raises(value):
    with pytest.raises(ValueError):
        validate_chunk_size(value)
    for chunker_class in ALL_CHUNKERS:
        with pytest.raises(ValueError):
            chunker_class(chunk_size=value, overlap=0)


@pytest.mark.parametrize("value", [-1, -100, 1.5, "10", None, False])
def test_invalid_overlap_raises(value):
    with pytest.raises(ValueError):
        validate_overlap(value, 500)


@pytest.mark.parametrize("chunker_class", ALL_CHUNKERS)
def test_overlap_equal_or_larger_than_chunk_size_raises(chunker_class):
    with pytest.raises(ValueError):
        chunker_class(chunk_size=100, overlap=100)
    with pytest.raises(ValueError):
        chunker_class(chunk_size=100, overlap=150)


def test_default_parameters_match_requirements():
    for chunker_class in ALL_CHUNKERS:
        chunker = chunker_class()
        assert chunker.chunk_size == DEFAULT_CHUNK_SIZE == 500
        assert chunker.overlap == DEFAULT_OVERLAP == 100


def test_custom_parameters_are_stored():
    chunker = FixedSizeChunker(chunk_size=300, overlap=50)
    assert chunker.chunk_size == 300
    assert chunker.overlap == 50


def test_base_chunker_rejects_non_document():
    with pytest.raises(TypeError):
        FixedSizeChunker().chunk_document("just a string")


# ---------------------------------------------------------------------------
# Shared span helpers
# ---------------------------------------------------------------------------

def test_trim_span_removes_edge_whitespace():
    assert trim_span("  hello  ", 0, 9) == (2, 7)
    assert trim_span("   ", 0, 3) is None


def test_pack_spans_rejects_oversized_span():
    with pytest.raises(ValueError):
        pack_spans("abcdefghij", [(0, 10)], chunk_size=5, overlap=0)


def test_pack_spans_merges_and_overlaps():
    text = "aaaa bbbb cccc dddd"
    spans = [(0, 4), (5, 9), (10, 14), (15, 19)]
    # First chunk joins the first three spans (0..14). The fourth span needs
    # a new chunk, which starts 3 characters before the old end (11).
    packed = pack_spans(text, spans, chunk_size=14, overlap=3)
    assert packed == [(0, 14), (11, 19)]


def test_pack_spans_uses_available_room_for_overlap():
    text = "abcdefghijklmnop"
    spans = [(0, 10), (10, 16)]
    # The second span has 6 characters, so 4 characters of room remain.
    # Overlap=3 starts the new chunk at 7 and keeps it at chunk_size=10.
    packed = pack_spans(text, spans, chunk_size=10, overlap=3)
    assert packed == [(0, 10), (7, 16)]


def test_pack_spans_adds_no_overlap_when_span_fills_chunk():
    text = "abcdefghijklmnopqrst"
    spans = [(0, 10), (10, 20)]
    # The second span fills chunk_size=10, so overlap cannot be added.
    packed = pack_spans(text, spans, chunk_size=10, overlap=3)
    assert packed == [(0, 10), (10, 20)]


def test_hard_split_span_avoids_splitting_words_when_possible():
    text = "alpha beta gamma delta epsilon"
    spans = hard_split_span(text, 0, len(text), chunk_size=12)
    for start, end in spans:
        piece = text[start:end]
        assert len(piece) <= 12
        assert piece.split()[0] in text.split()


def test_hard_split_span_without_spaces():
    text = "x" * 25
    spans = hard_split_span(text, 0, len(text), chunk_size=10)
    assert [(text[s:e]) for s, e in spans] == ["x" * 10, "x" * 10, "x" * 5]


# ---------------------------------------------------------------------------
# Empty documents
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunker_class", ALL_CHUNKERS)
def test_empty_and_whitespace_documents_return_no_chunks(chunker_class):
    chunker = chunker_class(chunk_size=100, overlap=10)
    for text in ("", "   ", "\n\n\t  \n"):
        doc = make_doc(text)
        assert chunker.chunk_document(doc) == []

        result = chunker.chunk_documents([doc])
        assert result.chunks == []
        assert result.stats.total_chunks == 0
        assert result.stats.average_chunk_size == 0.0
        assert result.stats.min_chunk_size == 0
        assert result.stats.max_chunk_size == 0
        assert result.stats.processing_time_seconds >= 0.0


# ---------------------------------------------------------------------------
# Fixed-size chunking
# ---------------------------------------------------------------------------

def test_fixed_size_basic_windows_and_overlap():
    text = "".join(chr(ord("a") + (i % 26)) for i in range(200))
    doc = make_doc(text)
    chunks = FixedSizeChunker(chunk_size=50, overlap=10).chunk_document(doc)

    assert len(chunks) == 5  # windows at 0, 40, 80, 120, 160
    assert [c.start_char for c in chunks] == [0, 40, 80, 120, 160]
    assert [len(c.text) for c in chunks] == [50, 50, 50, 50, 40]
    assert_offsets_are_exact(doc, chunks)
    # Second chunk repeats the last 10 characters of the first chunk.
    assert chunks[1].text[:10] == chunks[0].text[-10:]


def test_fixed_size_zero_overlap_has_no_repeated_text():
    text = "abcdefghij" * 10
    doc = make_doc(text)
    chunks = FixedSizeChunker(chunk_size=25, overlap=0).chunk_document(doc)
    assert [c.start_char for c in chunks] == [0, 25, 50, 75]
    assert "".join(c.text for c in chunks) == text


def test_fixed_size_short_document_gives_one_chunk():
    doc = make_doc("Short text.")
    chunks = FixedSizeChunker(chunk_size=500, overlap=100).chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].text == "Short text."
    assert chunks[0].start_char == 0
    assert chunks[0].end_char == len("Short text.")


def test_fixed_size_chunks_never_exceed_size():
    doc = make_doc("word " * 1000)
    chunks = FixedSizeChunker(chunk_size=120, overlap=30).chunk_document(doc)
    assert len(chunks) > 10
    assert all(len(c.text) <= 120 for c in chunks)
    assert all(c.strategy == "fixed" for c in chunks)
    assert_offsets_are_exact(doc, chunks)


# ---------------------------------------------------------------------------
# Recursive chunking
# ---------------------------------------------------------------------------

def test_recursive_prefers_paragraph_boundaries():
    paragraphs = ["Paragraph one. " * 12, "Paragraph two. " * 12, "Paragraph three. " * 12]
    text = "\n\n".join(paragraphs).strip()
    doc = make_doc(text)
    chunks = RecursiveChunker(chunk_size=220, overlap=0).chunk_document(doc)

    assert [c.text for c in chunks] == [p.strip() for p in paragraphs]
    assert_offsets_are_exact(doc, chunks)


def test_recursive_merges_small_paragraphs_into_one_chunk():
    text = "First small paragraph.\n\nSecond small paragraph."
    doc = make_doc(text)
    chunks = RecursiveChunker(chunk_size=500, overlap=0).chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_recursive_keeps_sentences_together():
    sentences = [f"Sentence number {i} has a few words." for i in range(12)]
    text = " ".join(sentences)
    doc = make_doc(text)
    chunks = RecursiveChunker(chunk_size=120, overlap=0).chunk_document(doc)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 120
        # Each chunk must start at a sentence start and end with a full stop.
        assert chunk.text[0].isupper()
        assert chunk.text.endswith(".")
    assert_offsets_are_exact(doc, chunks)


def test_recursive_overlap_repeats_previous_tail():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 20 for i in range(5))
    doc = make_doc(text.strip())
    chunks = RecursiveChunker(chunk_size=150, overlap=40).chunk_document(doc)

    assert len(chunks) > 1
    for previous, current in zip(chunks, chunks[1:]):
        assert current.start_char < previous.end_char  # chunks overlap
        assert current.start_char >= previous.end_char - 40
    assert_offsets_are_exact(doc, chunks)


def test_recursive_splits_long_text_without_separators():
    doc = make_doc("z" * 2500)
    chunks = RecursiveChunker(chunk_size=400, overlap=50).chunk_document(doc)
    # Full-size pieces leave no room for overlap. The last short piece (100
    # characters) leaves room, so the final chunk starts 50 characters early.
    assert [c.start_char for c in chunks] == [0, 400, 800, 1200, 1600, 2000, 2350]
    assert [c.end_char for c in chunks] == [400, 800, 1200, 1600, 2000, 2400, 2500]
    assert all(len(c.text) <= 400 for c in chunks)
    assert_offsets_are_exact(doc, chunks)


def test_recursive_invalid_separators_raises():
    with pytest.raises(ValueError):
        RecursiveChunker(separators=())
    with pytest.raises(ValueError):
        RecursiveChunker(separators=("",))


# ---------------------------------------------------------------------------
# Semantic chunking helpers
# ---------------------------------------------------------------------------

def test_split_sentences_returns_trimmed_offsets():
    text = "  First sentence. Second one! Third?  "
    spans = split_sentences(text)
    assert [text[s:e] for s, e in spans] == [
        "First sentence.",
        "Second one!",
        "Third?",
    ]


def test_split_sentences_without_punctuation_returns_whole_text():
    text = "No sentence punctuation here"
    assert split_sentences(text) == [(0, len(text))]


def test_consecutive_cosine_similarities_bounds():
    vectors = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
    sims = consecutive_cosine_similarities(__import__("numpy").asarray(vectors, dtype="float32"))
    assert sims.tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert consecutive_cosine_similarities(__import__("numpy").zeros((1, 2))).shape == (0,)


# ---------------------------------------------------------------------------
# Lexical fallback embedder
# ---------------------------------------------------------------------------

def test_lexical_embedder_is_labeled_as_not_neural():
    embedder = create_sentence_embedder("lexical")
    assert isinstance(embedder, LexicalHashEmbedder)
    assert embedder.is_neural is False
    assert embedder.is_fallback is True
    assert "not neural" in embedder.name
    assert "lexical" in embedder.name


def test_lexical_embedder_returns_normalised_vectors():
    import numpy as np

    embedder = LexicalHashEmbedder(dimension=256)
    vectors = embedder.embed(["Python is a programming language", "Python lists and tuples", ""])
    assert vectors.shape == (3, 256)
    assert vectors.dtype == np.float32
    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0, abs=1e-5)
    assert np.linalg.norm(vectors[2]) == 0.0  # empty text has no words


def test_lexical_similarity_is_higher_for_shared_words():
    embedder = LexicalHashEmbedder()
    vectors = embedder.embed(
        [
            "Python lists store ordered items",
            "Python lists can be changed",
            "A neural network has many layers",
        ]
    )
    sims = consecutive_cosine_similarities(vectors)
    assert sims[0] > sims[1]


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        create_sentence_embedder("magic")


# ---------------------------------------------------------------------------
# Dependency fallback behavior
# ---------------------------------------------------------------------------

def test_auto_backend_falls_back_when_sentence_transformers_is_blocked(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith(("sentence_transformers", "torch", "onnxruntime")):
            raise ImportError("DLL load failed: blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    embedder = create_sentence_embedder("auto")

    assert isinstance(embedder, LexicalHashEmbedder)
    assert embedder.is_neural is False


def test_required_neural_backend_raises_runtime_error_when_blocked(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("sentence_transformers") or name.startswith("torch"):
            raise ImportError("DLL load failed: blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    with pytest.raises(RuntimeError, match="not available"):
        create_sentence_embedder("sentence_transformers")


def test_forced_lexical_backend_never_imports_sentence_transformers(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name.startswith("sentence_transformers"):
            raise AssertionError("lexical backend must not import sentence_transformers")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    chunker = SemanticChunker(backend="lexical")
    result = chunker.chunk_documents([make_doc("First sentence. Second sentence.")])
    assert result.stats.total_chunks == 1
    assert "lexical" in result.stats.embedding_backend


# ---------------------------------------------------------------------------
# Semantic chunking
# ---------------------------------------------------------------------------

def test_semantic_chunker_records_embedding_backend():
    doc = make_doc("Python is a language. Python has lists. Cats sleep a lot. Cats like warm places.")
    chunker = SemanticChunker(chunk_size=200, overlap=0, embedder=LexicalHashEmbedder())
    result = chunker.chunk_documents([doc])

    assert result.chunks
    assert result.stats.embedding_backend == chunker.embedder.name
    assert all("lexical" in c.metadata["embedding_backend"] for c in result.chunks)
    assert all(c.strategy == "semantic" for c in result.chunks)
    assert_offsets_are_exact(doc, result.chunks)


def test_semantic_chunker_splits_at_topic_change():
    text = (
        "Python lists store ordered items. Python lists can be changed easily. "
        "A neural network has many layers. A neural network learns from data."
    )
    doc = make_doc(text)
    # Lexical similarities are [0.34, 0.0, 0.48]. With threshold 0.3, the
    # 0.0 transition (topic change) starts a new group. chunk_size=100 keeps
    # both groups separate (the whole text is about 138 characters).
    chunker = SemanticChunker(
        chunk_size=100,
        overlap=0,
        similarity_threshold=0.3,
        embedder=LexicalHashEmbedder(),
    )
    chunks = chunker.chunk_document(doc)

    assert len(chunks) == 2
    assert "Python lists" in chunks[0].text
    assert "neural network" not in chunks[0].text
    assert "neural network" in chunks[1].text
    assert "Python lists" not in chunks[1].text
    assert_offsets_are_exact(doc, chunks)


def test_semantic_chunker_with_threshold_none_uses_percentile():
    text = " ".join(
        [
            "Python lists store ordered items.",
            "Python lists can be changed easily.",
            "Neural networks have many layers.",
            "Neural networks learn from examples.",
            "Cats sleep for many hours.",
            "Cats like warm places.",
        ]
    )
    doc = make_doc(text)
    chunker = SemanticChunker(
        chunk_size=90, overlap=0, embedder=LexicalHashEmbedder()
    )
    result = chunker.chunk_documents([doc])

    assert result.stats.total_chunks > 1
    assert all(len(c.text) <= 90 for c in result.chunks)
    assert chunker.last_threshold is not None
    assert len(chunker.last_similarities) == 5
    assert_offsets_are_exact(doc, result.chunks)


def test_semantic_chunker_respects_chunk_size_for_long_sentences():
    text = "First short sentence. " + ("word " * 200) + "end. Last sentence."
    doc = make_doc(text.strip())
    chunker = SemanticChunker(chunk_size=100, overlap=10, embedder=LexicalHashEmbedder())
    chunks = chunker.chunk_document(doc)

    assert len(chunks) > 3
    assert all(len(c.text) <= 100 for c in chunks)
    assert_offsets_are_exact(doc, chunks)


def test_semantic_chunker_single_sentence_gives_one_chunk():
    text = "This is one sentence without a full stop at the end"
    doc = make_doc(text)
    chunker = SemanticChunker(chunk_size=500, overlap=0, embedder=LexicalHashEmbedder())
    chunks = chunker.chunk_document(doc)
    assert len(chunks) == 1
    assert chunks[0].text == text


def test_semantic_chunker_invalid_threshold_and_percentile():
    with pytest.raises(ValueError):
        SemanticChunker(similarity_threshold=1.5)
    with pytest.raises(ValueError):
        SemanticChunker(similarity_threshold="high")
    with pytest.raises(ValueError):
        SemanticChunker(boundary_percentile=101)
    with pytest.raises(ValueError):
        SemanticChunker(boundary_percentile=-1)


def test_semantic_chunker_uses_injected_embedder_only():
    calls = []

    class FakeEmbedder:
        name = "fake-neural-for-test"
        is_neural = True

        def embed(self, texts):
            calls.append(list(texts))
            import numpy as np

            vectors = np.eye(len(texts), dtype="float32")
            return vectors

    doc = make_doc("One. Two. Three.")
    # chunk_size=8 is smaller than any two sentences together, so each
    # separate group becomes its own chunk.
    chunker = SemanticChunker(
        chunk_size=8, overlap=0, similarity_threshold=0.5, embedder=FakeEmbedder()
    )
    chunks = chunker.chunk_document(doc)

    assert calls == [["One.", "Two.", "Three."]]
    assert len(chunks) == 3  # zero similarity between every pair -> new group
    assert [c.text for c in chunks] == ["One.", "Two.", "Three."]
    assert chunks[0].metadata["embedding_backend"] == "fake-neural-for-test"


# ---------------------------------------------------------------------------
# Metadata, citations and statistics shared by all strategies
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunker_class", ALL_CHUNKERS)
def test_chunk_structure_metadata_and_citations_are_preserved(chunker_class):
    text = "First paragraph with some words.\n\nSecond paragraph with more words."
    doc = make_doc(text, source="report.pdf", page_number=4, path="docs/report.pdf")
    chunker = chunker_class(chunk_size=60, overlap=10)
    if chunker_class is SemanticChunker:
        chunker = chunker_class(
            chunk_size=60, overlap=10, embedder=LexicalHashEmbedder()
        )

    chunks = chunker.chunk_document(doc)

    assert chunks
    for index, chunk in enumerate(chunks):
        assert isinstance(chunk, Chunk)
        assert chunk.chunk_id == f"{chunker.strategy_name}:report.pdf:p4:c{index}"
        assert chunk.source == "report.pdf"
        assert chunk.page_number == 4
        assert chunk.strategy == chunker.strategy_name
        assert chunk.citation == "report.pdf (page 4)"
        assert chunk.metadata["path"] == "docs/report.pdf"
        assert chunk.metadata["doc_type"] == "pdf"
        assert chunk.metadata["chunk_index"] == index
        assert chunk.metadata["char_count"] == len(chunk.text)
        assert chunk.char_count == len(chunk.text)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert_offsets_are_exact(doc, chunks)


def test_txt_document_chunk_citation_has_no_page():
    doc = make_doc("Text file content.", source="notes.txt")
    chunks = FixedSizeChunker(chunk_size=100, overlap=10).chunk_document(doc)
    assert chunks[0].page_number is None
    assert chunks[0].citation == "notes.txt"
    assert chunks[0].chunk_id == "fixed:notes.txt:p0:c0"


@pytest.mark.parametrize("chunker_class", ALL_CHUNKERS)
def test_chunking_statistics_are_actual_measurements(chunker_class):
    docs = [
        make_doc("Alpha beta gamma. " * 20, source="a.txt"),
        make_doc("Delta epsilon zeta. " * 25, source="b.txt"),
    ]
    chunker = chunker_class(chunk_size=100, overlap=20)
    if chunker_class is SemanticChunker:
        chunker = chunker_class(
            chunk_size=100, overlap=20, embedder=LexicalHashEmbedder()
        )

    result = chunker.chunk_documents(docs)
    stats = result.stats
    sizes = [len(c.text) for c in result.chunks]

    assert isinstance(stats, ChunkingStats)
    assert stats.strategy == chunker.strategy_name
    assert stats.document_count == 2
    assert stats.total_chunks == len(sizes) > 0
    assert stats.average_chunk_size == pytest.approx(sum(sizes) / len(sizes))
    assert stats.min_chunk_size == min(sizes)
    assert stats.max_chunk_size == max(sizes)
    assert stats.processing_time_seconds >= 0.0
    assert stats.max_chunk_size <= 100

    as_dict = stats.to_dict()
    assert as_dict["total_chunks"] == stats.total_chunks
    assert set(as_dict) >= {
        "strategy",
        "total_chunks",
        "average_chunk_size",
        "min_chunk_size",
        "max_chunk_size",
        "processing_time_seconds",
    }


# ---------------------------------------------------------------------------
# Long documents
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("chunker_class", ALL_CHUNKERS)
def test_long_document_is_fully_covered(chunker_class):
    paragraph = (
        "Retrieval augmented generation finds relevant passages and gives "
        "them to a language model. "
    )
    text = "\n\n".join(paragraph * 5 for _ in range(60))  # about 25k characters
    doc = make_doc(text, source="long.pdf", page_number=1)
    chunker = chunker_class(chunk_size=500, overlap=100)
    if chunker_class is SemanticChunker:
        chunker = chunker_class(
            chunk_size=500, overlap=100, embedder=LexicalHashEmbedder()
        )

    result = chunker.chunk_documents([doc])
    chunks = result.chunks

    assert len(text) > 20000
    assert len(chunks) > 30
    assert all(0 < len(c.text) <= 500 for c in chunks)
    assert_offsets_are_exact(doc, chunks)
    # Every non-whitespace character is inside at least one chunk.
    covered = [False] * len(text)
    for chunk in chunks:
        for position in range(chunk.start_char, chunk.end_char):
            covered[position] = True
    for position, char in enumerate(text):
        if not char.isspace():
            assert covered[position], f"character {position} was not covered"


# ---------------------------------------------------------------------------
# Sample documents with all strategies
# ---------------------------------------------------------------------------

def test_all_strategies_work_on_sample_documents():
    from documind.config import SAMPLE_DOCS_DIR

    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    assert len(docs) == 6

    for chunker in (
        FixedSizeChunker(chunk_size=500, overlap=100),
        RecursiveChunker(chunk_size=500, overlap=100),
        SemanticChunker(chunk_size=500, overlap=100, embedder=LexicalHashEmbedder()),
    ):
        result = chunker.chunk_documents(docs)
        assert result.stats.document_count == 6
        assert result.stats.total_chunks > 6
        assert result.stats.max_chunk_size <= 500
        assert result.stats.processing_time_seconds >= 0.0
        sources = {chunk.source for chunk in result.chunks}
        assert len(sources) == 4  # 3 TXT files and 1 PDF file
        pdf_chunks = [c for c in result.chunks if c.source.endswith(".pdf")]
        assert {c.page_number for c in pdf_chunks} == {1, 2, 3}
