"""Phase 3 corrections: sentence splitting, labels and chunking guarantees."""

import numpy as np
import pytest

from documind.chunking import (
    FixedSizeChunker,
    RecursiveChunker,
    SemanticChunker,
)
from documind.chunking.semantic import split_sentences
from documind.config import SAMPLE_DOCS_DIR
from documind.embeddings import LexicalHashEmbedder, clear_embedder_cache
from documind.embeddings.onnx_embedder import ONNX_MODEL_DIR, missing_onnx_files
from documind.ingestion.loaders import load_directory
from documind.models import Document


def make_doc(text: str, source: str = "sample.txt", page_number=None, **metadata):
    return Document(
        text=text,
        source=source,
        doc_type="pdf" if source.endswith(".pdf") else "txt",
        page_number=page_number,
        metadata=metadata,
    )


def sentence_texts(text: str) -> list[str]:
    return [text[start:end] for start, end in split_sentences(text)]


# ---------------------------------------------------------------------------
# Sentence splitting
# ---------------------------------------------------------------------------

def test_abbreviations_do_not_end_sentences():
    text = "Dr. Smith met Mr. Jones at the lab. They talked for an hour."
    assert sentence_texts(text) == [
        "Dr. Smith met Mr. Jones at the lab.",
        "They talked for an hour.",
    ]


def test_dotted_abbreviations_do_not_end_sentences():
    text = "Use a saved file, e.g. a JSON index, or i.e. a NumPy file."
    assert sentence_texts(text) == [text]


def test_decimal_numbers_do_not_end_sentences():
    text = "Pi is about 3.14 and e is about 2.71. Both are constants."
    assert sentence_texts(text) == [
        "Pi is about 3.14 and e is about 2.71.",
        "Both are constants.",
    ]


def test_multiple_punctuation_and_ellipsis_end_sentences():
    text = "What?! Really... Yes."
    assert sentence_texts(text) == ["What?!", "Really...", "Yes."]


def test_closing_quotes_and_brackets_stay_with_sentence():
    text = 'He said "Hello." Then he left (quickly). Next came another one.'
    assert sentence_texts(text) == [
        'He said "Hello."',
        "Then he left (quickly).",
        "Next came another one.",
    ]


def test_multiline_text_splits_on_line_breaks():
    text = "First line without stop\nSecond line. Third line.\n\nNew paragraph."
    assert sentence_texts(text) == [
        "First line without stop",
        "Second line.",
        "Third line.",
        "New paragraph.",
    ]


def test_sentence_offsets_are_exact_and_cover_all_text():
    text = (
        "Dr. Smith wrote 3.14 on the board.\n"
        "He said: \"This is a value.\" Then he left.\n"
        "Last line without stop"
    )
    spans = split_sentences(text)
    covered = [False] * len(text)
    previous_end = 0
    for start, end in spans:
        assert 0 <= start < end <= len(text)
        assert start >= previous_end
        assert text[start:end] == text[start:end].strip()
        for position in range(start, end):
            covered[position] = True
        previous_end = end
    for position, char in enumerate(text):
        if not char.isspace():
            assert covered[position], f"character at {position} was lost"


def test_sentence_splitting_handles_empty_and_whitespace_text():
    assert split_sentences("") == []
    assert split_sentences("  \n\n  ") == []


def test_dotted_acronym_mid_sentence_stays_joined():
    for text in (
        "The U.S. Army has many bases.",
        "She works in the U.S. and Canada.",
        "He visited the U.K. Parliament building.",
        "The U.S. economy grew last year.",
    ):
        assert sentence_texts(text) == [text]


def test_dotted_acronym_at_sentence_end_splits_before_starter():
    assert sentence_texts("He moved to the U.S. Next year he visited Canada.") == [
        "He moved to the U.S.",
        "Next year he visited Canada.",
    ]
    assert sentence_texts("Dr. Smith lives in the U.K. They study there.") == [
        "Dr. Smith lives in the U.K.",
        "They study there.",
    ]
    assert sentence_texts("The law changed in the U.S. The new rule starts today.") == [
        "The law changed in the U.S.",
        "The new rule starts today.",
    ]


def test_dotted_acronym_ambiguity_is_documented_in_code():
    # A name after a dotted acronym ("U.S. Army") is ambiguous for a rule-based
    # splitter. The splitter keeps it joined. Lower-case dotted forms stay joined.
    assert sentence_texts("The U.S. Army and the U.S. Navy train pilots.") == [
        "The U.S. Army and the U.S. Navy train pilots."
    ]
    assert sentence_texts("Use e.g. this file and i.e. that file.") == [
        "Use e.g. this file and i.e. that file."
    ]


# ---------------------------------------------------------------------------
# Strategy labels for lexical vs neural semantic chunking
# ---------------------------------------------------------------------------

def test_semantic_chunker_with_lexical_embedder_is_labeled_as_not_neural():
    doc = make_doc("Python is a language. Python has lists. Cats sleep a lot.")
    chunker = SemanticChunker(
        chunk_size=200, overlap=0, embedder=LexicalHashEmbedder()
    )
    result = chunker.chunk_documents([doc])

    assert chunker.strategy_name == "semantic"
    assert "lexical sentence-similarity" in chunker.strategy_label
    assert "not neural" in chunker.strategy_label
    assert result.stats.strategy_label == chunker.strategy_label
    assert "not neural" in result.stats.embedding_backend
    for chunk in result.chunks:
        assert chunk.metadata["strategy_label"] == chunker.strategy_label
        assert chunk.strategy == "semantic"


def test_semantic_chunker_with_neural_embedder_is_labeled_as_neural():
    if missing_onnx_files(ONNX_MODEL_DIR):
        pytest.skip("ONNX model files are not available")
    try:
        import onnxruntime  # noqa: F401
        from documind.embeddings.onnx_embedder import OnnxSentenceEmbedder
    except Exception as exc:
        pytest.skip(f"ONNX Runtime is not available: {exc}")

    embedder = OnnxSentenceEmbedder()
    doc = make_doc(
        "Python is a programming language. Python has lists and tuples. "
        "Cats sleep many hours each day."
    )
    chunker = SemanticChunker(chunk_size=200, overlap=0, embedder=embedder)
    result = chunker.chunk_documents([doc])
    assert chunker.strategy_label == "semantic chunking (neural sentence embeddings)"
    assert result.stats.strategy_label == chunker.strategy_label
    assert embedder.name in result.stats.embedding_backend
    assert all(c.metadata["strategy_label"] == chunker.strategy_label for c in result.chunks)


def test_semantic_chunker_auto_backend_label_matches_active_backend():
    embedder = LexicalHashEmbedder()
    chunker = SemanticChunker(backend="lexical")
    result = chunker.chunk_documents([make_doc("First sentence. Second sentence.")])
    assert "lexical" in result.stats.embedding_backend
    assert "not neural" in chunker.strategy_label
    # Injected lexical embedder gives the same label rule.
    chunker2 = SemanticChunker(embedder=embedder)
    chunker2.chunk_documents([make_doc("First sentence. Second sentence.")])
    assert chunker2.strategy_label == chunker.strategy_label


# ---------------------------------------------------------------------------
# Chunk guarantees across all strategies
# ---------------------------------------------------------------------------

ALL_CHUNKERS = [FixedSizeChunker, RecursiveChunker, SemanticChunker]


def build_chunker(chunker_class, chunk_size, overlap):
    if chunker_class is SemanticChunker:
        return chunker_class(
            chunk_size=chunk_size,
            overlap=overlap,
            embedder=LexicalHashEmbedder(),
        )
    return chunker_class(chunk_size=chunk_size, overlap=overlap)


@pytest.mark.parametrize("chunker_class", ALL_CHUNKERS)
def test_sample_documents_chunks_keep_size_offsets_and_coverage(chunker_class):
    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    chunker = build_chunker(chunker_class, 500, 100)
    result = chunker.chunk_documents(docs)

    assert result.stats.max_chunk_size <= 500
    by_source_page: dict[tuple, list] = {}
    for chunk in result.chunks:
        doc = next(
            d
            for d in docs
            if d.source == chunk.source and d.page_number == chunk.page_number
        )
        assert chunk.text == doc.text[chunk.start_char:chunk.end_char]
        assert 0 < len(chunk.text) <= 500
        assert not chunk.text[0].isspace() and not chunk.text[-1].isspace()
        by_source_page.setdefault((chunk.source, chunk.page_number), []).append(chunk)

    for doc in docs:
        chunks = by_source_page[(doc.source, doc.page_number)]
        covered = [False] * len(doc.text)
        for chunk in chunks:
            for position in range(chunk.start_char, chunk.end_char):
                covered[position] = True
        for position, char in enumerate(doc.text):
            if not char.isspace():
                assert covered[position], (
                    f"{chunker_class.__name__} lost character {position} "
                    f"in {doc.source} page {doc.page_number}"
                )


@pytest.mark.parametrize("chunker_class", ALL_CHUNKERS)
def test_chunk_ids_are_deterministic_and_unique(chunker_class):
    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    first = build_chunker(chunker_class, 300, 60).chunk_documents(docs)
    second = build_chunker(chunker_class, 300, 60).chunk_documents(docs)

    ids_first = [c.chunk_id for c in first.chunks]
    ids_second = [c.chunk_id for c in second.chunks]
    assert ids_first == ids_second
    assert len(ids_first) == len(set(ids_first))
    assert [c.text for c in first.chunks] == [c.text for c in second.chunks]
    assert [c.start_char for c in first.chunks] == [c.start_char for c in second.chunks]


@pytest.mark.parametrize("chunker_class", [RecursiveChunker, FixedSizeChunker])
def test_recursive_and_fixed_overlap_never_exceeds_chunk_size(chunker_class):
    paragraph = (
        "Retrieval augmented generation uses a retriever and a generator. "
        "It helps an answer stay close to the source documents. "
    )
    text = "\n\n".join(paragraph * 3 for _ in range(12))
    doc = make_doc(text, source="long.txt")
    chunker = chunker_class(chunk_size=180, overlap=60)
    chunks = chunker.chunk_document(doc)

    assert len(chunks) > 5
    for chunk in chunks:
        assert len(chunk.text) <= 180
        assert chunk.text == text[chunk.start_char:chunk.end_char]
    # Most chunk boundaries carry overlap when there is room for it.
    overlaps = sum(1 for a, b in zip(chunks, chunks[1:]) if b.start_char < a.end_char)
    assert overlaps >= len(chunks) - 3
    for previous, current in zip(chunks, chunks[1:]):
        if current.start_char < previous.end_char:
            assert previous.end_char - current.start_char <= 60
            assert current.text.startswith(
                text[current.start_char: previous.end_char]
            )


def test_semantic_chunking_uses_neural_similarity_when_onnx_available():
    if missing_onnx_files(ONNX_MODEL_DIR):
        pytest.skip("ONNX model files are not available")
    try:
        import onnxruntime  # noqa: F401
    except Exception as exc:
        pytest.skip(f"ONNX Runtime is not available: {exc}")

    clear_embedder_cache()
    text = (
        "Python is used to write software and data pipelines. "
        "Lists store items in order and tuples cannot change. "
        "A dog runs in the park and barks at birds."
    )
    doc = make_doc(text)
    # Force the ONNX backend so the test does not depend on whether PyTorch
    # / Sentence Transformers is available on the machine.
    chunker = SemanticChunker(chunk_size=120, overlap=0, backend="onnx")
    chunks = chunker.chunk_document(doc)
    assert chunker.embedder.is_neural is True
    assert chunker.embedder.dimension == 384
    assert chunker.embedder.name.startswith("onnxruntime/")
    assert len(chunker.last_similarities) == 2
    # The dog sentence is not about Python, so its similarity is the lowest.
    assert chunker.last_similarities[1] < chunker.last_similarities[0]
    assert chunks and all(len(c.text) <= 120 for c in chunks)
    assert all(c.text == text[c.start_char:c.end_char] for c in chunks)


def test_phd_and_time_abbreviations_do_not_end_sentences():
    text = "She earned a Ph.D. in computer science at the age of 29. Later she taught at MIT."
    assert sentence_texts(text) == [
        "She earned a Ph.D. in computer science at the age of 29.",
        "Later she taught at MIT.",
    ]
    # Dotted time forms stay joined mid-sentence and split before a starter
    # word such as "Next". (A capital noun like "Students" is ambiguous for a
    # rule-based splitter, so the documented heuristic keeps it joined.)
    time_text = "The lab opens at 9 a.m. and closes at 5 p.m. Next, students can stay until 8 p.m. on weekdays."
    assert sentence_texts(time_text) == [
        "The lab opens at 9 a.m. and closes at 5 p.m.",
        "Next, students can stay until 8 p.m. on weekdays.",
    ]
    sentence = "The meeting starts at 10 a.m. Next, the team reviews the plan."
    assert sentence_texts(sentence) == [
        "The meeting starts at 10 a.m.",
        "Next, the team reviews the plan.",
    ]
