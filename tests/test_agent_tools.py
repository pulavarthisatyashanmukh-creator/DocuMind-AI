"""Week 3 tests for the five agent tools."""

import math
from datetime import datetime, timezone

import pytest

from documind.agent import (
    MissingDocumentsError,
    ToolError,
    run_tool,
)
from documind.agent.tools import calculator, datetime_tool, document_search
from documind.agent.tools.summarize import extractive_summary
from documind.chunking.base import Chunk
from documind.embeddings import EmbeddingModel
from documind.models import Document
from documind.pipeline import RAGPipeline
from documind.retrieval import RETRIEVAL_METHODS
from documind.ui.service import fingerprint_documents

DOC_A = (
    "Python is a programming language. Python lists store ordered items. "
    "Python is used for data analysis and machine learning."
)
DOC_B = (
    "Retrieval augmented generation finds text and gives it to a model. "
    "BM25 is a keyword retrieval method. Semantic search uses embeddings."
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
        pipe.index_documents(docs, strategy=strategy, chunk_size=70, overlap=10)
    return pipe


@pytest.fixture(scope="module")
def documents():
    return [
        Document(text=DOC_A, source="python.txt", doc_type="txt"),
        Document(text=DOC_B, source="rag.txt", doc_type="txt"),
    ]


def make_chunk(chunk_id, text, source="doc.txt", start=0):
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        page_number=None,
        strategy="fixed",
        start_char=start,
        end_char=start + len(text),
    )


# ---------------------------------------------------------------------------
# Calculator
# ---------------------------------------------------------------------------

def test_calculator_arithmetic_functions_and_powers():
    assert calculator.evaluate_expression("2 + 2") == 4
    assert calculator.evaluate_expression("(12 + 8) * 3 / 5") == 12
    assert calculator.evaluate_expression("2 ** 10") == 1024
    assert calculator.evaluate_expression("2^8") == 256
    assert calculator.evaluate_expression("-3 + 10 % 4") == -1
    assert calculator.evaluate_expression("7 // 2") == 3
    assert calculator.evaluate_expression("sqrt(16)") == 4
    assert calculator.evaluate_expression("sqrt(16) + log(100, 10)") == 6
    assert calculator.evaluate_expression("round(3.14159, 2)") == pytest.approx(3.14)
    assert calculator.evaluate_expression("abs(-5) + floor(2.9) + ceil(2.1)") == 10
    assert calculator.evaluate_expression("sin(0) + cos(0)") == 1
    assert calculator.evaluate_expression("log2(8) + log10(100)") == 5
    assert calculator.evaluate_expression("exp(0)") == 1
    assert calculator.format_number(0.30000000000000004) == "0.3"

    result = calculator.execute({"expression": "2 + 2"}, {})
    assert result.answer_text == "2 + 2 = 4"
    assert result.data["result"] == 4
    assert "No eval()" in result.message


def test_calculator_rejects_malicious_expressions_and_limits():
    bad_expressions = [
        "",
        "   ",
        "1 +",
        "__import__('os')",
        "().__class__",
        "open('secret.txt')",
        "lambda: 1",
        "[1, 2, 3]",
        "{'a': 1}",
        "'a' * 3",
        "x + 1",
        "math.sqrt(4)",
        "sqrt(4, 5)",
        "round(3.14, 2.5)",
        "round(3.14, 100)",
        "sqrt(-1)",
        "log(0)",
        "log(10, 1)",
        "1 / 0",
        "5 % 0",
        "5 // 0",
        "2 ** 101",
        "9 ** 9 ** 9",
        "10 ** 13",
        "(10 ** 11) * (10 ** 11)",
        "2 ** 40",
        "exp(100)",
        "(-2) ** 0.5",
        "1 + " * 120 + "1",
        "(" * 20 + "1" + ")" * 20,
        "9" * 201,
    ]
    for expression in bad_expressions:
        with pytest.raises(ToolError):
            calculator.evaluate_expression(expression)


def test_calculator_validate_arguments_accepts_and_rejects():
    assert calculator.validate_arguments({"expression": " 6 * 7 "}) == {"expression": "6 * 7"}
    with pytest.raises(ToolError):
        calculator.validate_arguments({"expression": ""})
    with pytest.raises(ToolError):
        calculator.validate_arguments({"expression": "__import__('os')"})
    with pytest.raises(ToolError):
        calculator.validate_arguments({})


# ---------------------------------------------------------------------------
# Date and time
# ---------------------------------------------------------------------------

def test_datetime_tool_local_and_utc_with_fixed_clock():
    fixed = datetime(2026, 12, 31, 14, 5, 9, tzinfo=timezone.utc)
    utc = datetime_tool.execute({"timezone": "utc"}, {"now": fixed})
    assert utc.data["timezone_mode"] == "utc"
    assert utc.data["date"] == "2026-12-31"
    assert utc.data["time"] == "14:05:09"
    assert utc.data["weekday"] == "Thursday"
    assert utc.data["timezone"] == "UTC"
    assert utc.data["utc_offset"] == "UTC+00:00"
    assert "Current UTC date and time" in utc.answer_text

    local = datetime_tool.execute({"timezone": "local"}, {"now": fixed})
    assert local.data["timezone_mode"] == "local"
    assert local.data["date"] == "2026-12-31"
    assert local.data["timezone"]
    assert local.data["utc_offset"].startswith("UTC")
    assert "Current local date and time" in local.answer_text


def test_datetime_tool_works_without_documents_and_validates_timezone():
    result = run_tool("datetime", {"timezone": "utc"}, {})
    assert result.tool == "datetime"
    assert result.data["iso_datetime"]
    with pytest.raises(ToolError):
        datetime_tool.validate_arguments({"timezone": "mars"})
    with pytest.raises(ToolError):
        datetime_tool.validate_arguments({"timezone": 5})


# ---------------------------------------------------------------------------
# Document Search
# ---------------------------------------------------------------------------

def test_document_search_all_four_methods(pipeline):
    indexed = pipeline.get_index("fixed")
    store_before = indexed.store
    chunks_before = len(indexed.chunks)
    query = "What is retrieval augmented generation?"
    for method in RETRIEVAL_METHODS:
        result = run_tool(
            "document_search",
            {
                "query": query,
                "strategy": "fixed",
                "retrieval_method": method,
                "top_k": 2,
                "mmr_lambda": 0.5,
            },
            {"pipeline": pipeline},
        )
        data = result.data
        assert data["retrieval_method"] == method
        assert data["retrieval_method_label"]
        assert data["score_label"]
        assert data["top_k"] == 2
        assert data["retrieval_seconds"] >= 0.0
        assert data["answer_mode"] == "extractive"
        assert "not llm-generated" in data["answer_note"].lower()
        assert len(result.passages) <= 2
        for passage in result.passages:
            assert passage["score_label"] == data["score_label"]
            assert passage["citation"]
            assert passage["chunk_id"]
            assert "text" in passage
        if method == "semantic":
            assert "Cosine" in data["score_label"]
            assert data["mmr_lambda"] is None
        elif method == "bm25":
            assert "BM25" in data["score_label"]
            assert data["query_embedding_seconds"] == 0.0
            assert data["mmr_lambda"] is None
        elif method == "hybrid":
            assert "RRF" in data["score_label"]
            assert data["mmr_lambda"] is None
        else:
            assert "MMR" in data["score_label"]
            assert data["mmr_lambda"] == 0.5
    # The existing index and embeddings are reused, not rebuilt.
    assert pipeline.get_index("fixed").store is store_before
    assert len(indexed.chunks) == chunks_before


def test_document_search_validation_and_missing_documents(pipeline):
    with pytest.raises(MissingDocumentsError):
        run_tool("document_search", {"query": "Python"}, {})
    with pytest.raises(ToolError):
        document_search.validate_arguments({"query": "   "})
    with pytest.raises(ToolError):
        document_search.validate_arguments({"query": "Python", "retrieval_method": "magic"})
    with pytest.raises(ToolError):
        document_search.validate_arguments({"query": "Python", "top_k": 0})
    with pytest.raises(ToolError):
        document_search.validate_arguments({"query": "Python", "top_k": 11})
    with pytest.raises(ToolError):
        document_search.validate_arguments({"query": "Python", "mmr_lambda": 2.0})
    with pytest.raises(ToolError):
        run_tool(
            "document_search",
            {"query": "Python", "strategy": "missing"},
            {"pipeline": pipeline},
        )


def test_document_search_bm25_without_match_is_not_an_error(pipeline):
    result = run_tool(
        "document_search",
        {"query": "zzzznotfound", "retrieval_method": "bm25", "strategy": "fixed"},
        {"pipeline": pipeline},
    )
    assert result.passages == []
    assert result.data["answer"]["insufficient"] is True
    assert result.sources == []


# ---------------------------------------------------------------------------
# Document Summarization
# ---------------------------------------------------------------------------

def test_summarize_uses_chunks_sources_and_labels(pipeline):
    result = run_tool(
        "summarize",
        {"strategy": "fixed", "source": None, "max_sentences": 3},
        {"pipeline": pipeline},
    )
    data = result.data
    assert data["summary_mode"] == "extractive"
    assert "not llm-generated" in data["summary_label"].lower()
    assert "not llm-generated" in result.message.lower()
    assert data["sentence_count"] <= 3
    selected = data["summary_sentences"]
    assert selected
    assert len(result.sources) == len(selected)
    for row, source in zip(selected, result.sources):
        assert row["citation"] == source["citation"]
        assert row["source"] in ("python.txt", "rag.txt")
    # Selected sentences keep document order.
    orders = []
    for row in selected:
        chunk = next(
            c for c in pipeline.get_index("fixed").chunks if c.chunk_id == row["chunk_id"]
        )
        orders.append((row["chunk_id"], row["start_char"] - chunk.start_char))
    assert [row["index"] for row in selected] == list(range(1, len(selected) + 1))
    assert "[" in result.answer_text and "]" in result.answer_text


def test_summarize_source_filter_and_length(pipeline):
    result = run_tool(
        "summarize",
        {"strategy": "fixed", "source": "python.txt", "max_sentences": 2},
        {"pipeline": pipeline},
    )
    assert result.data["source_filter"] == "python.txt"
    assert result.data["sentence_count"] <= 2
    assert all(row["source"] == "python.txt" for row in result.data["summary_sentences"])
    assert all(source["source"] == "python.txt" for source in result.sources)

    one = run_tool(
        "summarize",
        {"strategy": "fixed", "max_sentences": 1},
        {"pipeline": pipeline},
    )
    assert one.data["sentence_count"] == 1

    with pytest.raises(ToolError):
        run_tool(
            "summarize",
            {"strategy": "fixed", "source": "missing.pdf"},
            {"pipeline": pipeline},
        )
    with pytest.raises(ToolError):
        run_tool("summarize", {"max_sentences": 0}, {"pipeline": pipeline})
    with pytest.raises(ToolError):
        run_tool("summarize", {"max_sentences": 21}, {"pipeline": pipeline})
    with pytest.raises(MissingDocumentsError):
        run_tool("summarize", {"max_sentences": 3}, {})


def test_extractive_summary_removes_duplicates_and_keeps_order():
    chunks = [
        make_chunk(
            "a",
            "Alpha beta gamma. Alpha beta gamma. Delta epsilon zeta.",
            source="one.txt",
            start=0,
        ),
        make_chunk(
            "b",
            "Alpha beta gamma. Eta theta iota.",
            source="two.txt",
            start=100,
        ),
    ]
    selected = extractive_summary(chunks, max_sentences=5)
    sentences = [row["sentence"] for row in selected]
    assert len(sentences) == len(set(sentences))
    assert sentences.count("Alpha beta gamma.") == 1
    assert sentences.index("Alpha beta gamma.") < sentences.index("Delta epsilon zeta.")
    assert sentences.index("Delta epsilon zeta.") < sentences.index("Eta theta iota.")


# ---------------------------------------------------------------------------
# Retrieval Selection
# ---------------------------------------------------------------------------

def test_retrieval_selection_heuristics_and_labels(pipeline, documents):
    cases = [
        ("Which retrieval method should I use for an exact keyword lookup?", "bm25"),
        ("Which retrieval method should I use to explain a concept in natural language?", "semantic"),
        ("Which retrieval method should I use for diverse passages across topics?", "mmr"),
        ("Which retrieval method combines meaning and keywords?", "hybrid"),
        ("Should I use BM25 or semantic search?", "hybrid"),
        ("Which retrieval method should I use for BM25?", "bm25"),
    ]
    for query, expected in cases:
        result = run_tool(
            "retrieval_selection",
            {"query": query, "strategy": "fixed"},
            {"pipeline": pipeline, "documents": documents},
        )
        data = result.data
        assert data["recommended_method"] == expected, query
        assert data["recommendation_basis"] == "heuristic"
        assert "Heuristic" in data["heuristic_label"]
        assert "Heuristic" in result.message
        assert data["reason"]
        assert data["supported_methods"] == list(RETRIEVAL_METHODS)
        assert "not compared" in data["score_comparison_note"]
        assert data["chunking_recommendation"]["available"] is False
        assert "No evaluation" in data["chunking_recommendation"]["note"]
        assert result.passages == []


def test_retrieval_selection_reuses_valid_evaluation_only(pipeline, documents):
    evaluation = {
        "collection_fingerprint": fingerprint_documents(documents),
        "dataset_label": "test dataset v1",
        "collection_label": "test collection",
        "report": {
            "recommendations": {
                "balanced": {
                    "mode": "balanced",
                    "recommended_strategy": "recursive",
                    "ranking": ["recursive", "fixed"],
                    "reasons": [
                        "Mode 'balanced' uses weighted normalized metrics.",
                        "'recursive' has the highest weighted score (0.9).",
                    ],
                }
            }
        },
    }
    result = run_tool(
        "retrieval_selection",
        {"query": "Which chunking strategy should I use?", "strategy": "fixed"},
        {"pipeline": pipeline, "evaluation": evaluation, "documents": documents},
    )
    chunking = result.data["chunking_recommendation"]
    assert chunking["available"] is True
    assert chunking["valid_for_current_documents"] is True
    assert chunking["recommended_strategy"] == "recursive"
    assert "recursive" in result.answer_text
    assert result.data["recommended_method"] in RETRIEVAL_METHODS

    other_docs = [Document(text="Different text.", source="other.txt", doc_type="txt")]
    mismatched = run_tool(
        "retrieval_selection",
        {"query": "Which chunking strategy should I use?"},
        {"pipeline": pipeline, "evaluation": evaluation, "documents": other_docs},
    )
    assert mismatched.data["chunking_recommendation"]["available"] is False
    assert "does not match" in mismatched.data["chunking_recommendation"]["note"]

    no_docs = run_tool(
        "retrieval_selection",
        {"query": "Which retrieval method should I use for exact keyword lookup?"},
        {},
    )
    assert no_docs.data["recommended_method"] == "bm25"
    assert no_docs.data["chunking_recommendation"]["available"] is False


def test_retrieval_selection_validation():
    from documind.agent import validate_tool_arguments

    with pytest.raises(ToolError):
        run_tool("retrieval_selection", {"query": "  "}, {})
    with pytest.raises(ToolError):
        validate_tool_arguments("document_search", {"query": "ok", "unknown": 1})
    with pytest.raises(ToolError):
        run_tool("not_a_tool", {}, {})
