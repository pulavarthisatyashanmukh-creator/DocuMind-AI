"""Week 3 tests for the single agent, selection modes and fallbacks."""

import pytest

from documind.agent import (
    MissingDocumentsError,
    ToolError,
    run_agent,
)
from documind.agent.selector import (
    SelectionError,
    build_selection_prompt,
    llm_select,
    rule_based_select,
)
from documind.embeddings import EmbeddingModel
from documind.generation.ollama_client import OllamaError
from documind.models import Document
from documind.pipeline import RAGPipeline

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


class FakeOllamaClient:
    """Mocked Ollama client. This is not a real LLM integration test."""

    def __init__(self, response=None, error=None, model="mock-model"):
        self.response = response
        self.error = error
        self.model = model
        self.prompts = []

    def select_model(self, preferred=None):
        if self.error == "select":
            raise OllamaError("mock connection failed")
        return self.model

    def generate(self, prompt, model, temperature=0.1, num_predict=256):
        self.prompts.append(prompt)
        if self.error == "generate":
            raise OllamaError("mock timeout")
        return self.response


OFFLINE = {"available": False, "models": [], "error": "test offline"}


# ---------------------------------------------------------------------------
# Offline rule-based selection
# ---------------------------------------------------------------------------

def test_rule_based_selection_for_all_five_tools(pipeline):
    cases = [
        ("Calculate (12 + 8) * 3 / 5", "calculator"),
        ("What is 2 + 2?", "calculator"),
        ("What is the current date and time in UTC?", "datetime"),
        ("What time is it?", "datetime"),
        ("Summarize the documents in 3 sentences.", "summarize"),
        ("Which retrieval method should I use for exact keyword lookup?", "retrieval_selection"),
        ("What is retrieval augmented generation?", "document_search"),
        ("What is Python used for?", "document_search"),
    ]
    for message, expected in cases:
        result = run_agent(
            message,
            pipeline=pipeline,
            documents=None,
            ollama_status=OFFLINE,
        )
        assert result.tool == expected, message
        assert result.selection_source == "rule_based"
        assert result.agent_mode == "rule_based_fallback"
        assert result.ollama_available is False
        assert result.fallback_reason
        assert "Rule-based" in result.selection_note
        assert "No LLM was used" in result.selection_note
        assert result.tool_seconds >= 0.0
        assert result.total_seconds >= result.tool_seconds


def test_rule_based_selection_does_not_misclassify_document_questions():
    params = {
        "strategy": "fixed",
        "retrieval_method": "semantic",
        "top_k": 5,
        "mmr_lambda": 0.5,
        "max_sentences": 5,
    }
    cases = [
        "What is Python 3.12 used for?",
        "What does the document say about the date of Python's release?",
        "What does the document say about time zones?",
        "What does the document say about retrieval methods?",
        "What is the summary evaluation metric in the document?",
        "According to the document, what is 2 + 2?",
    ]
    for message in cases:
        selection = rule_based_select(message, params)
        assert selection.tool == "document_search", message


def test_calculator_and_datetime_work_without_documents():
    calc = run_agent("Calculate 6 * 7", ollama_status=OFFLINE)
    assert calc.tool == "calculator"
    assert calc.answer_text == "6 * 7 = 42"

    clock = run_agent(
        "What is the current date and time in UTC?",
        ollama_status=OFFLINE,
    )
    assert clock.tool == "datetime"
    assert clock.arguments == {"timezone": "utc"}
    assert clock.tool_result["data"]["timezone_mode"] == "utc"


def test_document_tools_need_documents_and_give_clear_error():
    for message in (
        "What is retrieval augmented generation?",
        "Summarize the documents.",
    ):
        with pytest.raises(MissingDocumentsError) as info:
            run_agent(message, ollama_status=OFFLINE)
        assert "No documents are indexed" in str(info.value)
        assert "Document Ingestion" in str(info.value)

    selection = run_agent(
        "Which retrieval method should I use for exact keyword lookup?",
        ollama_status=OFFLINE,
    )
    assert selection.tool == "retrieval_selection"
    assert selection.tool_result["data"]["recommended_method"] == "bm25"


def test_summarize_rule_extracts_source_and_length(pipeline):
    result = run_agent(
        "Summarize python.txt in 2 sentences.",
        pipeline=pipeline,
        ollama_status=OFFLINE,
    )
    assert result.tool == "summarize"
    assert result.arguments["source"] == "python.txt"
    assert result.arguments["max_sentences"] == 2
    assert result.tool_result["data"]["sentence_count"] <= 2
    assert "not llm-generated" in result.message.lower()
    assert result.tool_result["data"]["summary_label"] == "Extractive summary · not LLM-generated"


def test_document_search_rule_uses_retrieval_settings(pipeline):
    result = run_agent(
        "What is retrieval augmented generation?",
        pipeline=pipeline,
        strategy="recursive",
        top_k=3,
        retrieval_method="hybrid",
        mmr_lambda=0.4,
        ollama_status=OFFLINE,
    )
    assert result.tool == "document_search"
    data = result.tool_result["data"]
    assert data["retrieval_method"] == "hybrid"
    assert data["strategy"] == "recursive"
    assert data["top_k"] == 3
    assert len(result.passages) <= 3
    assert result.sources or result.citations


# ---------------------------------------------------------------------------
# Manual tool selection
# ---------------------------------------------------------------------------

def test_manual_tool_selection_is_labeled_and_validates(pipeline):
    calc = run_agent("2 + 2", tool="calculator", ollama_status=OFFLINE)
    assert calc.tool == "calculator"
    assert calc.selection_source == "manual"
    assert calc.agent_mode == "manual_tool"
    assert calc.answer_text == "2 + 2 = 4"
    assert calc.fallback_reason is None
    assert "Manual selection" in calc.selection_note

    clock = run_agent(
        "What is the current time in UTC?",
        tool="datetime",
        ollama_status=OFFLINE,
    )
    assert clock.tool == "datetime"
    assert clock.arguments["timezone"] == "utc"

    search = run_agent(
        "What is retrieval augmented generation?",
        pipeline=pipeline,
        tool="document_search",
        strategy="fixed",
        retrieval_method="mmr",
        top_k=2,
        mmr_lambda=0.3,
        ollama_status=OFFLINE,
    )
    assert search.tool == "document_search"
    assert search.arguments["retrieval_method"] == "mmr"
    assert search.arguments["mmr_lambda"] == 0.3
    assert search.tool_result["data"]["mmr_lambda"] == 0.3

    summary = run_agent(
        "Summarize this",
        pipeline=pipeline,
        tool="summarize",
        strategy="fixed",
        source="rag.txt",
        max_sentences=2,
        ollama_status=OFFLINE,
    )
    assert summary.tool == "summarize"
    assert summary.arguments["source"] == "rag.txt"
    assert summary.tool_result["data"]["source_filter"] == "rag.txt"

    selection = run_agent(
        "Which retrieval method should I use for diverse results?",
        tool="retrieval_selection",
        ollama_status=OFFLINE,
    )
    assert selection.tool == "retrieval_selection"
    assert selection.tool_result["data"]["recommended_method"] == "mmr"

    with pytest.raises(ToolError):
        run_agent("hello", tool="not_a_tool", ollama_status=OFFLINE)
    with pytest.raises(ToolError):
        run_agent("not math", tool="calculator", ollama_status=OFFLINE)
    with pytest.raises(MissingDocumentsError):
        run_agent("hello", tool="document_search", ollama_status=OFFLINE)
    with pytest.raises(ToolError):
        run_agent(
            "hello",
            pipeline=pipeline,
            tool="document_search",
            strategy="missing",
            ollama_status=OFFLINE,
        )


# ---------------------------------------------------------------------------
# LLM-driven selection with mocked Ollama client
# ---------------------------------------------------------------------------

def test_llm_json_selection_with_mocked_client(pipeline):
    client = FakeOllamaClient(
        response='{"tool": "calculator", "arguments": {"expression": "6 * 7"}}'
    )
    result = run_agent(
        "six times seven",
        pipeline=pipeline,
        ollama_client=client,
        ollama_status={"available": True, "models": ["mock-model"], "error": None},
    )
    assert result.tool == "calculator"
    assert result.answer_text == "6 * 7 = 42"
    assert result.agent_mode == "llm_agent"
    assert result.selection_source == "llm"
    assert result.llm_model == "mock-model"
    assert result.ollama_available is True
    assert result.fallback_reason is None
    assert "not native Ollama function calling" in result.selection_note
    assert "JSON" in result.selection_reason
    assert client.prompts


def test_llm_prompt_does_not_expose_document_contents(pipeline):
    client = FakeOllamaClient(
        response=(
            '{"tool": "document_search", "arguments": '
            '{"query": "What is retrieval augmented generation?"}}'
        )
    )
    result = run_agent(
        "What is retrieval augmented generation?",
        pipeline=pipeline,
        ollama_client=client,
        ollama_status={"available": True, "models": ["mock-model"], "error": None},
    )
    assert result.tool == "document_search"
    assert result.selection_source == "llm"
    assert result.tool_result["data"]["strategy"] == "fixed"
    prompt = client.prompts[0]
    assert DOC_A not in prompt
    assert DOC_B not in prompt
    assert "Retrieval augmented generation finds text" not in prompt
    assert "User request:" in prompt
    assert "JSON response:" in prompt

    params = {"strategy": "recursive", "retrieval_method": "bm25", "top_k": 4}
    direct_prompt = build_selection_prompt("hello", params)
    assert DOC_A not in direct_prompt
    assert "document_search" in direct_prompt
    assert "calculator" in direct_prompt
    assert "JSON" in direct_prompt


def test_llm_json_merges_defaults_and_strips_code_fences(pipeline):
    client = FakeOllamaClient(
        response='```json\n{"tool": "document_search", "arguments": {"query": "Python"}}\n```'
    )
    result = run_agent(
        "Find Python",
        pipeline=pipeline,
        strategy="recursive",
        retrieval_method="hybrid",
        top_k=3,
        ollama_client=client,
        ollama_status={"available": True, "models": ["mock-model"], "error": None},
    )
    assert result.tool == "document_search"
    data = result.tool_result["data"]
    assert data["strategy"] == "recursive"
    assert data["retrieval_method"] == "hybrid"
    assert data["top_k"] == 3


def test_invalid_llm_outputs_fall_back_to_rule_based(pipeline):
    bad_responses = [
        "not json at all",
        "",
        "[]",
        '{"tool": "not_a_tool", "arguments": {}}',
        '{"tool": "calculator", "arguments": {}}',
        '{"tool": "calculator", "arguments": {"expression": "__import__(\'os\')"}}',
        '{"tool": "document_search", "arguments": {"query": "Python", "top_k": 0}}',
        '{"tool": "document_search", "arguments": {"query": "Python", "unknown": 1}}',
        '{"tool": "document_search", "arguments": "bad"}',
        '{"tool": "calculator", "arguments": {"expression": "2+2"}, "extra": 1}',
    ]
    for response in bad_responses:
        client = FakeOllamaClient(response=response)
        result = run_agent(
            "Calculate 2 + 2",
            pipeline=pipeline,
            ollama_client=client,
            ollama_status={"available": True, "models": ["mock-model"], "error": None},
        )
        assert result.tool == "calculator", response
        assert result.answer_text == "2 + 2 = 4"
        assert result.selection_source == "rule_based"
        assert result.agent_mode == "rule_based_fallback"
        assert result.llm_model is None
        assert result.fallback_reason
        assert "LLM tool selection failed" in result.fallback_reason
        assert "Rule-based" in result.selection_note
        assert "LLM-driven selection:" not in result.selection_note


def test_llm_errors_fall_back_gracefully(pipeline):
    for error in ("generate", "select"):
        client = FakeOllamaClient(response="{}", error=error)
        result = run_agent(
            "Calculate 2 + 2",
            pipeline=pipeline,
            ollama_client=client,
            ollama_status={"available": True, "models": ["mock-model"], "error": None},
        )
        assert result.tool == "calculator"
        assert result.selection_source == "rule_based"
        assert result.fallback_reason
        assert "Ollama" in result.fallback_reason

    no_model = FakeOllamaClient(response="{}", model=None)
    result = run_agent(
        "Calculate 2 + 2",
        pipeline=pipeline,
        ollama_client=no_model,
        ollama_status={"available": True, "models": [], "error": None},
    )
    assert result.tool == "calculator"
    assert result.agent_mode == "rule_based_fallback"
    assert "no local model" in result.fallback_reason.lower()

    timeout_client = FakeOllamaClient(response="{}", error="generate")
    with pytest.raises(SelectionError):
        llm_select("Calculate 2 + 2", {}, timeout_client)


def test_llm_selection_missing_required_arguments_falls_back(pipeline):
    client = FakeOllamaClient(response='{"tool": "document_search", "arguments": {}}')
    result = run_agent(
        "What is Python?",
        pipeline=pipeline,
        ollama_client=client,
        ollama_status={"available": True, "models": ["mock-model"], "error": None},
    )
    assert result.tool == "document_search"
    assert result.selection_source == "rule_based"
    assert "query" in result.fallback_reason.lower()


def test_llm_selection_of_document_tool_without_documents_is_clear_error():
    client = FakeOllamaClient(
        response='{"tool": "document_search", "arguments": {"query": "Python"}}'
    )
    with pytest.raises(MissingDocumentsError):
        run_agent(
            "Find Python",
            ollama_client=client,
            ollama_status={"available": True, "models": ["mock-model"], "error": None},
        )
