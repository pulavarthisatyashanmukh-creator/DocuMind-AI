"""Week 3 API tests for the single AI agent."""

import pytest
from fastapi.testclient import TestClient

from documind.agent import MAX_AGENT_HISTORY
from documind.api import service
from documind.api.schemas import AgentRequest
from documind.generation.ollama_client import OllamaError
from main import app

SAMPLE_QUESTION = "What is retrieval augmented generation?"


class FakeOllamaClient:
    """Mocked Ollama client for API tests. Not a real LLM integration test."""

    def __init__(self, read_timeout=2.0, generate_timeout=15.0):
        self.read_timeout = read_timeout
        self.generate_timeout = generate_timeout

    def select_model(self, preferred=None):
        return "mock-model"

    def generate(self, prompt, model, temperature=0.1, num_predict=256):
        return '{"tool": "calculator", "arguments": {"expression": "6 * 7"}}'


class BrokenOllamaClient(FakeOllamaClient):
    def generate(self, prompt, model, temperature=0.1, num_predict=256):
        raise OllamaError("mock timeout")


@pytest.fixture(autouse=True)
def clean_sessions_and_caches(monkeypatch):
    service.clear_sessions()
    service.clear_ollama_cache()
    monkeypatch.setattr(
        service,
        "get_ollama_status_cached",
        lambda ttl=15.0: {
            "available": False,
            "base_url": "http://127.0.0.1:11434",
            "models": [],
            "error": "test offline",
        },
    )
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


def agent_run(client, **body):
    return client.post("/api/agent/run", json=body)


# ---------------------------------------------------------------------------
# Tools endpoint and no-document tools
# ---------------------------------------------------------------------------

def test_agent_tools_endpoint_lists_all_tools(client):
    response = client.get("/api/agent/tools")
    assert response.status_code == 200, response.text
    data = response.json()
    names = [tool["name"] for tool in data["tools"]]
    assert names == [
        "document_search",
        "calculator",
        "datetime",
        "summarize",
        "retrieval_selection",
    ]
    labels = {tool["name"]: tool["label"] for tool in data["tools"]}
    assert labels == {
        "document_search": "Document Search",
        "calculator": "Calculator",
        "datetime": "Date and Time",
        "summarize": "Document Summarization",
        "retrieval_selection": "Retrieval Selection",
    }
    requires = {tool["name"]: tool["requires_documents"] for tool in data["tools"]}
    assert requires["calculator"] is False
    assert requires["datetime"] is False
    assert requires["retrieval_selection"] is False
    assert requires["document_search"] is True
    assert requires["summarize"] is True
    assert data["default_tool"] == "auto"
    assert data["max_history"] == MAX_AGENT_HISTORY
    assert "not native Ollama function calling" in data["llm_selection_note"]
    assert "No LLM" in data["rule_selection_note"]
    assert data["ollama"]["available"] is False


def test_calculator_and_datetime_work_without_documents(client):
    calc = agent_run(client, message="Calculate (12 + 8) * 3 / 5")
    assert calc.status_code == 200, calc.text
    data = calc.json()
    assert data["query"] == "Calculate (12 + 8) * 3 / 5"
    assert data["tool"] == "calculator"
    assert data["tool_label"] == "Calculator"
    assert data["arguments"] == {"expression": "(12 + 8) * 3 / 5"}
    assert data["answer_text"] == "(12 + 8) * 3 / 5 = 12"
    assert data["selection_source"] == "rule_based"
    assert data["agent_mode"] == "rule_based_fallback"
    assert "No LLM" in data["selection_note"]
    assert data["fallback_reason"]
    assert data["ollama_available"] is False
    assert data["llm_model"] is None
    assert data["tool_seconds"] >= 0.0
    assert data["total_seconds"] >= data["tool_seconds"]
    assert data["tool_result"]["data"]["result"] == 12

    clock = agent_run(client, message="What is the current date and time in UTC?")
    assert clock.status_code == 200, clock.text
    clock_data = clock.json()
    assert clock_data["tool"] == "datetime"
    assert clock_data["arguments"] == {"timezone": "utc"}
    assert clock_data["tool_result"]["data"]["timezone_mode"] == "utc"
    assert "Current UTC date and time" in clock_data["answer_text"]

    utc_by_param = agent_run(
        client,
        message="What is the current time?",
        tool="datetime",
        timezone="utc",
    )
    assert utc_by_param.status_code == 200
    assert utc_by_param.json()["tool_result"]["data"]["timezone_mode"] == "utc"
    assert utc_by_param.json()["agent_mode"] == "manual_tool"


def test_document_tools_missing_documents_return_clear_error(client):
    search = agent_run(client, message=SAMPLE_QUESTION)
    assert search.status_code == 409
    assert "No documents are indexed" in search.json()["detail"]
    assert "Document Ingestion" in search.json()["detail"]

    summary = agent_run(client, message="Summarize the documents in 3 sentences.")
    assert summary.status_code == 409
    assert "Document Summarization" in summary.json()["detail"]

    manual_search = agent_run(
        client, message=SAMPLE_QUESTION, tool="document_search"
    )
    assert manual_search.status_code == 409

    manual_summary = agent_run(client, message="summary", tool="summarize")
    assert manual_summary.status_code == 409


# ---------------------------------------------------------------------------
# All five tools through the API with documents
# ---------------------------------------------------------------------------

def test_document_search_api_all_four_methods(client):
    use_lexical(client)
    process_sample(client)
    for method in ("semantic", "bm25", "hybrid", "mmr"):
        response = agent_run(
            client,
            message=SAMPLE_QUESTION,
            tool="document_search",
            strategy="recursive",
            retrieval_method=method,
            top_k=3,
            mmr_lambda=0.5,
        )
        assert response.status_code == 200, (method, response.text)
        data = response.json()
        assert data["tool"] == "document_search"
        assert data["tool_label"] == "Document Search"
        assert data["agent_mode"] == "manual_tool"
        assert data["selection_source"] == "manual"
        assert data["arguments"]["retrieval_method"] == method
        assert data["arguments"]["strategy"] == "recursive"
        result = data["tool_result"]["data"]
        assert result["retrieval_method"] == method
        assert result["retrieval_method_label"]
        assert result["score_label"]
        assert result["mmr_lambda"] == (0.5 if method == "mmr" else None)
        assert len(data["passages"]) == 3
        for passage in data["passages"]:
            assert passage["citation"]
            assert passage["source"]
            assert passage["chunk_id"]
            assert passage["score_label"] == result["score_label"]
            assert "text" in passage
        assert len(data["citations"]) >= 1
        assert result["retrieval_seconds"] >= 0.0
        assert data["answer_text"]


def test_auto_document_search_and_summarize_api(client):
    use_lexical(client)
    process_sample(client)
    search = agent_run(client, message=SAMPLE_QUESTION)
    assert search.status_code == 200, search.text
    search_data = search.json()
    assert search_data["tool"] == "document_search"
    assert search_data["selection_source"] == "rule_based"
    assert search_data["tool_result"]["data"]["retrieval_method"] == "semantic"
    assert search_data["sources"]

    summary = agent_run(client, message="Summarize the documents in 4 sentences.")
    assert summary.status_code == 200, summary.text
    summary_data = summary.json()
    assert summary_data["tool"] == "summarize"
    assert summary_data["arguments"]["max_sentences"] == 4
    summary_result = summary_data["tool_result"]["data"]
    assert summary_result["summary_mode"] == "extractive"
    assert "not llm-generated" in summary_result["summary_label"].lower()
    assert summary_result["sentence_count"] <= 4
    assert summary_data["sources"]
    assert summary_data["citations"]

    filtered = agent_run(
        client,
        message="Summarize this document",
        tool="summarize",
        strategy="recursive",
        source="python_basics.txt",
        max_sentences=2,
    )
    assert filtered.status_code == 200, filtered.text
    filtered_data = filtered.json()
    assert filtered_data["tool_result"]["data"]["source_filter"] == "python_basics.txt"
    assert all(
        source["source"] == "python_basics.txt" for source in filtered_data["sources"]
    )
    assert filtered_data["tool_result"]["data"]["sentence_count"] <= 2


def test_retrieval_selection_api_and_heuristic_labels(client):
    response = agent_run(
        client,
        message="Which retrieval method should I use for exact keyword lookup?",
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["tool"] == "retrieval_selection"
    result = data["tool_result"]["data"]
    assert result["recommended_method"] == "bm25"
    assert result["recommendation_basis"] == "heuristic"
    assert "Heuristic" in result["heuristic_label"]
    assert "not compared" in result["score_comparison_note"]
    assert result["chunking_recommendation"]["available"] is False
    assert "not a measured evaluation" in data["answer_text"].lower() or "heuristic" in data["answer_text"].lower()
    assert data["passages"] == []
    assert data["citations"] == []


# ---------------------------------------------------------------------------
# Validation, manual selection and mocked LLM mode
# ---------------------------------------------------------------------------

def test_agent_request_validation(client):
    bad_cases = [
        ({"message": "   "}, "Type a request first"),
        ({"message": "hello", "tool": "magic"}, "Unknown tool"),
        ({"message": "hello", "tool": "calculator", "top_k": 0}, "top_k"),
        ({"message": "hello", "tool": "calculator", "top_k": 11}, "top_k"),
        ({"message": "hello", "tool": "calculator", "max_sentences": 0}, "max_sentences"),
        ({"message": "hello", "tool": "calculator", "max_sentences": 21}, "max_sentences"),
        ({"message": "hello", "tool": "calculator", "retrieval_method": "magic"}, "Unknown retrieval method"),
        ({"message": "hello", "tool": "calculator", "mmr_lambda": 2.0}, "mmr_lambda"),
        ({"message": "hello", "tool": "calculator", "timezone": "mars"}, "timezone"),
        ({"message": "hello", "tool": "calculator", "source": "x" * 201}, "source"),
    ]
    for body, expected in bad_cases:
        response = agent_run(client, **body)
        assert response.status_code == 400, (body, response.text)
        assert expected in response.json()["detail"]

    malicious = agent_run(
        client, message="__import__('os').system('echo hi')", tool="calculator"
    )
    assert malicious.status_code == 400
    detail = malicious.json()["detail"].lower()
    assert "allowed" in detail or "invalid" in detail

    zero = agent_run(client, message="1 / 0", tool="calculator")
    assert zero.status_code == 400
    assert "Division by zero" in zero.json()["detail"]

    manual_summary = use_lexical(client)
    assert manual_summary["backend"] == "lexical"
    assert agent_run(client, message="hello", tool="summarize").status_code == 409


def test_llm_mode_through_api_with_mocked_client(client, monkeypatch):
    monkeypatch.setattr(
        service,
        "get_ollama_status_cached",
        lambda ttl=15.0: {
            "available": True,
            "base_url": "http://127.0.0.1:11434",
            "models": ["mock-model"],
            "error": None,
        },
    )
    monkeypatch.setattr(service, "OllamaClient", FakeOllamaClient)
    response = agent_run(client, message="six times seven")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["tool"] == "calculator"
    assert data["answer_text"] == "6 * 7 = 42"
    assert data["agent_mode"] == "llm_agent"
    assert data["agent_mode_label"] == "LLM-driven selection (JSON prompt)"
    assert data["selection_source"] == "llm"
    assert data["selection_source_label"] == "LLM-driven"
    assert data["llm_model"] == "mock-model"
    assert data["ollama_available"] is True
    assert data["fallback_reason"] is None
    assert "not native Ollama function calling" in data["selection_note"]
    assert data["message"]


def test_llm_failure_through_api_falls_back(client, monkeypatch):
    monkeypatch.setattr(
        service,
        "get_ollama_status_cached",
        lambda ttl=15.0: {
            "available": True,
            "base_url": "http://127.0.0.1:11434",
            "models": ["mock-model"],
            "error": None,
        },
    )
    monkeypatch.setattr(service, "OllamaClient", BrokenOllamaClient)
    response = agent_run(client, message="Calculate 2 + 2")
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["tool"] == "calculator"
    assert data["answer_text"] == "2 + 2 = 4"
    assert data["agent_mode"] == "rule_based_fallback"
    assert data["selection_source"] == "rule_based"
    assert data["llm_model"] is None
    assert data["ollama_available"] is True
    assert data["fallback_reason"]
    assert "LLM tool selection failed" in data["fallback_reason"]
    assert "LLM-driven selection:" not in data["selection_note"]


# ---------------------------------------------------------------------------
# History, clearing, bounds and session isolation
# ---------------------------------------------------------------------------

def test_agent_history_and_clear(client):
    first = agent_run(client, message="Calculate 2 + 2")
    second = agent_run(client, message="What is the current time in UTC?")
    assert first.status_code == second.status_code == 200
    history = client.get("/api/agent/history")
    assert history.status_code == 200
    payload = history.json()
    assert payload["count"] == 2
    assert payload["max_history"] == MAX_AGENT_HISTORY
    assert [entry["query"] for entry in payload["history"]] == [
        "Calculate 2 + 2",
        "What is the current time in UTC?",
    ]
    assert payload["history"][0]["tool"] == "calculator"
    assert payload["history"][1]["tool"] == "datetime"
    assert payload["history"][0]["id"]
    assert payload["history"][0]["timestamp"]

    cleared = client.post("/api/agent/clear")
    assert cleared.status_code == 200
    assert cleared.json()["history"] == []
    assert client.get("/api/agent/history").json()["count"] == 0


def test_agent_history_is_bounded():
    session, _created = service.get_or_create_session(None)
    for index in range(MAX_AGENT_HISTORY + 5):
        service.agent_run(
            session,
            AgentRequest(message=f"Calculate {index} + 1", tool="calculator"),
        )
    history = service.agent_history(session)["history"]
    assert len(history) == MAX_AGENT_HISTORY
    assert history[0]["query"] == "Calculate 5 + 1"
    assert history[-1]["query"] == f"Calculate {MAX_AGENT_HISTORY + 4} + 1"


def test_agent_session_isolation(client):
    use_lexical(client)
    process_sample(client)
    own = agent_run(client, message=SAMPLE_QUESTION)
    assert own.status_code == 200

    with TestClient(app) as other:
        other_history = other.get("/api/agent/history").json()
        assert other_history["count"] == 0
        other_search = agent_run(other, message=SAMPLE_QUESTION)
        assert other_search.status_code == 409
        other_calc = agent_run(other, message="Calculate 1 + 1")
        assert other_calc.status_code == 200
        assert other_calc.json()["answer_text"] == "1 + 1 = 2"
        assert other.get("/api/agent/history").json()["count"] == 1
        assert other.get("/api/agent/history").json()["history"][0]["query"] == "Calculate 1 + 1"

    assert client.get("/api/agent/history").json()["count"] == 1
    assert client.get("/api/agent/history").json()["history"][0]["query"] == SAMPLE_QUESTION


def test_agent_history_resets_when_documents_change(client):
    use_lexical(client)
    process_sample(client)
    assert agent_run(client, message="Calculate 2 + 2").status_code == 200
    assert client.get("/api/agent/history").json()["count"] == 1
    process_sample(client)
    assert client.get("/api/agent/history").json()["count"] == 0


# ---------------------------------------------------------------------------
# Backward compatibility and frontend markers
# ---------------------------------------------------------------------------

def test_week_one_and_week_two_endpoints_still_work(client):
    use_lexical(client)
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    processed = process_sample(client)
    assert processed.json()["total_seconds"] >= 0.0

    overview = client.get("/api/overview")
    assert overview.status_code == 200
    assert overview.json()["indexed"] is True

    search = client.post(
        "/api/retrieval/search",
        json={
            "query": SAMPLE_QUESTION,
            "strategy": "recursive",
            "top_k": 2,
            "retrieval_method": "hybrid",
        },
    )
    assert search.status_code == 200
    assert search.json()["retrieval_method"] == "hybrid"

    qa = client.post(
        "/api/qa",
        json={
            "question": SAMPLE_QUESTION,
            "strategy": "recursive",
            "top_k": 2,
            "retrieval_method": "semantic",
        },
    )
    assert qa.status_code == 200
    assert qa.json()["result"]["answer"]["mode"] == "extractive"


def test_frontend_has_ai_agent_section(client):
    page = client.get("/")
    assert page.status_code == 200
    html = page.text
    for marker in (
        "AI Agent",
        "agentMessage",
        "agentTool",
        "agentStrategy",
        "agentMethod",
        "agentTopK",
        "agentLambda",
        "agentSummaryLength",
        "agentSource",
        "agentRunBtn",
        "clearAgentBtn",
        "agentOutput",
        "agentProgress",
        "User Query",
        "Tool Selection",
        "Tool Execution",
        "Final Answer",
    ):
        assert marker in html, marker
    js = client.get("/js/app.js").text
    for marker in (
        "/api/agent/run",
        "/api/agent/tools",
        "/api/agent/history",
        "/api/agent/clear",
        "sendAgent",
        "clearAgent",
        "loadAgent",
        "renderAgentHistory",
        "Rule-based selection",
        "LLM-driven selection",
        "Manual tool selection",
    ):
        assert marker in js, marker
    assert ".innerHTML" not in js
    css = client.get("/css/style.css").text
    assert ".agent-controls" in css
    assert ".agent-flow" in css
