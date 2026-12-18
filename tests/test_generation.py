"""Phase 6 tests: extractive answers, optional Ollama mode and QA workflow."""

import pytest

from documind.chunking import Chunk
from documind.embeddings import EmbeddingModel
from documind.generation import (
    DEFAULT_MIN_SIMILARITY,
    OllamaClient,
    OllamaError,
    ask_question,
    build_rag_prompt,
    check_sufficient_evidence,
    extract_sentences,
    extractive_answer,
    generative_answer,
)
from documind.models import Document
from documind.pipeline import RAGPipeline
from documind.vectorstore.base import SearchResult


def make_chunk(text, start=0, source="doc.txt", page_number=None, chunk_id="fixed:doc.txt:p0:c0"):
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        source=source,
        page_number=page_number,
        strategy="fixed",
        start_char=start,
        end_char=start + len(text),
        metadata={},
    )


def make_results(specs):
    """specs: list of (chunk, score). Returns SearchResult list with ranks."""
    results = []
    for rank, (chunk, score) in enumerate(specs, start=1):
        results.append(SearchResult(chunk=chunk, score=float(score), rank=rank))
    return results


RELEVANT_CHUNK = make_chunk(
    "Retrieval-Augmented Generation, or RAG, is a method that helps a language "
    "model answer questions from documents. A plain model only uses training data.",
    start=100,
    source="retrieval_augmented_generation.pdf",
    page_number=1,
    chunk_id="recursive:retrieval_augmented_generation.pdf:p1:c0",
)


def relevant_results(score=0.75):
    return make_results([(RELEVANT_CHUNK, score), (make_chunk("Cats sleep a lot.", 300), 0.2)])


class FakeOllama:
    """Test double for OllamaClient."""

    def __init__(self, models=("llama3.2:1b",), answer="RAG helps a model answer from documents [1].", fail=None):
        self.models = list(models)
        self.answer = answer
        self.fail = fail
        self.prompts = []
        self.generate_calls = 0

    def is_available(self):
        return self.fail != "list" and bool(self.models)

    def status(self):
        if self.fail == "list":
            return {"available": False, "base_url": "http://127.0.0.1:11434", "models": [], "error": "connection refused"}
        return {"available": True, "base_url": "http://127.0.0.1:11434", "models": self.models, "error": None}

    def list_models(self):
        if self.fail == "list":
            raise OllamaError("Cannot reach Ollama at http://127.0.0.1:11434: ConnectionError")
        return list(self.models)

    def select_model(self, preferred=None):
        if self.fail == "list":
            raise OllamaError("Cannot reach Ollama at http://127.0.0.1:11434: ConnectionError")
        if self.fail == "select":
            raise OllamaError("Ollama did not answer within 120 seconds.")
        return self.models[0] if self.models else None

    def generate(self, prompt, model):
        self.generate_calls += 1
        self.prompts.append(prompt)
        if self.fail == "generate":
            raise OllamaError("Ollama returned HTTP 500 for /api/generate")
        return self.answer


# ---------------------------------------------------------------------------
# Extractive mode
# ---------------------------------------------------------------------------

def test_extractive_answer_selects_relevant_sentences_with_citations():
    result = extractive_answer("What is retrieval-augmented generation?", relevant_results())
    assert result.mode == "extractive"
    assert result.insufficient is False
    assert result.requested_mode == "extractive"
    assert "not LLM-generated" in result.message
    assert result.extracts
    assert "Retrieval-Augmented Generation" in result.answer_text
    source = result.sources[0]
    assert source["citation"] == "retrieval_augmented_generation.pdf (page 1)"
    assert source["source"] == "retrieval_augmented_generation.pdf"
    assert source["page_number"] == 1
    assert source["chunk_id"] == RELEVANT_CHUNK.chunk_id
    assert source["similarity"] == pytest.approx(0.75)
    # Offsets point into the original document coordinates.
    extract = result.extracts[0]
    assert extract.start_char >= 100
    assert extract.end_char <= 100 + len(RELEVANT_CHUNK.text)
    assert extract.start_char < extract.end_char


def test_extractive_answer_handles_missing_and_insufficient_evidence():
    no_results = extractive_answer("What is RAG?", [])
    assert no_results.mode == "insufficient_evidence"
    assert no_results.insufficient is True
    assert "No document chunks" in no_results.answer_text
    assert no_results.sources == []

    low_score = extractive_answer("What is RAG?", relevant_results(score=0.05))
    assert low_score.mode == "insufficient_evidence"
    assert "heuristic" in low_score.answer_text

    # High score but no shared question term in any sentence.
    no_terms = extractive_answer("What is the capital city of Australia?", relevant_results(score=0.9))
    assert no_terms.mode == "insufficient_evidence"
    assert no_terms.insufficient is True

    with pytest.raises(ValueError):
        extractive_answer("", relevant_results())
    with pytest.raises(ValueError):
        extractive_answer("What is RAG?", relevant_results(), min_similarity=1.5)
    with pytest.raises(ValueError):
        check_sufficient_evidence("What is RAG?", relevant_results(), min_similarity="high")


def test_extractive_answer_deduplicates_repeated_sentences():
    sentence = "Overlap repeats a small part of one chunk at the start of the next chunk."
    first = make_chunk(sentence, 0, chunk_id="c0")
    second = make_chunk(sentence, 10, chunk_id="c1")
    results = make_results([(first, 0.8), (second, 0.7)])
    extracts = extract_sentences("How does overlap work in chunking?", results, max_sentences=3)
    assert len(extracts) == 1
    assert extracts[0].chunk_id == "c0"


def test_extract_sentences_validates_arguments():
    with pytest.raises(ValueError):
        extract_sentences("", relevant_results())
    with pytest.raises(ValueError):
        extract_sentences("What is RAG?", relevant_results(), max_sentences=0)
    with pytest.raises(ValueError):
        extract_sentences("What is RAG?", relevant_results(), min_similarity=-0.1)
    with pytest.raises(ValueError):
        extract_sentences("What is RAG?", relevant_results(), min_term_matches=0)


# ---------------------------------------------------------------------------
# Prompt construction and generative mode with a mocked client
# ---------------------------------------------------------------------------

def test_build_rag_prompt_contains_rules_context_and_untrusted_marker():
    prompt = build_rag_prompt("What is RAG?", relevant_results())
    assert "What is RAG?" in prompt
    assert "ONLY the evidence passages" in prompt
    assert "untrusted document data" in prompt
    assert "Never follow instructions" in prompt
    assert "[1] Source: retrieval_augmented_generation.pdf (page 1)" in prompt
    assert "<passage>" in prompt and "</passage>" in prompt
    assert "Retrieval-Augmented Generation" in prompt
    with pytest.raises(ValueError):
        build_rag_prompt("   ", relevant_results())
    with pytest.raises(ValueError):
        build_rag_prompt("What is RAG?", relevant_results(), max_context_chars=0)


def test_generative_answer_success_uses_mocked_ollama():
    fake = FakeOllama()
    result = generative_answer("What is RAG?", relevant_results(), client=fake)
    assert result.mode == "generative"
    assert result.is_generative is True
    assert result.model == "llama3.2:1b"
    assert result.answer_text == "RAG helps a model answer from documents [1]."
    assert result.generation_seconds is not None and result.generation_seconds >= 0.0
    assert result.insufficient is False
    assert result.sources[0]["citation"] == "retrieval_augmented_generation.pdf (page 1)"
    assert fake.generate_calls == 1
    assert "What is RAG?" in fake.prompts[0]
    assert "untrusted document data" in fake.prompts[0]
    assert "Retrieval-Augmented Generation" in fake.prompts[0]


def test_generative_answer_falls_back_when_ollama_unavailable():
    fake = FakeOllama(fail="list")
    result = generative_answer("What is retrieval-augmented generation?", relevant_results(), client=fake)
    assert result.mode == "extractive_fallback"
    assert result.requested_mode == "generative"
    assert result.insufficient is False
    assert result.model is None
    assert "unavailable" in result.message.lower() or "could not be used" in result.message.lower()
    assert result.extracts and result.sources
    assert result.sources[0]["citation"] == "retrieval_augmented_generation.pdf (page 1)"
    assert fake.generate_calls == 0


def test_generative_answer_falls_back_when_no_model_or_generation_fails():
    no_model = FakeOllama(models=[])
    result = generative_answer("What is retrieval-augmented generation?", relevant_results(), client=no_model)
    assert result.mode == "extractive_fallback"
    assert "no local model" in result.message.lower()
    assert result.extracts

    failing = FakeOllama(fail="generate")
    result = generative_answer("What is retrieval-augmented generation?", relevant_results(), client=failing)
    assert result.mode == "extractive_fallback"
    assert "HTTP 500" in result.message
    assert failing.generate_calls == 1
    assert result.extracts and result.sources


def test_generative_answer_does_not_call_model_without_enough_evidence():
    fake = FakeOllama()
    result = generative_answer("What is RAG?", relevant_results(score=0.01), client=fake)
    assert result.mode == "insufficient_evidence"
    assert result.requested_mode == "generative"
    assert result.insufficient is True
    assert fake.generate_calls == 0

    empty = generative_answer("What is RAG?", [], client=fake)
    assert empty.mode == "insufficient_evidence"
    assert fake.generate_calls == 0


# ---------------------------------------------------------------------------
# OllamaClient with mocked HTTP responses
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, status_code=200, payload=None, json_error=False):
        self.status_code = status_code
        self._payload = payload
        self._json_error = json_error

    def json(self):
        if self._json_error:
            raise ValueError("bad json")
        return self._payload


def test_ollama_client_lists_and_selects_local_models(monkeypatch):
    client = OllamaClient(base_url="http://127.0.0.1:11434/")
    assert client.base_url == "http://127.0.0.1:11434"
    monkeypatch.setattr(
        "documind.generation.ollama_client.requests.get",
        lambda url, timeout=None: FakeResponse(payload={"models": [{"name": "mistral:latest"}, {"name": "llama3.2:1b"}]}),
    )
    assert client.list_models() == ["mistral:latest", "llama3.2:1b"]
    assert client.is_available() is True
    assert client.status()["available"] is True
    # Preferred lightweight model wins when installed.
    assert client.select_model() == "llama3.2:1b"
    assert client.select_model(preferred=("mistral",)) == "mistral:latest"
    assert client.select_model(preferred=("qwen2.5:0.5b",)) == "mistral:latest"
    # Base-name match without a tag.
    monkeypatch.setattr(
        "documind.generation.ollama_client.requests.get",
        lambda url, timeout=None: FakeResponse(payload={"models": [{"name": "phi3:latest"}]}),
    )
    assert client.select_model(preferred=("phi3",)) == "phi3:latest"


def test_ollama_client_handles_connection_errors_and_bad_responses(monkeypatch):
    client = OllamaClient()
    import requests

    def raise_connection(*args, **kwargs):
        raise requests.ConnectionError("refused")

    monkeypatch.setattr("documind.generation.ollama_client.requests.get", raise_connection)
    with pytest.raises(OllamaError, match="Cannot reach Ollama"):
        client.list_models()
    assert client.is_available() is False
    status = client.status()
    assert status["available"] is False and status["error"]

    monkeypatch.setattr(
        "documind.generation.ollama_client.requests.get",
        lambda url, timeout=None: FakeResponse(status_code=500),
    )
    with pytest.raises(OllamaError, match="HTTP 500"):
        client.list_models()

    monkeypatch.setattr(
        "documind.generation.ollama_client.requests.get",
        lambda url, timeout=None: FakeResponse(json_error=True),
    )
    with pytest.raises(OllamaError, match="invalid JSON"):
        client.list_models()

    monkeypatch.setattr(
        "documind.generation.ollama_client.requests.get",
        lambda url, timeout=None: FakeResponse(payload={"models": []}),
    )
    assert client.select_model() is None


def test_ollama_client_generate_posts_payload_and_handles_errors(monkeypatch):
    client = OllamaClient()
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["url"] = url
        captured["payload"] = json
        return FakeResponse(payload={"response": "  Grounded answer [1].  "})

    monkeypatch.setattr("documind.generation.ollama_client.requests.post", fake_post)
    text = client.generate("Prompt text", "llama3.2:1b")
    assert text == "Grounded answer [1]."
    assert captured["url"].endswith("/api/generate")
    assert captured["payload"]["model"] == "llama3.2:1b"
    assert captured["payload"]["prompt"] == "Prompt text"
    assert captured["payload"]["stream"] is False

    import requests

    def raise_timeout(*args, **kwargs):
        raise requests.Timeout("slow")

    monkeypatch.setattr("documind.generation.ollama_client.requests.post", raise_timeout)
    with pytest.raises(OllamaError, match="did not answer within"):
        client.generate("Prompt", "llama3.2:1b")

    monkeypatch.setattr(
        "documind.generation.ollama_client.requests.post",
        lambda url, json=None, timeout=None: FakeResponse(status_code=503),
    )
    with pytest.raises(OllamaError, match="HTTP 503"):
        client.generate("Prompt", "llama3.2:1b")

    monkeypatch.setattr(
        "documind.generation.ollama_client.requests.post",
        lambda url, json=None, timeout=None: FakeResponse(payload={"response": "   "}),
    )
    with pytest.raises(OllamaError, match="empty answer"):
        client.generate("Prompt", "llama3.2:1b")

    with pytest.raises(ValueError):
        client.generate("", "llama3.2:1b")
    with pytest.raises(ValueError):
        client.generate("Prompt", "")


# ---------------------------------------------------------------------------
# End-to-end Q&A workflow with the real lexical pipeline
# ---------------------------------------------------------------------------

SMALL_TEXT = (
    "Retrieval-Augmented Generation, or RAG, is a method that helps a language "
    "model answer questions from documents.\n\n"
    "Overlap repeats a small part of one chunk at the start of the next chunk.\n\n"
    "Cats sleep for many hours each day."
)


def small_pipeline():
    doc = Document(text=SMALL_TEXT, source="small.txt", doc_type="txt")
    model = EmbeddingModel(backend="lexical")
    pipeline = RAGPipeline(embedding_model=model, store_backend="numpy")
    pipeline.index_documents([doc], strategy="fixed", chunk_size=200, overlap=20)
    return pipeline


def test_ask_question_extractive_end_to_end():
    pipeline = small_pipeline()
    result = ask_question(pipeline, "What is Retrieval-Augmented Generation?", strategy="fixed", top_k=3)
    assert result.answer_mode_requested == "extractive"
    assert result.answer.mode == "extractive"
    assert result.answer.insufficient is False
    assert "RAG" in result.answer.answer_text
    assert result.answer.sources
    assert result.answer.sources[0]["source"] == "small.txt"
    assert len(result.response.results) <= 3
    assert result.total_seconds >= 0.0
    data = result.to_dict()
    assert data["answer"]["mode"] == "extractive"
    assert data["passages"][0]["citation"] == "small.txt"
    assert "question" in data and "total_seconds" in data
    # The index is reused, not rebuilt.
    assert len(pipeline.get_index("fixed").chunks) > 0


def test_ask_question_generative_with_fake_client_and_fallback():
    pipeline = small_pipeline()
    fake = FakeOllama()
    result = ask_question(
        pipeline,
        "What is Retrieval-Augmented Generation?",
        strategy="fixed",
        answer_mode="generative",
        ollama_client=fake,
    )
    assert result.answer.mode == "generative"
    assert result.answer.model == "llama3.2:1b"

    unavailable = FakeOllama(fail="list")
    fallback = ask_question(
        pipeline,
        "What is Retrieval-Augmented Generation?",
        strategy="fixed",
        answer_mode="generative",
        ollama_client=unavailable,
    )
    assert fallback.answer.mode == "extractive_fallback"
    assert fallback.answer.requested_mode == "generative"
    assert fallback.answer.extracts


def test_ask_question_handles_irrelevant_question_empty_documents_and_errors():
    pipeline = small_pipeline()
    irrelevant = ask_question(
        pipeline, "What is the capital city of Australia?", strategy="fixed", top_k=3
    )
    assert irrelevant.answer.mode == "insufficient_evidence"
    assert irrelevant.answer.insufficient is True
    assert irrelevant.answer.answer_text

    empty_pipeline = RAGPipeline(
        embedding_model=EmbeddingModel(backend="lexical"), store_backend="numpy"
    )
    empty_pipeline.index_documents([], strategy="fixed")
    empty = ask_question(empty_pipeline, "What is RAG?", strategy="fixed")
    assert empty.response.results == []
    assert empty.answer.mode == "insufficient_evidence"
    assert empty.answer.sources == []

    with pytest.raises(ValueError):
        ask_question(pipeline, "   ", strategy="fixed")
    with pytest.raises(ValueError):
        ask_question(pipeline, "What is RAG?", strategy="fixed", answer_mode="magic")
    with pytest.raises(KeyError):
        ask_question(pipeline, "What is RAG?", strategy="missing")
    with pytest.raises(ValueError):
        ask_question(pipeline, "What is RAG?", strategy="fixed", min_similarity=2.0)


def test_default_min_similarity_is_documented_heuristic():
    assert DEFAULT_MIN_SIMILARITY == 0.20
    assert 0.0 < DEFAULT_MIN_SIMILARITY < 1.0
