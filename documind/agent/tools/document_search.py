"""Document Search tool.

Reuses the existing RAGPipeline.search() and existing indexes. Supports the
four Week 2 retrieval methods (semantic, BM25, hybrid RRF and MMR). The cosine
similarity threshold is applied to semantic retrieval only.
"""

from documind.agent.base import TOOL_DOCUMENT_SEARCH, MissingDocumentsError, ToolError, ToolResult
from documind.generation.extractive import DEFAULT_MIN_SIMILARITY, extractive_answer
from documind.retrieval import (
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RETRIEVAL_METHOD,
    validate_mmr_lambda,
    validate_retrieval_method,
)

MAX_TOP_K = 10
MAX_SENTENCES = 3


def validate_arguments(arguments: dict) -> dict:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolError("Type a question or search query for document search.")
    strategy = arguments.get("strategy", "")
    if strategy is None:
        strategy = ""
    if not isinstance(strategy, str):
        raise ToolError("strategy must be a strategy name.")
    raw_method = arguments.get("retrieval_method", DEFAULT_RETRIEVAL_METHOD)
    raw_lambda = arguments.get("mmr_lambda", DEFAULT_MMR_LAMBDA)
    try:
        method = validate_retrieval_method(raw_method)
        lambda_value = validate_mmr_lambda(raw_lambda)
    except (TypeError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    top_k = arguments.get("top_k", 5)
    if isinstance(top_k, bool) or not isinstance(top_k, int):
        raise ToolError("top_k must be an integer between 1 and 10.")
    if top_k < 1 or top_k > MAX_TOP_K:
        raise ToolError("top_k must be between 1 and 10.")
    return {
        "query": query.strip(),
        "strategy": strategy.strip().lower(),
        "retrieval_method": method,
        "top_k": top_k,
        "mmr_lambda": lambda_value,
    }


def _resolve_strategy(pipeline, strategy: str) -> tuple[str, object]:
    strategies = list(pipeline.strategies)
    if not strategies:
        raise MissingDocumentsError(
            "No documents are indexed in this session. Process documents in "
            "Document Ingestion before using the Document Search tool."
        )
    chosen = strategy or strategies[0]
    if chosen not in strategies:
        raise ToolError(
            f"No index for strategy '{chosen}'. Indexed strategies: "
            + ", ".join(strategies)
        )
    return chosen, pipeline.get_index(chosen)


def execute(arguments: dict, context: dict) -> ToolResult:
    pipeline = context.get("pipeline")
    if pipeline is None:
        raise MissingDocumentsError(
            "No documents are indexed in this session. Process documents in "
            "Document Ingestion before using the Document Search tool."
        )
    query = arguments["query"]
    strategy, _indexed = _resolve_strategy(pipeline, arguments["strategy"])
    method = arguments["retrieval_method"]
    top_k = arguments["top_k"]
    lambda_value = arguments["mmr_lambda"]

    response = pipeline.search(
        query,
        strategy,
        top_k=top_k,
        method=method,
        mmr_lambda=lambda_value,
    )
    answer = extractive_answer(
        query,
        response.results,
        max_sentences=MAX_SENTENCES,
        min_similarity=DEFAULT_MIN_SIMILARITY,
        apply_score_threshold=(method == "semantic"),
    )
    payload = response.to_dict()
    passages = payload["results"]
    retrieval_seconds = round(
        response.query_embedding_seconds + response.search_seconds, 6
    )
    if answer.insufficient:
        answer_text = answer.answer_text
    else:
        answer_text = answer.answer_text

    data = {
        "query": query,
        "strategy": strategy,
        "strategy_label": response.strategy_label,
        "retrieval_method": method,
        "retrieval_method_label": response.retrieval_method_label,
        "score_label": response.score_label,
        "mmr_lambda": response.mmr_lambda,
        "top_k": top_k,
        "count": len(passages),
        "query_embedding_seconds": round(response.query_embedding_seconds, 6),
        "search_seconds": round(response.search_seconds, 6),
        "retrieval_seconds": retrieval_seconds,
        "embedding_backend": response.embedding_backend,
        "vector_store_backend": response.vector_store_backend,
        "answer": answer.to_dict(),
        "answer_mode": "extractive",
        "answer_note": "Extractive grounded answer from retrieved sentences. This is not LLM-generated text.",
        "method_note": (
            "Scores use the method-specific scale shown on each passage. "
            "Raw scores from different retrieval methods must not be compared."
        ),
    }
    message = (
        "Grounded answer: extractive sentences from retrieved passages with "
        "citations. This is not LLM-generated text. Scores use the "
        f"method-specific scale ({response.score_label}); do not compare raw "
        "scores across retrieval methods."
    )
    return ToolResult(
        tool=TOOL_DOCUMENT_SEARCH,
        answer_text=answer_text,
        message=message,
        mode_label=f"Document search · {response.retrieval_method_label}",
        data=data,
        sources=list(answer.sources),
        passages=passages,
    )


__all__ = ["MAX_SENTENCES", "MAX_TOP_K", "execute", "validate_arguments"]
