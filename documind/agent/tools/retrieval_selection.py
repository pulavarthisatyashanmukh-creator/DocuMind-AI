"""Retrieval Selection tool.

Recommends a retrieval method from query wording with clear heuristic labels.
The tool never compares raw scores across different retrieval methods, because
each method has its own score scale. For chunking strategy recommendations it
reuses an existing evaluation only when that evaluation matches the current
documents and the recommended strategy is indexed.
"""

import re

from documind.agent.base import TOOL_RETRIEVAL_SELECTION, ToolError, ToolResult
from documind.retrieval import RETRIEVAL_METHODS, RETRIEVAL_METHOD_LABELS
from documind.ui.service import fingerprint_documents

MODE_LABELS = {
    "accuracy_first": "Accuracy-first",
    "speed_first": "Speed-first",
    "balanced": "Balanced",
}

_DIVERSITY_PATTERN = re.compile(
    r"\b(divers\w*|different (?:passages|results|perspectives|topics)|"
    r"avoid (?:duplicates|redundan\w*)|non-?redundant|multiple perspectives|"
    r"cover different)\b",
    re.IGNORECASE,
)
_HYBRID_PATTERN = re.compile(
    r"\b(combine|combines|combining|combination|both|balanced|broad|mixed|blend)\b",
    re.IGNORECASE,
)
_KEYWORD_PATTERN = re.compile(
    r'("[^"]{2,}"|\b(exact|keyword lookup|keyword search|literal|acronym|'
    r"identifier|find the word|occurrences?|term match)\b)",
    re.IGNORECASE,
)
_CONCEPTUAL_PATTERN = re.compile(
    r"\b(what is|what are|how does|how do|why|explain|meaning|definition|"
    r"define|concept|understand|paraphrase|similar wording|conceptual)\b",
    re.IGNORECASE,
)


def validate_arguments(arguments: dict) -> dict:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolError("Type a query so the tool can recommend a retrieval method.")
    strategy = arguments.get("strategy", "")
    if strategy is None:
        strategy = ""
    if not isinstance(strategy, str):
        raise ToolError("strategy must be a strategy name.")
    return {"query": query.strip(), "strategy": strategy.strip().lower()}


def recommend_retrieval_method(query: str) -> dict:
    """Heuristic retrieval method recommendation from query wording."""
    if not isinstance(query, str) or not query.strip():
        raise ToolError("Type a query so the tool can recommend a retrieval method.")
    text = " ".join(query.lower().split())
    named = []
    for method in RETRIEVAL_METHODS:
        if re.search(rf"\b{re.escape(method)}\b", text):
            named.append(method)
    if "maximal marginal relevance" in text and "mmr" not in named:
        named.append("mmr")
    if re.search(r"\brrf\b", text) and "hybrid" not in named:
        named.append("hybrid")

    signals = []
    if _DIVERSITY_PATTERN.search(text):
        signals.append("diversity_requested")
        if len(named) > 1:
            signals.append("multiple_methods_mentioned")
        return {
            "method": "mmr",
            "reason": (
                "The query asks for varied, non-redundant passages. MMR "
                "re-ranks semantic candidates to balance relevance and diversity."
            ),
            "signals": signals,
        }
    if _HYBRID_PATTERN.search(text):
        signals.append("combined_or_balanced_request")
        if len(named) > 1:
            signals.append("multiple_methods_mentioned")
        return {
            "method": "hybrid",
            "reason": (
                "The query asks for a balanced or combined approach. Hybrid "
                "retrieval fuses semantic and BM25 rankings with RRF, so it "
                "uses meaning and exact keywords."
            ),
            "signals": signals,
        }
    if _KEYWORD_PATTERN.search(text):
        signals.append("exact_keyword_lookup")
        if len(named) > 1:
            signals.append("multiple_methods_mentioned")
        return {
            "method": "bm25",
            "reason": (
                "The query looks like an exact keyword or term lookup. BM25 "
                "ranks literal term matches and needs no query embedding."
            ),
            "signals": signals,
        }
    if len(named) > 1:
        signals.append("multiple_methods_mentioned")
        return {
            "method": "hybrid",
            "reason": (
                "The query names more than one retrieval method. Hybrid "
                "retrieval fuses semantic and BM25 rankings with RRF."
            ),
            "signals": signals,
        }
    if len(named) == 1:
        method = named[0]
        signals.append("method_named")
        reasons = {
            "semantic": (
                "The query names semantic retrieval. Semantic search matches "
                "meaning with dense embeddings and cosine similarity."
            ),
            "bm25": (
                "The query names BM25. BM25 ranks literal keyword matches with "
                "an unbounded keyword score."
            ),
            "hybrid": (
                "The query names hybrid retrieval. Hybrid fusion (RRF) "
                "combines semantic and BM25 rankings."
            ),
            "mmr": (
                "The query names MMR. MMR re-ranks semantic candidates to "
                "balance relevance and diversity."
            ),
        }
        return {"method": method, "reason": reasons[method], "signals": signals}
    if _CONCEPTUAL_PATTERN.search(text):
        signals.append("conceptual_question")
        return {
            "method": "semantic",
            "reason": (
                "The query is a natural-language conceptual question. Semantic "
                "search matches meaning even when the exact words differ."
            ),
            "signals": signals,
        }
    signals.append("default_balanced")
    return {
        "method": "hybrid",
        "reason": (
            "The query has no strong keyword, diversity or pure-semantic "
            "signal. Hybrid retrieval combines semantic and BM25 rankings "
            "with RRF as a balanced default."
        ),
        "signals": signals,
    }


def _chunking_recommendation(pipeline, evaluation, documents) -> dict:
    base = {
        "available": False,
        "valid_for_current_documents": False,
        "recommended_strategy": None,
        "mode": "balanced",
        "mode_label": MODE_LABELS["balanced"],
        "ranking": [],
        "reasons": [],
        "dataset_label": None,
        "collection_label": None,
        "note": "",
    }
    if pipeline is None or not documents:
        base["note"] = (
            "No indexed documents in this session. Process documents and run "
            "an evaluation for a measured chunking recommendation."
        )
        return base
    if not evaluation:
        base["note"] = (
            "No evaluation results yet. Run an evaluation in the Evaluation "
            "Dashboard for a measured chunking recommendation."
        )
        return base
    matches = bool(documents) and (
        evaluation.get("collection_fingerprint") == fingerprint_documents(documents)
    )
    report = evaluation.get("report") or {}
    recommendations = report.get("recommendations") or {}
    chosen = recommendations.get("balanced") or next(
        iter(recommendations.values()), None
    )
    if not matches or not chosen:
        base["note"] = (
            "The existing evaluation does not match the current documents. "
            "Run a new evaluation for a valid chunking recommendation."
        )
        return base
    strategy = chosen.get("recommended_strategy")
    if strategy not in pipeline.strategies:
        base["note"] = (
            "The recommended chunking strategy is not indexed in this session. "
            "Process all strategies and run a new evaluation."
        )
        return base
    mode = chosen.get("mode") or "balanced"
    return {
        "available": True,
        "valid_for_current_documents": True,
        "recommended_strategy": strategy,
        "mode": mode,
        "mode_label": MODE_LABELS.get(mode, mode),
        "ranking": list(chosen.get("ranking") or []),
        "reasons": list(chosen.get("reasons") or []),
        "dataset_label": evaluation.get("dataset_label"),
        "collection_label": evaluation.get("collection_label"),
        "note": (
            "Reused from the existing evaluation for the current document "
            f"collection ({MODE_LABELS.get(mode, mode)} mode)."
        ),
    }


def execute(arguments: dict, context: dict) -> ToolResult:
    query = arguments["query"]
    recommendation = recommend_retrieval_method(query)
    method = recommendation["method"]
    chunking = _chunking_recommendation(
        context.get("pipeline"), context.get("evaluation"), context.get("documents")
    )
    lines = [
        f"Recommended retrieval method: {RETRIEVAL_METHOD_LABELS[method]} ({method}).",
        f"Reason: {recommendation['reason']}",
        (
            "Basis: heuristic rule from query wording. This is not a measured "
            "evaluation of retrieval methods. Raw scores from different "
            "methods are not compared."
        ),
    ]
    if chunking["available"]:
        lines.append(
            "Chunking strategy from the existing evaluation "
            f"({chunking['mode_label']} mode): {chunking['recommended_strategy']}."
        )
        if chunking["reasons"]:
            lines.append("Evaluation reason: " + chunking["reasons"][1] if len(chunking["reasons"]) > 1 else "Evaluation reason: " + chunking["reasons"][0])
    else:
        lines.append(chunking["note"])
    return ToolResult(
        tool=TOOL_RETRIEVAL_SELECTION,
        answer_text="\n".join(lines),
        message=(
            "Heuristic retrieval recommendation based on query wording. It is "
            "clearly labeled as a heuristic, not a measured evaluation of "
            "retrieval methods. Chunking recommendations reuse an existing "
            "evaluation only when it matches the current documents."
        ),
        mode_label="Heuristic retrieval recommendation (not measured)",
        data={
            "query": query,
            "recommended_method": method,
            "recommended_method_label": RETRIEVAL_METHOD_LABELS[method],
            "recommendation_basis": "heuristic",
            "heuristic_label": "Heuristic recommendation based on query wording",
            "reason": recommendation["reason"],
            "signals": recommendation["signals"],
            "supported_methods": list(RETRIEVAL_METHODS),
            "score_comparison_note": (
                "Raw scores from semantic, BM25, hybrid and MMR retrieval use "
                "different scales and are not compared."
            ),
            "chunking_recommendation": chunking,
            "strategy_requested": arguments.get("strategy", ""),
        },
    )


__all__ = [
    "execute",
    "recommend_retrieval_method",
    "validate_arguments",
]
