"""Single-agent orchestration for DocuMind AI (Week 3).

One request -> choose one tool -> validate arguments -> run the tool -> return
a structured answer. No autonomous loop and no multi-agent logic.
"""

import time
from dataclasses import dataclass, field

from documind.agent import registry as tool_registry
from documind.agent.base import (
    AGENT_MODE_LABELS,
    DEFAULT_TOOL_CHOICE,
    LLM_SELECTION_NOTE,
    MANUAL_SELECTION_NOTE,
    RULE_SELECTION_NOTE,
    SELECTION_SOURCE_LABELS,
    TOOL_LABELS,
    ToolError,
)
from documind.agent.selector import (
    SelectionError,
    build_manual_selection,
    llm_select,
    rule_based_select,
)
from documind.retrieval import validate_mmr_lambda, validate_retrieval_method


@dataclass
class AgentResult:
    """Structured result for one agent request."""

    query: str
    tool: str
    tool_label: str
    arguments: dict
    answer_text: str
    tool_result: dict
    sources: list[dict] = field(default_factory=list)
    citations: list[str] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)
    agent_mode: str = "rule_based_fallback"
    agent_mode_label: str = ""
    selection_source: str = "rule_based"
    selection_source_label: str = ""
    selection_reason: str = ""
    selection_note: str = ""
    llm_model: str | None = None
    ollama_available: bool = False
    fallback_reason: str | None = None
    tool_seconds: float = 0.0
    total_seconds: float = 0.0
    message: str = ""

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "tool": self.tool,
            "tool_label": self.tool_label,
            "arguments": self.arguments,
            "answer_text": self.answer_text,
            "tool_result": self.tool_result,
            "sources": self.sources,
            "citations": self.citations,
            "passages": self.passages,
            "agent_mode": self.agent_mode,
            "agent_mode_label": self.agent_mode_label,
            "selection_source": self.selection_source,
            "selection_source_label": self.selection_source_label,
            "selection_reason": self.selection_reason,
            "selection_note": self.selection_note,
            "llm_model": self.llm_model,
            "ollama_available": self.ollama_available,
            "fallback_reason": self.fallback_reason,
            "tool_seconds": round(self.tool_seconds, 4),
            "total_seconds": round(self.total_seconds, 4),
            "message": self.message,
        }


def _validate_params(
    retrieval_method,
    mmr_lambda,
    top_k,
    max_sentences,
    timezone_mode,
) -> dict:
    try:
        method = validate_retrieval_method(retrieval_method)
        lambda_value = validate_mmr_lambda(mmr_lambda)
    except (TypeError, ValueError) as exc:
        raise ToolError(str(exc)) from exc
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= 10:
        raise ToolError("top_k must be an integer between 1 and 10.")
    if (
        isinstance(max_sentences, bool)
        or not isinstance(max_sentences, int)
        or not 1 <= max_sentences <= 20
    ):
        raise ToolError("max_sentences must be an integer between 1 and 20.")
    if timezone_mode is not None:
        if not isinstance(timezone_mode, str):
            raise ToolError("timezone must be 'local' or 'utc'.")
        timezone_mode = timezone_mode.strip().lower()
        if timezone_mode not in ("local", "utc"):
            raise ToolError("timezone must be 'local' or 'utc'.")
    return {
        "strategy": "",
        "retrieval_method": method,
        "top_k": top_k,
        "mmr_lambda": lambda_value,
        "max_sentences": max_sentences,
        "timezone": timezone_mode,
    }


def _build_citations(tool_result) -> list[str]:
    citations = []
    seen = set()
    for source in tool_result.sources:
        citation = source.get("citation")
        if citation and citation not in seen:
            seen.add(citation)
            citations.append(citation)
    for passage in tool_result.passages:
        citation = passage.get("citation")
        if citation and citation not in seen:
            seen.add(citation)
            citations.append(citation)
    return citations


def run_agent(
    message: str,
    *,
    pipeline=None,
    evaluation=None,
    documents=None,
    tool: str = DEFAULT_TOOL_CHOICE,
    strategy: str = "",
    top_k: int = 5,
    retrieval_method: str = "semantic",
    mmr_lambda: float = 0.5,
    source: str | None = None,
    max_sentences: int = 5,
    timezone_mode: str | None = None,
    ollama_client=None,
    ollama_status: dict | None = None,
    now=None,
) -> AgentResult:
    """Run one agent request with LLM, rule-based fallback or manual tool."""
    started = time.perf_counter()
    if not isinstance(message, str) or not message.strip():
        raise ToolError("Type a request first.")
    query = message.strip()
    if not isinstance(strategy, str):
        raise ToolError("strategy must be a strategy name.")
    if source is not None and not isinstance(source, str):
        raise ToolError("source must be a document name.")
    params = _validate_params(
        retrieval_method, mmr_lambda, top_k, max_sentences, timezone_mode
    )
    params["strategy"] = strategy.strip().lower()
    params["source"] = source.strip() if isinstance(source, str) and source.strip() else None

    tool_choice = (tool or DEFAULT_TOOL_CHOICE).strip().lower()
    if tool_choice not in ("auto", "") and tool_choice != DEFAULT_TOOL_CHOICE:
        tool_registry.get_tool(tool_choice)  # validates the name

    if ollama_status is None:
        ollama_available = ollama_client is not None
        ollama_error = None
    else:
        ollama_available = bool(ollama_status.get("available"))
        ollama_error = ollama_status.get("error")

    fallback_reason = None
    selection = None
    if tool_choice not in ("auto", ""):
        selection = build_manual_selection(tool_choice, query, params)
    else:
        if ollama_client is not None and ollama_available:
            try:
                selection = llm_select(query, params, ollama_client)
            except SelectionError as exc:
                fallback_reason = (
                    f"LLM tool selection failed ({exc}). Rule-based selection "
                    "was used instead."
                )
        elif ollama_error:
            fallback_reason = (
                f"Local Ollama is not available ({ollama_error}). Rule-based "
                "selection was used instead."
            )
        else:
            fallback_reason = (
                "Local Ollama is not available. Rule-based selection was used "
                "instead."
            )
        if selection is None:
            selection = rule_based_select(query, params)

    context = {
        "pipeline": pipeline,
        "evaluation": evaluation,
        "documents": documents,
        "now": now,
    }
    tool_started = time.perf_counter()
    tool_result = tool_registry.run_tool(selection.tool, selection.arguments, context)
    tool_seconds = time.perf_counter() - tool_started
    total_seconds = time.perf_counter() - started

    if selection.source == "llm":
        agent_mode = "llm_agent"
        selection_note = LLM_SELECTION_NOTE
    elif selection.source == "manual":
        agent_mode = "manual_tool"
        selection_note = MANUAL_SELECTION_NOTE
    else:
        agent_mode = "rule_based_fallback"
        selection_note = RULE_SELECTION_NOTE

    message_parts = [selection_note]
    if tool_result.message:
        message_parts.append(tool_result.message)
    result = AgentResult(
        query=query,
        tool=selection.tool,
        tool_label=TOOL_LABELS.get(selection.tool, selection.tool),
        arguments=selection.arguments,
        answer_text=tool_result.answer_text,
        tool_result=tool_result.to_dict(),
        sources=list(tool_result.sources),
        citations=_build_citations(tool_result),
        passages=list(tool_result.passages),
        agent_mode=agent_mode,
        agent_mode_label=AGENT_MODE_LABELS.get(agent_mode, agent_mode),
        selection_source=selection.source,
        selection_source_label=SELECTION_SOURCE_LABELS.get(
            selection.source, selection.source
        ),
        selection_reason=selection.reason,
        selection_note=selection_note,
        llm_model=selection.model,
        ollama_available=ollama_available,
        fallback_reason=fallback_reason,
        tool_seconds=tool_seconds,
        total_seconds=total_seconds,
        message=" ".join(message_parts),
    )
    return result


__all__ = ["AgentResult", "run_agent"]
