"""Shared types and constants for the DocuMind AI single-agent system (Week 3).

The agent chooses one tool per request, validates the arguments against the
tool registry, runs the tool and returns a structured result. It has no
autonomous loops and no multi-agent logic.
"""

from dataclasses import dataclass, field
from typing import Any, Callable

TOOL_DOCUMENT_SEARCH = "document_search"
TOOL_CALCULATOR = "calculator"
TOOL_DATETIME = "datetime"
TOOL_SUMMARIZE = "summarize"
TOOL_RETRIEVAL_SELECTION = "retrieval_selection"

TOOL_NAMES = (
    TOOL_DOCUMENT_SEARCH,
    TOOL_CALCULATOR,
    TOOL_DATETIME,
    TOOL_SUMMARIZE,
    TOOL_RETRIEVAL_SELECTION,
)

TOOL_LABELS = {
    TOOL_DOCUMENT_SEARCH: "Document Search",
    TOOL_CALCULATOR: "Calculator",
    TOOL_DATETIME: "Date and Time",
    TOOL_SUMMARIZE: "Document Summarization",
    TOOL_RETRIEVAL_SELECTION: "Retrieval Selection",
}

DEFAULT_TOOL_CHOICE = "auto"
MAX_AGENT_HISTORY = 20

AGENT_MODES = ("llm_agent", "rule_based_fallback", "manual_tool")
AGENT_MODE_LABELS = {
    "llm_agent": "LLM-driven selection (JSON prompt)",
    "rule_based_fallback": "Rule-based selection (offline, no LLM)",
    "manual_tool": "Manual tool selection",
}

SELECTION_SOURCES = ("llm", "rule_based", "manual")
SELECTION_SOURCE_LABELS = {
    "llm": "LLM-driven",
    "rule_based": "Rule-based (offline)",
    "manual": "Manual",
}

LLM_SELECTION_NOTE = (
    "LLM-driven selection: the local Ollama model chose the tool from a JSON "
    "prompt. This is not native Ollama function calling."
)
RULE_SELECTION_NOTE = (
    "Rule-based selection (offline): deterministic keyword rules chose the "
    "tool. No LLM was used for selection."
)
MANUAL_SELECTION_NOTE = "Manual selection: the tool was chosen by the user."


class ToolError(ValueError):
    """Error for invalid tool arguments or invalid tool input."""


class MissingDocumentsError(ToolError):
    """Error for a document-dependent tool when no documents are indexed."""


@dataclass(frozen=True)
class ToolSpec:
    """Definition of one tool in the registry."""

    name: str
    label: str
    description: str
    requires_documents: bool
    parameters: tuple[str, ...]
    validate: Callable[[dict], dict]
    execute: Callable[[dict, dict], "ToolResult"]


@dataclass
class ToolResult:
    """Structured result from one tool execution."""

    tool: str
    answer_text: str
    message: str = ""
    mode_label: str = ""
    data: dict = field(default_factory=dict)
    sources: list[dict] = field(default_factory=list)
    passages: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool": self.tool,
            "answer_text": self.answer_text,
            "message": self.message,
            "mode_label": self.mode_label,
            "data": self.data,
            "sources": self.sources,
            "passages": self.passages,
        }


__all__ = [
    "AGENT_MODES",
    "AGENT_MODE_LABELS",
    "DEFAULT_TOOL_CHOICE",
    "LLM_SELECTION_NOTE",
    "MANUAL_SELECTION_NOTE",
    "MAX_AGENT_HISTORY",
    "MissingDocumentsError",
    "RULE_SELECTION_NOTE",
    "SELECTION_SOURCES",
    "SELECTION_SOURCE_LABELS",
    "TOOL_CALCULATOR",
    "TOOL_DATETIME",
    "TOOL_DOCUMENT_SEARCH",
    "TOOL_LABELS",
    "TOOL_NAMES",
    "TOOL_RETRIEVAL_SELECTION",
    "TOOL_SUMMARIZE",
    "ToolError",
    "ToolResult",
    "ToolSpec",
]
