"""Single-agent tool system for DocuMind AI (Week 3).

The agent chooses one of five tools per request:
    - document_search
    - calculator
    - datetime
    - summarize
    - retrieval_selection

Selection can be LLM-driven (local Ollama JSON prompt), offline rule-based or
manual. Rule-based selection is clearly labeled and is not LLM-generated.
"""

from documind.agent.agent import AgentResult, run_agent
from documind.agent.base import (
    AGENT_MODES,
    AGENT_MODE_LABELS,
    DEFAULT_TOOL_CHOICE,
    LLM_SELECTION_NOTE,
    MANUAL_SELECTION_NOTE,
    MAX_AGENT_HISTORY,
    RULE_SELECTION_NOTE,
    SELECTION_SOURCES,
    SELECTION_SOURCE_LABELS,
    TOOL_LABELS,
    TOOL_NAMES,
    MissingDocumentsError,
    ToolError,
    ToolResult,
)
from documind.agent.registry import (
    get_registry,
    get_tool,
    list_tools,
    run_tool,
    validate_tool_arguments,
)
from documind.agent.selector import (
    SelectionError,
    ToolSelection,
    build_manual_selection,
    llm_select,
    rule_based_select,
)

__all__ = [
    "AGENT_MODES",
    "AGENT_MODE_LABELS",
    "AgentResult",
    "DEFAULT_TOOL_CHOICE",
    "LLM_SELECTION_NOTE",
    "MANUAL_SELECTION_NOTE",
    "MAX_AGENT_HISTORY",
    "MissingDocumentsError",
    "RULE_SELECTION_NOTE",
    "SELECTION_SOURCES",
    "SELECTION_SOURCE_LABELS",
    "SelectionError",
    "TOOL_LABELS",
    "TOOL_NAMES",
    "ToolError",
    "ToolResult",
    "ToolSelection",
    "build_manual_selection",
    "get_registry",
    "get_tool",
    "list_tools",
    "llm_select",
    "rule_based_select",
    "run_agent",
    "run_tool",
    "validate_tool_arguments",
]
