"""Tool registry for the DocuMind AI single agent.

The registry holds the five tools, validates arguments against each tool
specification, checks document requirements and executes the selected tool.
"""

from documind.agent.base import (
    MissingDocumentsError,
    TOOL_CALCULATOR,
    TOOL_DATETIME,
    TOOL_DOCUMENT_SEARCH,
    TOOL_LABELS,
    TOOL_NAMES,
    TOOL_RETRIEVAL_SELECTION,
    TOOL_SUMMARIZE,
    ToolError,
    ToolResult,
    ToolSpec,
)
from documind.agent.tools import (
    calculator,
    datetime_tool,
    document_search,
    retrieval_selection,
    summarize,
)

_TOOL_DEFINITIONS = (
    (
        TOOL_DOCUMENT_SEARCH,
        "Search the indexed documents with semantic, BM25, hybrid (RRF) or MMR "
        "retrieval and return a grounded extractive answer with citations.",
        True,
        ("query", "strategy", "retrieval_method", "top_k", "mmr_lambda"),
        document_search.validate_arguments,
        document_search.execute,
    ),
    (
        TOOL_CALCULATOR,
        "Safely evaluate a mathematical expression (arithmetic, parentheses, "
        "powers and common math functions).",
        False,
        ("expression",),
        calculator.validate_arguments,
        calculator.execute,
    ),
    (
        TOOL_DATETIME,
        "Return the current date, time, weekday and timezone from the local "
        "machine clock or UTC.",
        False,
        ("timezone",),
        datetime_tool.validate_arguments,
        datetime_tool.execute,
    ),
    (
        TOOL_SUMMARIZE,
        "Create an offline extractive summary from existing document chunks "
        "with source citations. This is not LLM-generated text.",
        True,
        ("strategy", "source", "max_sentences"),
        summarize.validate_arguments,
        summarize.execute,
    ),
    (
        TOOL_RETRIEVAL_SELECTION,
        "Recommend a retrieval method from query wording with a clear "
        "heuristic label, and reuse a valid existing evaluation for a "
        "chunking recommendation.",
        False,
        ("query", "strategy"),
        retrieval_selection.validate_arguments,
        retrieval_selection.execute,
    ),
)


def _build_registry() -> dict[str, ToolSpec]:
    registry: dict[str, ToolSpec] = {}
    for name, description, requires_documents, parameters, validate, execute in _TOOL_DEFINITIONS:
        registry[name] = ToolSpec(
            name=name,
            label=TOOL_LABELS[name],
            description=description,
            requires_documents=requires_documents,
            parameters=tuple(parameters),
            validate=validate,
            execute=execute,
        )
    return registry


_REGISTRY = _build_registry()


def get_registry() -> dict[str, ToolSpec]:
    """Return the tool registry. Tools are fixed and read-only."""
    return dict(_REGISTRY)


def list_tools() -> list[dict]:
    """Return public metadata for the tool list endpoint and UI."""
    return [
        {
            "name": spec.name,
            "label": spec.label,
            "description": spec.description,
            "requires_documents": spec.requires_documents,
            "parameters": list(spec.parameters),
        }
        for spec in _REGISTRY.values()
    ]


def is_tool_name(name) -> bool:
    return isinstance(name, str) and name.strip().lower() in _REGISTRY


def get_tool(name) -> ToolSpec:
    if not isinstance(name, str) or not name.strip():
        raise ToolError("A tool name is required.")
    normalized = name.strip().lower()
    if normalized not in _REGISTRY:
        raise ToolError(
            f"Unknown tool '{name}'. Use one of: " + ", ".join(TOOL_NAMES)
        )
    return _REGISTRY[normalized]


def validate_tool_arguments(name, arguments) -> dict:
    """Validate a tool name and its argument object against the registry."""
    spec = get_tool(name)
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise ToolError(f"Arguments for tool '{spec.name}' must be a JSON object.")
    unknown = sorted(set(arguments) - set(spec.parameters))
    if unknown:
        raise ToolError(
            f"Unknown argument(s) for tool '{spec.name}': "
            + ", ".join(unknown)
            + ". Allowed arguments: "
            + ", ".join(spec.parameters)
        )
    return spec.validate(arguments)


def run_tool(name, arguments, context) -> ToolResult:
    """Validate arguments, check documents and execute one tool."""
    spec = get_tool(name)
    cleaned = validate_tool_arguments(spec.name, arguments)
    context = context or {}
    pipeline = context.get("pipeline")
    if spec.requires_documents and (
        pipeline is None or not list(pipeline.strategies)
    ):
        raise MissingDocumentsError(
            "No documents are indexed in this session. Process documents in "
            f"Document Ingestion before using the {spec.label} tool."
        )
    return spec.execute(cleaned, context)


__all__ = [
    "get_registry",
    "get_tool",
    "is_tool_name",
    "list_tools",
    "run_tool",
    "validate_tool_arguments",
]
