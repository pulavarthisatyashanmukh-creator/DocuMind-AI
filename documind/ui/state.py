"""Session state helpers for the DocuMind AI Streamlit app."""

from documind.ui.service import fingerprint_documents

SECTIONS = (
    "Overview",
    "Document Ingestion",
    "Chunk Explorer",
    "Evaluation Dashboard",
    "Intelligent Recommendation",
    "Document Q&A",
)

DEFAULT_STATE = {
    "docs": None,
    "doc_overview": [],
    "doc_source": None,
    "doc_collection_label": None,
    "pipeline": None,
    "pipeline_config": None,
    "processed_summary": None,
    "evaluation": None,
    "chat_history": [],
    "agent_history": [],
    "invalidation_message": None,
}


def init_session_state(state) -> None:
    """Fill missing session state keys with defaults."""
    for key, value in DEFAULT_STATE.items():
        if key not in state:
            state[key] = value


def invalidate_indexes(state, reason: str) -> None:
    """Drop indexes and results that no longer match the current settings."""
    state["pipeline"] = None
    state["pipeline_config"] = None
    state["processed_summary"] = None
    state["evaluation"] = None
    state["chat_history"] = []
    state["agent_history"] = []
    state["invalidation_message"] = reason


def get_valid_recommendation(state) -> str | None:
    """Return the recommended strategy only if it matches current documents.

    A recommendation is valid for Q&A when an evaluation exists for exactly
    the current document collection and the recommended strategy is indexed.
    """
    evaluation = state.get("evaluation") if hasattr(state, "get") else None
    pipeline = state.get("pipeline") if hasattr(state, "get") else None
    documents = state.get("docs") if hasattr(state, "get") else None
    if not evaluation or pipeline is None or not documents:
        return None
    if evaluation.get("collection_fingerprint") != fingerprint_documents(documents):
        return None
    recommendations = (evaluation.get("report") or {}).get("recommendations") or {}
    balanced = recommendations.get("balanced") or {}
    strategy = balanced.get("recommended_strategy")
    if strategy and strategy in pipeline.strategies:
        return strategy
    return None


__all__ = [
    "DEFAULT_STATE",
    "SECTIONS",
    "get_valid_recommendation",
    "init_session_state",
    "invalidate_indexes",
]
