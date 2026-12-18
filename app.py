"""DocuMind AI Streamlit application (Phase 6).

Run with:

    .venv/Scripts/streamlit run app.py

The app is a thin shell. Reusable work lives in documind/ modules:
    - documind/ui/sections.py : render functions for the six sections
    - documind/ui/service.py  : upload validation, previews, export helpers
    - documind/ui/cache.py    : cached embedding model and Ollama checks
    - documind/ui/state.py    : session state keys and index invalidation
    - documind/evaluation/runner.py : reusable evaluation runner
    - documind/generation/    : extractive and optional generative answers
"""

import streamlit as st

from documind.ui import cache, sections, theme
from documind.ui.service import check_pipeline_freshness
from documind.ui.state import SECTIONS, init_session_state, invalidate_indexes
from documind.vectorstore import resolve_store_backend

PAGE_TITLE = "DocuMind AI"


def build_sidebar() -> tuple[str, str, str]:
    """Render sidebar navigation and runtime settings. Returns choices."""
    with st.sidebar:
        st.markdown(f"## {theme.APP_NAME}")
        st.caption(theme.APP_SUBTITLE)
        section = st.radio("Navigation", list(SECTIONS), key="nav_section")
        st.divider()
        with st.expander("Runtime settings", expanded=True):
            backend = st.selectbox(
                "Embedding backend",
                options=["auto", "onnx", "lexical"],
                index=0,
                key="backend_choice",
                help=(
                    "'auto' tries Sentence Transformers, then ONNX Runtime, "
                    "then the lexical hash fallback. Sentence Transformers is "
                    "blocked by Windows application control on this machine."
                ),
            )
            store_choice = st.selectbox(
                "Vector store backend",
                options=["auto", "faiss", "numpy"],
                index=0,
                key="store_choice",
                help="'auto' uses FAISS when available, else the NumPy store.",
            )
        st.caption(
            "Embedding: Sentence Transformers is blocked by Windows on this "
            "machine; ONNX Runtime is the active neural backend."
        )
    return section, backend, store_choice


def main() -> None:
    st.set_page_config(
        page_title=PAGE_TITLE,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(theme.THEME_CSS, unsafe_allow_html=True)
    init_session_state(st.session_state)

    section, backend, store_choice = build_sidebar()

    try:
        model = cache.get_embedding_model(backend)
    except Exception as exc:  # backend not available (for example blocked DLL)
        st.error(f"Cannot start embedding backend '{backend}': {exc}")
        return

    resolved_store = resolve_store_backend(store_choice)
    st.sidebar.divider()
    st.sidebar.caption(f"Active embedding: {model.name} · {model.dimension} dims")
    st.sidebar.caption(f"Active vector store: {resolved_store}")

    # Invalidate indexes when documents, settings or embedding config changed.
    if st.session_state.pipeline is not None:
        freshness = check_pipeline_freshness(
            st.session_state.pipeline_config,
            st.session_state.docs,
            model.config.embedding_id,
            resolved_store,
        )
        if not freshness.fresh:
            invalidate_indexes(st.session_state, freshness.reason)

    if st.session_state.invalidation_message and st.session_state.pipeline is None:
        st.warning(st.session_state.invalidation_message)

    if section == "Overview":
        sections.render_overview(model, store_choice)
    elif section == "Document Ingestion":
        sections.render_ingestion(model, store_choice)
    elif section == "Chunk Explorer":
        sections.render_chunk_explorer()
    elif section == "Evaluation Dashboard":
        sections.render_evaluation(model, store_choice)
    elif section == "Intelligent Recommendation":
        sections.render_recommendation()
    elif section == "Document Q&A":
        sections.render_qa(model, store_choice)


if __name__ == "__main__":
    main()
