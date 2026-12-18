"""Phase 6 tests: Streamlit app smoke, navigation and workflows with AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


def make_app():
    return AppTest.from_file(str(APP_PATH), default_timeout=180)


def section_names(app):
    return app.sidebar.radio[0].options


def select_backend(app, value):
    for box in app.selectbox:
        if box.key == "backend_choice":
            box.select(value)
            break
    app.run()


def test_app_starts_without_errors():
    app = make_app()
    app.run()
    assert len(app.exception) == 0
    assert section_names(app) == [
        "Overview",
        "Document Ingestion",
        "Chunk Explorer",
        "Evaluation Dashboard",
        "Intelligent Recommendation",
        "Document Q&A",
    ]
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Documents"] == "0"
    assert metrics["Chunks"] == "0"
    assert metrics["Embedding model"] == "all-MiniLM-L6-v2"
    assert metrics["Vector store"] in ("faiss", "numpy")


def test_empty_sections_show_helpful_messages_without_errors():
    app = make_app()
    app.run()
    select_backend(app, "lexical")
    expected_info = {
        "Chunk Explorer": "Process documents in Document Ingestion first",
        "Intelligent Recommendation": "Run an evaluation in the Evaluation Dashboard first",
        "Document Q&A": "Process documents in Document Ingestion before asking questions",
    }
    for section, text in expected_info.items():
        app.sidebar.radio[0].set_value(section).run()
        assert len(app.exception) == 0, f"{section}: {[e.value for e in app.exception]}"
        infos = " ".join(item.value for item in app.info)
        assert text in infos, f"{section} missing info text: {infos}"


def test_full_workflow_with_lexical_backend():
    app = make_app()
    app.run()
    select_backend(app, "lexical")

    # 1. Ingestion: process the built-in sample documents.
    app.sidebar.radio[0].set_value("Document Ingestion").run()
    app.button(key="process_button").click().run()
    assert len(app.exception) == 0, [e.value for e in app.exception]
    assert len(app.error) == 0, [e.value for e in app.error]
    success_text = " ".join(item.value for item in app.success)
    assert "Built-in sample documents" in success_text

    # Overview now shows real counts.
    app.sidebar.radio[0].set_value("Overview").run()
    metrics = {metric.label: metric.value for metric in app.metric}
    assert int(metrics["Documents"]) == 4
    assert int(metrics["Chunks"]) > 60
    assert metrics["Vector store"] in ("faiss", "numpy")

    # 2. Chunk Explorer.
    app.sidebar.radio[0].set_value("Chunk Explorer").run()
    assert len(app.exception) == 0
    explorer_metrics = {metric.label: metric.value for metric in app.metric}
    assert explorer_metrics["Total chunks"] != "0"
    assert len(app.expander) > 0

    # 3. Evaluation Dashboard: run the sample evaluation.
    app.sidebar.radio[0].set_value("Evaluation Dashboard").run()
    app.button(key="run_sample_eval").click().run()
    assert len(app.exception) == 0, [e.value for e in app.exception]
    assert len(app.error) == 0, [e.value for e in app.error]
    assert any("Sample evaluation finished" in item.value for item in app.success)
    assert len(app.dataframe) >= 1
    assert len(app.get("download_button")) == 2

    # 4. Intelligent Recommendation.
    app.sidebar.radio[0].set_value("Intelligent Recommendation").run()
    assert len(app.exception) == 0
    rec_metrics = {metric.label: metric.value for metric in app.metric}
    assert rec_metrics["Recommended strategy"] in ("fixed", "recursive", "semantic")
    assert rec_metrics["Tie"] in ("yes", "no")
    mode_radio = [r for r in app.radio if r.key == "rec_mode"][0]
    for label in ("Accuracy-first", "Speed-first", "Balanced"):
        mode_radio.set_value(label).run()
        assert len(app.exception) == 0
        assert {metric.label: metric.value for metric in app.metric}[
            "Recommended strategy"
        ] in ("fixed", "recursive", "semantic")

    # 5. Document Q&A: recommended strategy option, answer, citations, clear.
    app.sidebar.radio[0].set_value("Document Q&A").run()
    assert len(app.exception) == 0
    strategy_box = [s for s in app.selectbox if s.key == "qa_strategy"][0]
    assert any("Recommended strategy:" in option for option in strategy_box.options)
    app.text_input(key="qa_question").input(
        "What is retrieval augmented generation?"
    ).run()
    app.button(key="qa_ask").click().run()
    assert len(app.exception) == 0, [e.value for e in app.exception]
    assert len(app.error) == 0, [e.value for e in app.error]
    assert any(
        "What is retrieval augmented generation?" in item.value for item in app.markdown
    )
    assert any(
        "Extractive" in item.value for item in app.caption
    ), "extractive mode label must be shown"
    assert len(app.expander) > 0, "retrieved passages must be shown"

    app.button(key="qa_clear").click().run()
    assert len(app.exception) == 0
    assert any("Chat history cleared" in item.value for item in app.info)


def test_ingestion_rejects_invalid_chunk_settings():
    app = make_app()
    app.run()
    select_backend(app, "lexical")
    app.sidebar.radio[0].set_value("Document Ingestion").run()
    overlap_input = [n for n in app.number_input if n.key == "chunk_overlap"][0]
    overlap_input.set_value(500).run()
    app.button(key="process_button").click().run()
    assert len(app.exception) == 0
    errors = " ".join(item.value for item in app.error)
    assert "overlap must be smaller than chunk_size" in errors


def test_empty_question_is_rejected_in_qa():
    app = make_app()
    app.run()
    select_backend(app, "lexical")
    app.sidebar.radio[0].set_value("Document Ingestion").run()
    app.button(key="process_button").click().run()
    app.sidebar.radio[0].set_value("Document Q&A").run()
    app.button(key="qa_ask").click().run()
    assert len(app.exception) == 0
    assert any("Type a question first" in item.value for item in app.warning)


def test_changing_embedding_backend_invalidates_indexes():
    app = make_app()
    app.run()
    select_backend(app, "lexical")
    app.sidebar.radio[0].set_value("Document Ingestion").run()
    app.button(key="process_button").click().run()
    assert len(app.exception) == 0

    # Switching to 'auto' resolves to ONNX on this machine, which differs
    # from the lexical indexes; the app must invalidate them.
    select_backend(app, "auto")
    app.sidebar.radio[0].set_value("Overview").run()
    assert len(app.exception) == 0
    warnings = " ".join(item.value for item in app.warning)
    assert "Process the documents again" in warnings
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Chunks"] == "0"
