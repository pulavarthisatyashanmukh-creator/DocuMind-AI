"""Render functions for each section of the DocuMind AI Streamlit app."""

import json
import time

import pandas as pd
import streamlit as st

from documind.chunking.base import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from documind.evaluation import (
    DEFAULT_DATASET_PATH,
    DatasetValidationError,
    load_eval_dataset,
    parse_dataset,
    resolve_dataset_evidence,
)
from documind.evaluation.runner import evaluate_documents
from documind.generation import (
    DEFAULT_MIN_SIMILARITY,
    ask_question,
)
from documind.pipeline import RAGPipeline, SUPPORTED_STRATEGIES
from documind.ui import cache, service, theme
from documind.ui.state import get_valid_recommendation, invalidate_indexes
from documind.vectorstore import faiss_is_available, resolve_store_backend

MODE_LABELS = {
    "accuracy_first": "Accuracy-first",
    "speed_first": "Speed-first",
    "balanced": "Balanced",
}
MODE_KEYS = {label: key for key, label in MODE_LABELS.items()}

ANSWER_MODE_LABELS = {
    "extractive": "Extractive (no model needed)",
    "generative": "Generative RAG (local Ollama, if available)",
}
ANSWER_MODE_KEYS = {label: key for key, label in ANSWER_MODE_LABELS.items()}


def reset_for_new_documents(documents, source: str, collection_label: str) -> None:
    """Clear old results when a new document collection is processed."""
    st.session_state.docs = documents
    st.session_state.doc_overview = service.document_overview(documents)
    st.session_state.doc_source = source
    st.session_state.doc_collection_label = collection_label
    st.session_state.evaluation = None
    st.session_state.chat_history = []
    st.session_state.invalidation_message = None


def _make_evaluation_state(
    report: dict, dataset_label: str, collection_label: str, documents
) -> dict:
    return {
        "report": report,
        "dataset_label": dataset_label,
        "collection_label": collection_label,
        "dataset_version": report.get("metadata", {}).get("dataset_version"),
        "collection_fingerprint": service.fingerprint_documents(documents),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def _help_italic(text: str) -> None:
    st.caption(text)


# ---------------------------------------------------------------------------
# Section 1: Overview
# ---------------------------------------------------------------------------

def render_overview(model, store_choice: str) -> None:
    st.markdown(
        theme.hero_html(
            theme.APP_NAME,
            theme.APP_SUBTITLE,
            "Phase 6 · retrieval, evaluation, recommendation, grounded answers",
        ),
        unsafe_allow_html=True,
    )
    pipeline = st.session_state.pipeline
    documents = st.session_state.docs
    resolved_store = resolve_store_backend(store_choice)

    if pipeline is not None:
        active_store = pipeline.get_index(pipeline.strategies[0]).store.backend_name
        total_chunks = sum(
            len(pipeline.get_index(name).chunks) for name in pipeline.strategies
        )
        status = f"Ready: indexes active for {', '.join(pipeline.strategies)}"
        config = st.session_state.pipeline_config or {}
        settings_text = (
            f"chunk_size={config.get('chunk_size')}, overlap={config.get('overlap')}"
        )
    else:
        active_store = resolved_store
        total_chunks = 0
        status = "Waiting for documents: no indexes yet"
        settings_text = "not processed"

    source_files = len({doc.source for doc in documents}) if documents else 0
    units = len(documents) if documents else 0
    columns = st.columns(4)
    columns[0].metric(
        "Documents", source_files, f"{units} loaded units" if documents else "none"
    )
    columns[1].metric(
        "Chunks",
        total_chunks,
        f"{len(pipeline.strategies)} strategies" if pipeline is not None else "not indexed",
    )
    columns[2].metric(
        "Embedding model",
        model.config.model_name,
        f"{model.dimension} dims · {model.backend}",
    )
    columns[3].metric("Vector store", active_store, "cosine similarity")

    left, right = st.columns([1.3, 1])
    with left:
        with st.container(border=True):
            st.markdown("**Project**")
            st.write(
                "DocuMind AI ingests PDF and TXT documents, splits them with "
                "fixed-size, recursive and semantic chunking, embeds chunks with "
                "a local CPU model, stores vectors in FAISS or NumPy, evaluates "
                "retrieval quality with labeled evidence, and recommends a "
                "chunking strategy from the measured results."
            )
            st.markdown(f"**Pipeline status:** {status}")
            st.caption(
                f"Chunk settings: {settings_text} · embedding backend: {model.name} · "
                f"store backend: {active_store}"
            )
    with right:
        with st.container(border=True):
            st.markdown("**Runtime state**")
            st.write(f"Embedding backend: `{model.backend}`")
            st.write(f"Model: `{model.config.model_name}` · {model.dimension} dimensions")
            st.write(
                "Embedding type: "
                + ("neural (ONNX Runtime, CPU)" if model.is_neural else "lexical fallback (not neural)")
            )
            st.write(f"Embedding identity: `{model.config.embedding_id}`")
            st.write(
                f"FAISS available: {'yes' if faiss_is_available() else 'no (NumPy fallback)'}"
            )
            st.caption(
                "Model initialization in this process: "
                f"{model.initialization_seconds:.2f}s (measured once, cached)"
            )

    if documents:
        st.markdown("### Loaded documents")
        overview = st.session_state.doc_overview or service.document_overview(documents)
        table = pd.DataFrame(
            [
                {
                    "File": row["file_name"],
                    "Type": row["file_type"],
                    "Pages": str(row["pages"]) if row["pages"] is not None else "n/a",
                    "Characters": row["characters"],
                }
                for row in overview
            ]
        )
        st.dataframe(table, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Section 2: Document Ingestion
# ---------------------------------------------------------------------------

def _process_documents(
    model,
    store_choice: str,
    source_kind: str,
    uploaded_files,
    chunk_size: int,
    overlap: int,
    strategies: list[str],
) -> None:
    size, overlap_value = service.validate_chunk_settings(int(chunk_size), int(overlap))
    if not strategies:
        raise ValueError("Select at least one chunking strategy.")
    if source_kind == "sample":
        documents = service.load_sample_documents()
        source = "sample"
        collection_label = (
            f"Built-in sample documents ({len({d.source for d in documents})} files)"
        )
    else:
        if not uploaded_files:
            raise service.UploadValidationError(
                "Upload at least one PDF or TXT file first."
            )
        documents = service.load_uploaded_documents(uploaded_files)
        source = "upload"
        collection_label = (
            f"Uploaded documents ({len({d.source for d in documents})} files)"
        )

    pipeline = RAGPipeline(embedding_model=model, store_backend=store_choice)
    progress = st.progress(0, text="Starting document processing...")
    started = time.perf_counter()
    for index, strategy in enumerate(strategies):
        progress.progress(
            int(index / len(strategies) * 100),
            text=f"Chunking, embedding and indexing with '{strategy}'...",
        )
        pipeline.index_documents(
            documents,
            strategy=strategy,
            chunk_size=size,
            overlap=overlap_value,
        )
    progress.progress(100, text="Processing complete.")
    total_seconds = time.perf_counter() - started

    first_index = pipeline.get_index(strategies[0])
    reset_for_new_documents(documents, source, collection_label)
    st.session_state.pipeline = pipeline
    st.session_state.pipeline_config = {
        "embedding_id": model.config.embedding_id,
        "embedding_backend": model.name,
        "store_backend": first_index.store.backend_name,
        "chunk_size": size,
        "overlap": overlap_value,
        "doc_fingerprint": service.fingerprint_documents(documents),
        "strategies": list(strategies),
        "collection_label": collection_label,
        "processed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    summary_lines = []
    for strategy in strategies:
        indexed = pipeline.get_index(strategy)
        stats = indexed.chunking_stats
        summary_lines.append(
            f"{strategy}: {stats.total_chunks} chunks, avg {stats.average_chunk_size:.1f} chars, "
            f"chunking {indexed.chunking_seconds:.3f}s, embedding {indexed.embedding_seconds:.3f}s"
        )
    summary = (
        f"Processed {len({d.source for d in documents})} file(s) / {len(documents)} "
        f"document unit(s) in {total_seconds:.2f}s. " + " | ".join(summary_lines)
    )
    st.session_state.processed_summary = summary


def render_ingestion(model, store_choice: str) -> None:
    st.subheader("Document Ingestion")
    st.caption(
        "Load the built-in sample documents or upload PDF and TXT files. "
        "Uploaded files stay in this session only. File content is never executed "
        "and never sent to an external service."
    )
    source_kind = st.radio(
        "Document source",
        ["Built-in sample documents", "Upload PDF or TXT files"],
        horizontal=True,
        key="ingest_source",
    )
    using_sample = source_kind == "Built-in sample documents"
    uploaded_files = None

    if using_sample:
        names = service.sample_file_names()
        st.write("Sample files: " + ", ".join(f"`{name}`" for name in names))
    else:
        uploaded = st.file_uploader(
            "Upload PDF or TXT files",
            type=["pdf", "txt"],
            accept_multiple_files=True,
            key="upload_files",
        )
        if uploaded:
            uploaded_files = [(item.name, item.getvalue()) for item in uploaded]
            try:
                preview_docs = service.load_uploaded_documents(uploaded_files)
                preview_rows = service.document_overview(preview_docs)
                table = pd.DataFrame(
                    [
                        {
                            "File": row["file_name"],
                            "Type": row["file_type"],
                            "Pages": str(row["pages"]) if row["pages"] is not None else "n/a",
                            "Characters": row["characters"],
                        }
                        for row in preview_rows
                    ]
                )
                st.dataframe(table, width="stretch", hide_index=True)
                for row in preview_rows:
                    with st.expander(f"Preview: {row['file_name']}"):
                        st.text(row["preview"])
            except service.UploadValidationError as exc:
                st.error(str(exc))
                uploaded_files = None
        else:
            st.info("Upload one or more PDF or TXT files (max 5 MB per file, 20 files).")

    st.markdown("**Chunk settings**")
    col1, col2 = st.columns(2)
    chunk_size = col1.number_input(
        "Chunk size (characters)",
        min_value=50,
        max_value=5000,
        value=DEFAULT_CHUNK_SIZE,
        step=50,
        key="chunk_size",
    )
    overlap = col2.number_input(
        "Chunk overlap (characters)",
        min_value=0,
        max_value=4999,
        value=DEFAULT_OVERLAP,
        step=10,
        key="chunk_overlap",
    )
    process_all = st.checkbox(
        "Process all three strategies (fixed-size, recursive, semantic)",
        value=True,
        key="process_all",
    )
    if process_all:
        strategies = list(SUPPORTED_STRATEGIES)
    else:
        strategies = st.multiselect(
            "Chunking strategies",
            list(SUPPORTED_STRATEGIES),
            default=["recursive"],
            key="strategies_pick",
        )

    if st.button("Process Documents", type="primary", key="process_button"):
        try:
            with st.spinner("Processing documents..."):
                _process_documents(
                    model, store_choice, "sample" if using_sample else "upload",
                    uploaded_files, int(chunk_size), int(overlap), strategies,
                )
        except (ValueError, service.UploadValidationError) as exc:
            st.error(str(exc))

    pipeline = st.session_state.pipeline
    if pipeline is not None:
        config = st.session_state.pipeline_config or {}
        st.success(
            f"Current collection: {st.session_state.doc_collection_label} · "
            f"settings chunk_size={config.get('chunk_size')}, overlap={config.get('overlap')} · "
            f"indexed strategies: {', '.join(pipeline.strategies)}"
        )
        rows = []
        for strategy in pipeline.strategies:
            indexed = pipeline.get_index(strategy)
            stats = indexed.chunking_stats
            rows.append(
                {
                    "Strategy": strategy,
                    "Chunks": stats.total_chunks if stats else len(indexed.chunks),
                    "Avg size": round(stats.average_chunk_size, 1) if stats else None,
                    "Min size": stats.min_chunk_size if stats else None,
                    "Max size": stats.max_chunk_size if stats else None,
                    "Chunking (s)": round(indexed.chunking_seconds, 4),
                    "Embedding (s)": round(indexed.embedding_seconds, 4),
                    "Index build (s)": round(indexed.index_build_seconds, 4),
                    "Store": indexed.store.backend_name,
                }
            )
        st.dataframe(pd.DataFrame(rows).set_index("Strategy"), width="stretch")
        if st.session_state.processed_summary:
            st.caption(st.session_state.processed_summary)


# ---------------------------------------------------------------------------
# Section 3: Chunk Explorer
# ---------------------------------------------------------------------------

def render_chunk_explorer() -> None:
    st.subheader("Chunk Explorer")
    pipeline = st.session_state.pipeline
    if pipeline is None:
        st.info("No indexes yet. Process documents in Document Ingestion first.")
        return

    sources = sorted(
        {
            chunk.source
            for strategy in pipeline.strategies
            for chunk in pipeline.get_index(strategy).chunks
        }
    )
    col1, col2 = st.columns(2)
    strategy = col1.selectbox(
        "Chunking strategy", pipeline.strategies, key="explorer_strategy"
    )
    document_filter = col2.selectbox(
        "Document filter", ["All documents"] + sources, key="explorer_doc"
    )
    indexed = pipeline.get_index(strategy)
    all_chunks = indexed.chunks
    chunks = [
        chunk
        for chunk in all_chunks
        if document_filter == "All documents" or chunk.source == document_filter
    ]
    stats = indexed.chunking_stats
    if stats is not None:
        average_size = stats.average_chunk_size
        min_size = stats.min_chunk_size
        max_size = stats.max_chunk_size
        chunking_time = stats.processing_time_seconds
    else:
        sizes = [len(chunk.text) for chunk in chunks] or [0]
        average_size = sum(sizes) / len(sizes)
        min_size = min(sizes)
        max_size = max(sizes)
        chunking_time = None

    columns = st.columns(5)
    columns[0].metric("Total chunks", len(chunks), f"{len(all_chunks)} in strategy")
    columns[1].metric("Average size", round(average_size, 1))
    columns[2].metric("Minimum size", min_size)
    columns[3].metric("Maximum size", max_size)
    columns[4].metric(
        "Chunking time",
        f"{chunking_time:.4f}s" if chunking_time is not None else "n/a",
    )
    st.caption(
        f"Strategy label: {indexed.strategy_label} · embedding backend: "
        f"{pipeline.embedding_model.name} · store backend: {indexed.store.backend_name}"
    )
    if not chunks:
        st.info("No chunks match this filter.")
        return

    table = pd.DataFrame(
        [
            {
                "Chunk ID": chunk.chunk_id,
                "Source": chunk.source,
                "Page": str(chunk.page_number) if chunk.page_number is not None else "n/a",
                "Start": chunk.start_char,
                "End": chunk.end_char,
                "Characters": len(chunk.text),
            }
            for chunk in chunks
        ]
    )
    st.dataframe(table, width="stretch", hide_index=True)

    limit = 100
    if len(chunks) > limit:
        st.caption(f"Showing the first {limit} of {len(chunks)} chunks.")
    for chunk in chunks[:limit]:
        page_text = f"page {chunk.page_number}" if chunk.page_number is not None else "no page"
        with st.expander(
            f"{chunk.chunk_id} · {chunk.source} · {page_text} · "
            f"chars {chunk.start_char}:{chunk.end_char}"
        ):
            st.text(chunk.text)


# ---------------------------------------------------------------------------
# Section 4: Evaluation Dashboard
# ---------------------------------------------------------------------------

def _render_evaluation_results(evaluation: dict) -> None:
    report = evaluation["report"]
    metadata = report.get("metadata", {})
    st.markdown(
        f"### Evaluation results · {evaluation['collection_label']}"
    )
    st.caption(
        f"Dataset: {evaluation['dataset_label']} · Embedding: "
        f"{metadata.get('embedding_backend')} · Store: "
        f"{metadata.get('vector_store_backend')} · chunk_size="
        f"{metadata.get('chunk_size')}, overlap={metadata.get('overlap')}"
    )
    rows = []
    for strategy, data in report.get("strategies", {}).items():
        metrics = data.get("metrics", {})
        performance = data.get("performance", {})
        storage = performance.get("index_storage_bytes")
        rows.append(
            {
                "Strategy": strategy,
                "Hit@1": metrics.get("hit_rate@1"),
                "Hit@3": metrics.get("hit_rate@3"),
                "Hit@5": metrics.get("hit_rate@5"),
                "MRR": metrics.get("mrr"),
                "Precision@5": metrics.get("precision@5"),
                "Recall@5": metrics.get("recall@5"),
                "Chunks": performance.get("chunk_count"),
                "Avg chunk size": performance.get("average_chunk_size"),
                "Chunking (s)": performance.get("chunking_seconds"),
                "Embedding (s)": performance.get("embedding_seconds"),
                "Median latency (ms)": performance.get("median_retrieval_latency_ms"),
                "Index (KB)": round(storage / 1024.0, 1) if storage is not None else None,
            }
        )
    if rows:
        table = pd.DataFrame(rows).set_index("Strategy")
        st.dataframe(table.round(4), width="stretch")
        quality_columns = ["Hit@1", "Hit@3", "Hit@5", "MRR", "Precision@5", "Recall@5"]
        st.markdown("**Retrieval quality by strategy**")
        chart_data = table[quality_columns].astype(float)
        st.bar_chart(chart_data)
        st.markdown("**Median retrieval latency (ms)**")
        latency = table[["Median latency (ms)"]].astype(float)
        st.bar_chart(latency)

    unanswerable_notes = []
    for strategy, data in report.get("strategies", {}).items():
        unanswerable = data.get("unanswerable", {})
        average_top = unanswerable.get("average_top_score")
        if average_top is not None:
            unanswerable_notes.append(f"{strategy}: avg top score {average_top:.3f}")
    if unanswerable_notes:
        st.caption(
            "Unanswerable questions (diagnostic only, not in metrics): "
            + " · ".join(unanswerable_notes)
        )
    st.caption(
        "Average similarity is a diagnostic value and not retrieval accuracy. "
        "Hit Rate@K and Recall@K use distinct evidence passages."
    )

    downloads = service.report_download_bytes(report)
    download_columns = st.columns(2)
    download_columns[0].download_button(
        "Download JSON report",
        data=downloads["json"],
        file_name="evaluation_report.json",
        mime="application/json",
        key="download_eval_json",
    )
    download_columns[1].download_button(
        "Download CSV comparison",
        data=downloads["csv"],
        file_name="metrics_comparison.csv",
        mime="text/csv",
        key="download_eval_csv",
    )


def render_evaluation(model, store_choice: str) -> None:
    st.subheader("Evaluation Dashboard")
    st.caption(
        "Sample evaluation uses the built-in labeled questions on the sample "
        "documents. Uploaded documents need valid evidence-labeled questions "
        "before retrieval accuracy is calculated. Accuracy is never guessed."
    )
    resolved_store = resolve_store_backend(store_choice)

    with st.container(border=True):
        st.markdown("**Built-in sample evaluation**")
        st.caption(
            "Dataset: sample labeled questions v1.0 (30 answerable, 5 unanswerable) · "
            "documents: built-in sample files · all three strategies · "
            f"chunk_size={DEFAULT_CHUNK_SIZE}, overlap={DEFAULT_OVERLAP} · "
            f"{model.name} · store {resolved_store}"
        )
        if st.button("Run sample evaluation", key="run_sample_eval"):
            with st.spinner(
                "Running sample evaluation on CPU. This can take about 10-30 seconds."
            ):
                try:
                    sample_docs = service.load_sample_documents()
                    dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
                    result = evaluate_documents(
                        sample_docs,
                        dataset,
                        model,
                        chunk_size=DEFAULT_CHUNK_SIZE,
                        overlap=DEFAULT_OVERLAP,
                        query_runs=2,
                        store_backend=store_choice,
                        collection_label="Built-in sample documents",
                    )
                    st.session_state.evaluation = _make_evaluation_state(
                        result["report"],
                        "Sample labeled dataset v1.0",
                        "Built-in sample documents",
                        sample_docs,
                    )
                    st.success(
                        "Sample evaluation finished. The metrics come from the "
                        "built-in labeled evidence passages."
                    )
                except Exception as exc:  # show a clear message in the UI
                    st.error(f"Sample evaluation failed: {exc}")

    pipeline = st.session_state.pipeline
    documents = st.session_state.docs
    if st.session_state.doc_source == "upload" and pipeline is not None:
        st.markdown("### Uploaded document statistics")
        st.caption(
            "These are collection statistics only. They are not retrieval accuracy."
        )
        stat_rows = []
        for strategy in pipeline.strategies:
            indexed = pipeline.get_index(strategy)
            stats = indexed.chunking_stats
            stat_rows.append(
                {
                    "Strategy": strategy,
                    "Chunks": stats.total_chunks if stats else len(indexed.chunks),
                    "Avg size": round(stats.average_chunk_size, 1) if stats else None,
                    "Chunking (s)": round(indexed.chunking_seconds, 4),
                    "Embedding (s)": round(indexed.embedding_seconds, 4),
                }
            )
        st.dataframe(pd.DataFrame(stat_rows).set_index("Strategy"), width="stretch")

        st.markdown("### Custom labeled evaluation for uploaded documents")
        st.caption(
            "Upload a JSON file with evidence-labeled questions (same format as "
            "data/eval/eval_questions.json). Without valid labels, no accuracy "
            "score or accuracy-based recommendation is calculated."
        )
        eval_file = st.file_uploader(
            "Labeled evaluation questions (JSON)",
            type=["json"],
            key="custom_eval_json",
        )
        if eval_file is not None:
            try:
                raw = json.loads(eval_file.getvalue().decode("utf-8"))
                dataset = parse_dataset(raw)
                resolved = resolve_dataset_evidence(dataset, documents)
                st.success(
                    f"Valid labels: {dataset.answerable_count} answerable and "
                    f"{dataset.unanswerable_count} unanswerable questions "
                    f"(dataset version {dataset.version})."
                )
                missing = [
                    strategy
                    for strategy in SUPPORTED_STRATEGIES
                    if strategy not in pipeline.strategies
                ]
                if missing:
                    st.warning(
                        "Process all three strategies (fixed, recursive, semantic) "
                        "before running a custom evaluation. Missing: "
                        + ", ".join(missing)
                    )
                elif st.button(
                    "Run evaluation on uploaded documents", key="run_custom_eval"
                ):
                    with st.spinner("Evaluating uploaded documents on CPU..."):
                        try:
                            result = evaluate_documents(
                                documents,
                                dataset,
                                pipeline.embedding_model,
                                pipeline=pipeline,
                                query_runs=1,
                                resolved_evidence=resolved,
                                collection_label="Uploaded documents",
                            )
                            st.session_state.evaluation = _make_evaluation_state(
                                result["report"],
                                f"Custom labeled dataset '{eval_file.name}' "
                                f"v{dataset.version}",
                                f"Uploaded documents ({len({d.source for d in documents})} files)",
                                documents,
                            )
                            st.success("Custom evaluation finished.")
                        except Exception as exc:
                            st.error(f"Custom evaluation failed: {exc}")
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                st.error(f"The labels file is not valid JSON: {exc}")
            except (DatasetValidationError, ValueError) as exc:
                st.error(f"The labels are not valid for these documents: {exc}")

    if st.session_state.evaluation is not None:
        st.divider()
        _render_evaluation_results(st.session_state.evaluation)
    elif st.session_state.doc_source != "upload":
        st.info(
            "Run the sample evaluation above, or process documents in Document "
            "Ingestion first."
        )


# ---------------------------------------------------------------------------
# Section 5: Intelligent Recommendation
# ---------------------------------------------------------------------------

def render_recommendation() -> None:
    st.subheader("Intelligent Recommendation")
    evaluation = st.session_state.evaluation
    if not evaluation:
        st.info(
            "No evaluation results yet. Run an evaluation in the Evaluation "
            "Dashboard first. The recommendation uses measured results only."
        )
        return

    report = evaluation["report"]
    recommendations = report.get("recommendations", {})
    mode_label = st.radio(
        "Recommendation mode",
        list(MODE_LABELS.values()),
        horizontal=True,
        key="rec_mode",
    )
    mode = MODE_KEYS[mode_label]
    rec = recommendations.get(mode)
    if not rec:
        st.warning("This evaluation report has no recommendation for this mode.")
        return

    columns = st.columns(3)
    columns[0].metric(
        "Recommended strategy",
        rec["recommended_strategy"],
        f"score {rec['scores'][rec['recommended_strategy']]:.4f}",
    )
    columns[1].metric("Mode", mode_label)
    columns[2].metric("Tie", "yes" if rec.get("tie") else "no")
    st.caption(
        f"Evaluation dataset: {evaluation['dataset_label']} · collection: "
        f"{evaluation['collection_label']} · created: {evaluation.get('created_at', 'n/a')}"
    )

    ranking_rows = [
        {
            "Rank": position,
            "Strategy": strategy,
            "Score": round(rec["scores"][strategy], 6),
        }
        for position, strategy in enumerate(rec["ranking"], start=1)
    ]
    st.markdown("**Strategy ranking**")
    st.dataframe(
        pd.DataFrame(ranking_rows).set_index("Rank"), width="stretch"
    )

    raw = report.get("recommendation_input", {})
    normalized = rec.get("normalized_metrics", {})
    weights_used = rec.get("weights_used", {})
    st.markdown("**Normalized metrics used (0-1, higher is better)**")
    normalized_rows = []
    for metric, weight in weights_used.items():
        row = {"Metric": metric, "Weight": round(weight, 4)}
        for strategy in rec["ranking"]:
            row[strategy] = normalized.get(strategy, {}).get(metric)
        normalized_rows.append(row)
    normalized_table = pd.DataFrame(normalized_rows).set_index("Metric")
    st.dataframe(normalized_table.round(4), width="stretch")

    st.markdown("**Measured values**")
    raw_table = pd.DataFrame(
        {strategy: raw.get(strategy, {}) for strategy in rec["ranking"]}
    )
    st.dataframe(raw_table, width="stretch")

    st.markdown("**Reasons**")
    for reason in rec.get("reasons", []):
        st.markdown(f"- {reason}")
    st.markdown("**Limitations**")
    for limitation in rec.get("limitations", []):
        st.markdown(f"- {limitation}")
    st.caption(
        "This recommendation applies to the tested document collection and the "
        "documented weights and normalization only. It is not a claim that the "
        "strategy is best or fastest for every collection."
    )


# ---------------------------------------------------------------------------
# Section 6: Document Question Answering
# ---------------------------------------------------------------------------

def _render_passages(passages: list[dict]) -> None:
    st.markdown("**Retrieved passages**")
    for passage in passages:
        page_text = (
            f"page {passage['page_number']}"
            if passage.get("page_number") is not None
            else "no page"
        )
        with st.expander(
            f"#{passage['rank']} · score {passage['score']:.4f} · "
            f"{passage['citation']} · {passage['chunk_id']}"
        ):
            st.caption(
                f"{passage['source']} · {page_text} · chars "
                f"{passage['start_char']}:{passage['end_char']} · "
                f"similarity {passage['score']:.4f}"
            )
            st.text(passage["text"])


def _render_answer_entry(entry: dict) -> None:
    result = entry["result"]
    answer = result["answer"]
    st.markdown(f"**Question:** {entry['question']}")
    st.caption(
        f"Strategy: {entry['strategy']} · requested mode: {entry['answer_mode']} · "
        f"answer mode used: {answer['mode']} · time: {entry.get('timestamp', '')}"
    )
    if answer.get("insufficient"):
        st.warning(answer["answer_text"])
    else:
        if answer["mode"] == "generative":
            st.caption(
                f"Generative RAG response · model: {answer.get('model')} · "
                f"generation {answer.get('generation_seconds')}s"
            )
        elif answer["mode"] == "extractive_fallback":
            st.caption("Extractive fallback response (not LLM-generated)")
        else:
            st.caption("Extractive response (selected document sentences, not LLM-generated)")
        st.markdown(answer["answer_text"])
        if answer.get("message"):
            st.caption(answer["message"])
    if answer.get("sources"):
        st.markdown("**Sources**")
        for source in answer["sources"]:
            score_text = (
                f" · similarity {source['similarity']:.4f}"
                if source.get("similarity") is not None
                else ""
            )
            page_text = (
                f" · page {source['page_number']}"
                if source.get("page_number") is not None
                else ""
            )
            st.markdown(
                f"[{source['index']}] {source['citation']}{page_text} · "
                f"`{source['chunk_id']}`{score_text}"
            )
    passage_count = len(result.get("passages", []))
    st.caption(
        f"Response time: {result['total_seconds']:.3f}s · retrieval: "
        f"{result['retrieval_seconds'] * 1000:.1f} ms · top-k: {result['top_k']} · "
        f"{passage_count} passages · embedding backend: {result['embedding_backend']} · "
        f"vector store: {result['vector_store_backend']}"
    )
    if result.get("passages"):
        _render_passages(result["passages"])


def render_qa(model, store_choice: str) -> None:
    st.subheader("Document Question Answering")
    pipeline = st.session_state.pipeline
    if pipeline is None:
        st.info("Process documents in Document Ingestion before asking questions.")
        return
    st.caption(
        "Answers use the existing indexes. Indexes are not rebuilt per question. "
        "Retrieved passages and similarity scores are always shown so you can check "
        "the evidence."
    )

    recommended = get_valid_recommendation(st.session_state)
    options: list[str] = []
    label_to_strategy: dict[str, str] = {}
    if recommended:
        label = f"Recommended strategy: {recommended} (balanced mode)"
        options.append(label)
        label_to_strategy[label] = recommended
    for strategy in pipeline.strategies:
        label = f"Index: {strategy}"
        options.append(label)
        label_to_strategy[label] = strategy

    col1, col2 = st.columns(2)
    strategy_label = col1.selectbox("Chunking strategy", options, key="qa_strategy")
    top_k = col1.slider("Top-k retrieval", 1, 10, 5, key="qa_topk")
    answer_mode_label = col2.radio(
        "Answer mode", list(ANSWER_MODE_LABELS.values()), key="qa_answer_mode"
    )
    answer_mode = ANSWER_MODE_KEYS[answer_mode_label]
    if recommended is None:
        col2.caption(
            "No valid evaluation for the current documents yet. Run an evaluation "
            "in the Evaluation Dashboard to enable the recommended-strategy option."
        )

    min_similarity = DEFAULT_MIN_SIMILARITY
    with st.expander("Evidence settings (heuristic threshold)"):
        min_similarity = st.slider(
            "Minimum similarity score for sufficient evidence",
            min_value=0.0,
            max_value=0.8,
            value=float(DEFAULT_MIN_SIMILARITY),
            step=0.05,
            key="qa_min_similarity",
        )
        st.caption(
            "This threshold is a heuristic, not a calibrated probability. A high "
            "cosine similarity score does not prove that a document answers the "
            "question. Extractive mode also needs a shared term between the "
            "question and a retrieved sentence."
        )

    if answer_mode == "generative":
        status = cache.get_ollama_status_cached()
        if status.get("available"):
            models_text = ", ".join(status.get("models") or []) or "none"
            st.caption(
                f"Local Ollama is available at {status.get('base_url')} "
                f"(models: {models_text}). No model is downloaded automatically. "
                "A lightweight preferred model is used when installed; otherwise "
                "the first local model is used."
            )
        else:
            st.caption(
                f"Local Ollama is not available ({status.get('error')}). "
                "Generative mode falls back to extractive mode. No download is "
                "attempted."
            )

    question = st.text_input(
        "Ask a question about the processed documents",
        key="qa_question",
        placeholder="For example: What is retrieval augmented generation?",
    )
    ask_column, clear_column = st.columns([1, 4])
    if ask_column.button("Ask", type="primary", key="qa_ask"):
        if not question.strip():
            st.warning("Type a question first.")
        else:
            strategy = label_to_strategy[strategy_label]
            with st.spinner("Retrieving evidence and building an answer..."):
                try:
                    client = (
                        cache.get_ollama_client()
                        if answer_mode == "generative"
                        else None
                    )
                    result = ask_question(
                        pipeline,
                        question,
                        strategy,
                        top_k=int(top_k),
                        answer_mode=answer_mode,
                        ollama_client=client,
                        min_similarity=float(min_similarity),
                    )
                    st.session_state.chat_history.append(
                        {
                            "question": result.question,
                            "strategy": strategy,
                            "answer_mode": answer_mode,
                            "result": result.to_dict(),
                            "timestamp": time.strftime("%H:%M:%S"),
                        }
                    )
                except (ValueError, KeyError, RuntimeError) as exc:
                    st.error(str(exc))
    if clear_column.button("Clear chat history", key="qa_clear"):
        st.session_state.chat_history = []
        st.info("Chat history cleared.")

    history = st.session_state.chat_history
    if not history:
        st.info("No questions yet. Ask a question about the processed documents.")
        return
    st.markdown("### Conversation")
    for entry in reversed(history):
        with st.container(border=True):
            _render_answer_entry(entry)

    del model, store_choice  # passed for interface consistency


__all__ = [
    "invalidate_indexes",
    "render_chunk_explorer",
    "render_evaluation",
    "render_ingestion",
    "render_overview",
    "render_qa",
    "render_recommendation",
    "reset_for_new_documents",
]
