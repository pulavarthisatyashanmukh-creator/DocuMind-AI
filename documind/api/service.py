"""Session and service layer for the DocuMind AI FastAPI interface.

Each browser session has its own state: pending uploads, loaded documents,
indexes, evaluation results and chat history. Heavy existing modules are
reused (pipeline, evaluation runner, Q&A, upload validation, report building).
No file is written into the project folder for uploads or indexes.
"""

import math
import platform
import secrets
import threading
import time
from dataclasses import dataclass, field

from documind.agent import (
    AGENT_MODES,
    AGENT_MODE_LABELS,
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
    get_tool as agent_get_tool,
    list_tools as agent_list_tools,
    run_agent,
)
from documind.chunking.base import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from documind.embeddings.embedder import get_embedding_model
from documind.evaluation.dataset import (
    DEFAULT_DATASET_PATH,
    DatasetValidationError,
    load_eval_dataset,
    parse_dataset,
    resolve_dataset_evidence,
)
from documind.evaluation.runner import evaluate_documents
from documind.generation.extractive import (
    DEFAULT_MIN_SIMILARITY,
    validate_min_similarity,
)
from documind.generation.ollama_client import OllamaClient
from documind.generation.qa import ANSWER_MODES, ask_question
from documind.pipeline import RAGPipeline, SUPPORTED_STRATEGIES
from documind.retrieval import (
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RETRIEVAL_METHOD,
    validate_mmr_lambda,
    validate_retrieval_method,
)
from documind.ui.service import (
    UploadValidationError,
    check_pipeline_freshness,
    document_overview,
    fingerprint_documents,
    load_sample_documents,
    load_uploaded_documents,
    ollama_status,
    report_download_bytes,
    sample_file_names,
    validate_chunk_settings,
)
from documind.ui.state import (
    DEFAULT_STATE,
    get_valid_recommendation,
    invalidate_indexes,
)
from documind.vectorstore import faiss_is_available, resolve_store_backend

SESSION_COOKIE = "documind_session"
MAX_SESSIONS = 32
EMBEDDING_BACKENDS = ("auto", "sentence_transformers", "onnx", "lexical")
STORE_BACKENDS = ("auto", "faiss", "numpy")
RECOMMENDATION_MODES = ("accuracy_first", "speed_first", "balanced")
MODE_LABELS = {
    "accuracy_first": "Accuracy-first",
    "speed_first": "Speed-first",
    "balanced": "Balanced",
}
STRATEGY_LABELS = {
    "fixed": "Fixed-size",
    "recursive": "Recursive",
    "semantic": "Semantic",
}
MAX_TOP_K = 10
OLLAMA_CACHE_SECONDS = 15.0
AGENT_LLM_TIMEOUT = 15.0
MAX_AGENT_SOURCE_LENGTH = 200


class ApiError(Exception):
    """Error with an HTTP status code and a readable message."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class SessionState:
    """State for one browser session."""

    sid: str
    lock: threading.RLock = field(default_factory=threading.RLock)
    processing: bool = False
    backend: str = "auto"
    store_backend: str = "auto"
    pending_docs: list | None = None
    pending_overview: list = field(default_factory=list)
    pending_filenames: list = field(default_factory=list)
    last_activity: float = field(default_factory=time.time)
    data: dict = field(default_factory=lambda: {
        key: (list(value) if isinstance(value, list) else value)
        for key, value in DEFAULT_STATE.items()
    })


_SESSIONS: dict[str, SessionState] = {}
_SESSIONS_LOCK = threading.Lock()
_OLLAMA_CACHE: dict = {"status": None, "time": 0.0}
_OLLAMA_CACHE_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------

def _new_session_state() -> SessionState:
    return SessionState(sid=secrets.token_urlsafe(24))


def get_or_create_session(sid: str | None) -> tuple[SessionState, bool]:
    """Return (session, created). Creates a new session for unknown ids."""
    now = time.time()
    with _SESSIONS_LOCK:
        if sid and sid in _SESSIONS:
            session = _SESSIONS[sid]
            session.last_activity = now
            return session, False
        if len(_SESSIONS) >= MAX_SESSIONS:
            oldest = sorted(
                _SESSIONS.values(), key=lambda item: item.last_activity
            )[: max(1, len(_SESSIONS) - MAX_SESSIONS + 1)]
            for item in oldest:
                _SESSIONS.pop(item.sid, None)
        session = _new_session_state()
        _SESSIONS[session.sid] = session
        return session, True


def get_session_by_id(sid: str) -> SessionState | None:
    with _SESSIONS_LOCK:
        return _SESSIONS.get(sid)


def clear_sessions() -> None:
    """Remove all sessions (used in tests)."""
    with _SESSIONS_LOCK:
        _SESSIONS.clear()


def clear_ollama_cache() -> None:
    with _OLLAMA_CACHE_LOCK:
        _OLLAMA_CACHE["status"] = None
        _OLLAMA_CACHE["time"] = 0.0


def get_ollama_status_cached(ttl: float = OLLAMA_CACHE_SECONDS) -> dict:
    now = time.monotonic()
    with _OLLAMA_CACHE_LOCK:
        cached = _OLLAMA_CACHE["status"]
        if cached is not None and now - _OLLAMA_CACHE["time"] < ttl:
            return dict(cached)
    status = ollama_status()
    with _OLLAMA_CACHE_LOCK:
        _OLLAMA_CACHE["status"] = status
        _OLLAMA_CACHE["time"] = time.monotonic()
    return dict(status)


# ---------------------------------------------------------------------------
# Validation and small helpers
# ---------------------------------------------------------------------------

def _resolve_model(backend: str):
    try:
        return get_embedding_model(backend=backend)
    except (RuntimeError, ValueError) as exc:
        raise ApiError(str(exc), 400) from exc


def _resolve_store(store_backend: str) -> str:
    try:
        resolved = resolve_store_backend(store_backend)
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    if resolved == "faiss" and not faiss_is_available():
        raise ApiError(
            "FAISS is not available on this machine. Use the NumPy store instead.",
            400,
        )
    return resolved


def _model_runtime(model) -> dict:
    return {
        "backend": model.backend,
        "name": model.name,
        "model_name": model.config.model_name,
        "dimension": model.dimension,
        "is_neural": model.is_neural,
        "embedding_id": model.config.embedding_id,
        "initialization_seconds": round(model.initialization_seconds, 4),
        "batch_size": model.batch_size,
    }


def _strategy_rows(pipeline: RAGPipeline) -> list[dict]:
    rows: list[dict] = []
    for strategy in pipeline.strategies:
        indexed = pipeline.get_index(strategy)
        stats = indexed.chunking_stats
        chunks = indexed.chunks
        if stats is not None:
            total = stats.total_chunks
            average = stats.average_chunk_size
            minimum = stats.min_chunk_size
            maximum = stats.max_chunk_size
        else:
            sizes = [len(chunk.text) for chunk in chunks]
            total = len(chunks)
            average = sum(sizes) / len(sizes) if sizes else 0.0
            minimum = min(sizes) if sizes else 0
            maximum = max(sizes) if sizes else 0
        rows.append(
            {
                "strategy": strategy,
                "strategy_label": indexed.strategy_label,
                "total_chunks": total,
                "average_chunk_size": round(float(average), 1),
                "min_chunk_size": minimum,
                "max_chunk_size": maximum,
                "chunking_seconds": round(indexed.chunking_seconds, 4),
                "embedding_seconds": round(indexed.embedding_seconds, 4),
                "index_build_seconds": round(indexed.index_build_seconds, 4),
                "store_backend": indexed.store.backend_name,
            }
        )
    return rows


def _acquire_processing(session: SessionState) -> None:
    with session.lock:
        if session.processing:
            raise ApiError(
                "Another task is already running in this session. Wait for it "
                "to finish.",
                409,
            )
        session.processing = True


def _release_processing(session: SessionState) -> None:
    with session.lock:
        session.processing = False


def _require_pipeline_locked(session: SessionState):
    """Return the pipeline. Call while holding session.lock."""
    data = session.data
    pipeline = data["pipeline"]
    if pipeline is None:
        raise ApiError(
            "No indexes yet. Process documents in Document Ingestion first.",
            409,
        )
    model = _resolve_model(session.backend)
    store = _resolve_store(session.store_backend)
    freshness = check_pipeline_freshness(
        data["pipeline_config"],
        data["docs"],
        model.config.embedding_id,
        store,
    )
    if not freshness.fresh:
        invalidate_indexes(data, freshness.reason)
        raise ApiError(freshness.reason, 409)
    return pipeline


def _require_pipeline(session: SessionState):
    with session.lock:
        return _require_pipeline_locked(session)


def _to_int(value, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ApiError(f"{name} must be an integer.", 400)
    if value < minimum or value > maximum:
        raise ApiError(f"{name} must be between {minimum} and {maximum}.", 400)
    return value


def _retrieval_settings(request) -> tuple[str, float]:
    """Read and validate retrieval_method and mmr_lambda from a request."""
    raw_method = getattr(request, "retrieval_method", DEFAULT_RETRIEVAL_METHOD)
    raw_lambda = getattr(request, "mmr_lambda", DEFAULT_MMR_LAMBDA)
    try:
        method = validate_retrieval_method(raw_method)
        lambda_value = validate_mmr_lambda(raw_lambda)
    except (TypeError, ValueError) as exc:
        raise ApiError(str(exc), 400) from exc
    return method, lambda_value


# ---------------------------------------------------------------------------
# Health, sample documents, settings, overview
# ---------------------------------------------------------------------------

def health_payload() -> dict:
    return {
        "status": "ok",
        "app": "DocuMind AI",
        "phase": "Phase 8 - FastAPI interface + Week 3 single agent",
        "faiss_available": faiss_is_available(),
        "python": platform.python_version(),
    }


def sample_documents_payload() -> dict:
    docs = load_sample_documents()
    rows = document_overview(docs)
    return {
        "files": rows,
        "file_names": sample_file_names(),
        "count": len(rows),
        "units": len(docs),
        "default_chunk_size": DEFAULT_CHUNK_SIZE,
        "default_overlap": DEFAULT_OVERLAP,
        "strategies": [
            {"key": name, "label": STRATEGY_LABELS[name]}
            for name in SUPPORTED_STRATEGIES
        ],
    }


def sample_dataset_info() -> dict:
    dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
    return {
        "version": dataset.version,
        "description": dataset.description,
        "answerable_count": dataset.answerable_count,
        "unanswerable_count": dataset.unanswerable_count,
        "category_counts": dataset.category_counts(),
        "question_type_counts": dataset.question_type_counts(),
        "documents": list(dataset.documents),
        "default_chunk_size": DEFAULT_CHUNK_SIZE,
        "default_overlap": DEFAULT_OVERLAP,
        "strategies": list(SUPPORTED_STRATEGIES),
    }


def get_settings(session: SessionState) -> dict:
    model = _resolve_model(session.backend)
    resolved_store = _resolve_store(session.store_backend)
    return {
        "backend": session.backend,
        "store_backend": session.store_backend,
        "resolved_store_backend": resolved_store,
        "embedding": _model_runtime(model),
        "faiss_available": faiss_is_available(),
        "embedding_backends": list(EMBEDDING_BACKENDS),
        "store_backends": list(STORE_BACKENDS),
        "invalidation_message": session.data.get("invalidation_message"),
    }


def update_settings(
    session: SessionState,
    backend: str | None = None,
    store_backend: str | None = None,
) -> dict:
    new_backend = session.backend if backend is None else str(backend).lower().strip()
    new_store = (
        session.store_backend
        if store_backend is None
        else str(store_backend).lower().strip()
    )
    if new_backend not in EMBEDDING_BACKENDS:
        raise ApiError(
            f"Unknown embedding backend '{new_backend}'. Use one of: "
            + ", ".join(EMBEDDING_BACKENDS),
            400,
        )
    if new_store not in STORE_BACKENDS:
        raise ApiError(
            f"Unknown vector store backend '{new_store}'. Use one of: "
            + ", ".join(STORE_BACKENDS),
            400,
        )
    new_model = _resolve_model(new_backend)
    new_resolved_store = _resolve_store(new_store)
    with session.lock:
        data = session.data
        config = data.get("pipeline_config") or {}
        evaluation = data.get("evaluation") or {}
        report_meta = (evaluation.get("report") or {}).get("metadata") or {}
        old_embedding_id = config.get("embedding_id") or report_meta.get("embedding_id")
        old_store = config.get("store_backend") or report_meta.get(
            "vector_store_backend"
        )
        reason = ""
        if old_embedding_id and old_embedding_id != new_model.config.embedding_id:
            reason = (
                "The embedding configuration changed. Process the documents "
                "again to build new indexes with the current embedding model."
            )
        elif old_store and old_store != new_resolved_store:
            reason = (
                "The vector store backend changed. Process the documents again."
            )
        changed = new_backend != session.backend or new_store != session.store_backend
        session.backend = new_backend
        session.store_backend = new_store
        invalidated = bool(reason) and (
            data.get("pipeline") is not None or data.get("evaluation") is not None
        )
        if invalidated:
            invalidate_indexes(data, reason)
    payload = get_settings(session)
    payload["changed"] = changed
    payload["invalidated"] = invalidated
    return payload


def _evaluation_summary(data: dict) -> dict | None:
    evaluation = data.get("evaluation")
    if not evaluation:
        return None
    docs = data.get("docs")
    matches = bool(docs) and (
        evaluation.get("collection_fingerprint") == fingerprint_documents(docs)
    )
    return {
        "dataset_label": evaluation.get("dataset_label"),
        "collection_label": evaluation.get("collection_label"),
        "dataset_version": evaluation.get("dataset_version"),
        "dataset_kind": evaluation.get("dataset_kind"),
        "created_at": evaluation.get("created_at"),
        "matches_current_documents": matches,
        "recommended_strategy": get_valid_recommendation(data),
    }


def build_overview(session: SessionState) -> dict:
    with session.lock:
        data = session.data
        docs = data["docs"]
        pipeline = data["pipeline"]
        config = data["pipeline_config"] or {}
        overview_rows = list(data["doc_overview"] or [])
        pending_rows = list(session.pending_overview)
        pending_names = list(session.pending_filenames)
        invalidation_message = data["invalidation_message"]
        chat_count = len(data["chat_history"])
        eval_summary = _evaluation_summary(data)
        recommended = get_valid_recommendation(data)
        collection_label = data["doc_collection_label"]
        doc_source = data["doc_source"]
        processed_summary = data["processed_summary"]
        strategy_rows = _strategy_rows(pipeline) if pipeline is not None else []
        indexed_strategies = list(pipeline.strategies) if pipeline is not None else []
        active_store = (
            pipeline.get_index(indexed_strategies[0]).store.backend_name
            if indexed_strategies
            else None
        )
        total_chunks = sum(row["total_chunks"] for row in strategy_rows)
    try:
        model_info = _model_runtime(_resolve_model(session.backend))
        model_error = None
    except ApiError as exc:
        model_info = None
        model_error = exc.message
    try:
        resolved_store = _resolve_store(session.store_backend)
    except ApiError:
        resolved_store = session.store_backend
    ollama = get_ollama_status_cached()
    return {
        "app": "DocuMind AI",
        "runtime": {
            "embedding": model_info,
            "embedding_error": model_error,
            "faiss_available": faiss_is_available(),
            "store_backend_choice": session.store_backend,
            "resolved_store_backend": resolved_store,
            "ollama": ollama,
            "python": platform.python_version(),
        },
        "indexed": pipeline is not None,
        "pipeline": {
            "indexed": pipeline is not None,
            "status_text": (
                f"Ready: indexes active for {', '.join(indexed_strategies)}"
                if pipeline is not None
                else "Waiting for documents: no indexes yet"
            ),
            "collection_label": collection_label,
            "doc_source": doc_source,
            "strategies": indexed_strategies,
            "strategy_rows": strategy_rows,
            "total_chunks": total_chunks,
            "chunk_size": config.get("chunk_size"),
            "overlap": config.get("overlap"),
            "processed_at": config.get("processed_at"),
            "embedding_backend": config.get("embedding_backend"),
            "embedding_id": config.get("embedding_id"),
            "store_backend": config.get("store_backend") or active_store,
            "active_store": active_store or resolved_store,
            "summary": processed_summary,
        },
        "documents": {
            "count_files": len(overview_rows),
            "count_units": len(docs) if docs else 0,
            "rows": overview_rows,
        },
        "pending": {
            "count_files": len(pending_rows),
            "count_units": len(session.pending_docs) if session.pending_docs else 0,
            "rows": pending_rows,
            "file_names": pending_names,
        },
        "evaluation": eval_summary,
        "recommended_strategy": recommended,
        "invalidation_message": invalidation_message,
        "chat_count": chat_count,
    }


# ---------------------------------------------------------------------------
# Uploads
# ---------------------------------------------------------------------------

def store_uploaded_files(session: SessionState, files: list[tuple[str, bytes]]) -> dict:
    try:
        documents = load_uploaded_documents(files)
    except UploadValidationError as exc:
        raise ApiError(str(exc), 400) from exc
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    rows = document_overview(documents)
    names = [row["file_name"] for row in rows]
    with session.lock:
        session.pending_docs = documents
        session.pending_overview = rows
        session.pending_filenames = names
        session.last_activity = time.time()
    return {
        "files": rows,
        "file_names": names,
        "count": len(rows),
        "units": len(documents),
    }


# ---------------------------------------------------------------------------
# Processing and chunk explorer
# ---------------------------------------------------------------------------

def process_documents(
    session: SessionState,
    source: str,
    chunk_size,
    overlap,
    strategies=None,
    process_all: bool = True,
) -> dict:
    source_kind = str(source or "").lower().strip()
    if source_kind not in ("sample", "upload"):
        raise ApiError("source must be 'sample' or 'upload'.", 400)
    try:
        size, overlap_value = validate_chunk_settings(chunk_size, overlap)
    except (TypeError, ValueError) as exc:
        raise ApiError(str(exc), 400) from exc
    if process_all or not strategies:
        chosen = list(SUPPORTED_STRATEGIES)
    else:
        wanted = {str(item).lower().strip() for item in strategies}
        unknown = sorted(wanted - set(SUPPORTED_STRATEGIES))
        if unknown:
            raise ApiError(
                f"Unknown chunking strategy: {', '.join(unknown)}. Use: "
                + ", ".join(SUPPORTED_STRATEGIES),
                400,
            )
        chosen = [name for name in SUPPORTED_STRATEGIES if name in wanted]
        if not chosen:
            raise ApiError("Select at least one chunking strategy.", 400)

    _acquire_processing(session)
    try:
        model = _resolve_model(session.backend)
        _resolve_store(session.store_backend)
        with session.lock:
            pending_docs = session.pending_docs
            store_choice = session.store_backend
        if source_kind == "sample":
            documents = load_sample_documents()
            file_count = len({doc.source for doc in documents})
            collection_label = f"Built-in sample documents ({file_count} files)"
        else:
            if not pending_docs:
                raise ApiError(
                    "Upload at least one PDF or TXT file first.", 400
                )
            documents = list(pending_docs)
            file_count = len({doc.source for doc in documents})
            collection_label = f"Uploaded documents ({file_count} files)"

        pipeline = RAGPipeline(embedding_model=model, store_backend=store_choice)
        started = time.perf_counter()
        for strategy in chosen:
            pipeline.index_documents(
                documents,
                strategy=strategy,
                chunk_size=size,
                overlap=overlap_value,
            )
        total_seconds = time.perf_counter() - started
        first_index = pipeline.get_index(chosen[0])
        processed_at = time.strftime("%Y-%m-%d %H:%M:%S")
        config = {
            "embedding_id": model.config.embedding_id,
            "embedding_backend": model.name,
            "store_backend": first_index.store.backend_name,
            "chunk_size": size,
            "overlap": overlap_value,
            "doc_fingerprint": fingerprint_documents(documents),
            "strategies": list(chosen),
            "collection_label": collection_label,
            "processed_at": processed_at,
        }
        rows = _strategy_rows(pipeline)
        summary_lines = []
        for row in rows:
            summary_lines.append(
                f"{row['strategy']}: {row['total_chunks']} chunks, avg "
                f"{row['average_chunk_size']:.1f} chars, chunking "
                f"{row['chunking_seconds']:.3f}s, embedding "
                f"{row['embedding_seconds']:.3f}s"
            )
        summary = (
            f"Processed {file_count} file(s) / {len(documents)} document "
            f"unit(s) in {total_seconds:.2f}s. " + " | ".join(summary_lines)
        )
        overview = document_overview(documents)
        with session.lock:
            data = session.data
            data["docs"] = documents
            data["doc_overview"] = overview
            data["doc_source"] = source_kind
            data["doc_collection_label"] = collection_label
            data["pipeline"] = pipeline
            data["pipeline_config"] = config
            data["processed_summary"] = summary
            data["evaluation"] = None
            data["chat_history"] = []
            data["agent_history"] = []
            data["invalidation_message"] = None
            session.pending_docs = None
            session.pending_overview = []
            session.pending_filenames = []
        return {
            "collection_label": collection_label,
            "source": source_kind,
            "files": file_count,
            "units": len(documents),
            "total_seconds": round(total_seconds, 3),
            "chunk_size": size,
            "overlap": overlap_value,
            "strategies": list(chosen),
            "rows": rows,
            "summary": summary,
            "processed_at": processed_at,
            "embedding_backend": model.name,
            "embedding_id": model.config.embedding_id,
            "store_backend": first_index.store.backend_name,
        }
    except ApiError:
        raise
    except (ValueError, RuntimeError, UploadValidationError) as exc:
        raise ApiError(f"Document processing failed: {exc}", 400) from exc
    finally:
        _release_processing(session)


def chunk_page(
    session: SessionState,
    strategy: str | None = None,
    document: str | None = None,
    page: int = 1,
    page_size: int = 10,
    search: str = "",
) -> dict:
    pipeline = _require_pipeline(session)
    strategy_name = (strategy or "").strip() or pipeline.strategies[0]
    if strategy_name not in pipeline.strategies:
        raise ApiError(
            f"No index for strategy '{strategy_name}'. Indexed strategies: "
            + ", ".join(pipeline.strategies),
            400,
        )
    page_number = _to_int(page, "page", 1, 100000)
    size_number = _to_int(page_size, "page_size", 1, 100)
    if document is None:
        document_filter = "all"
    else:
        document_filter = str(document).strip() or "all"
    search_text = str(search or "").strip().lower()

    indexed = pipeline.get_index(strategy_name)
    all_chunks = list(indexed.chunks)
    sources = sorted({chunk.source for chunk in all_chunks})
    if document_filter != "all" and document_filter not in sources:
        raise ApiError(
            f"Document '{document_filter}' is not in this collection.", 400
        )
    filtered = []
    for chunk in all_chunks:
        if document_filter != "all" and chunk.source != document_filter:
            continue
        if search_text and (
            search_text not in chunk.text.lower()
            and search_text not in chunk.chunk_id.lower()
            and search_text not in chunk.source.lower()
        ):
            continue
        filtered.append(chunk)

    sizes = [len(chunk.text) for chunk in filtered]
    if sizes:
        stats = {
            "average_size": round(sum(sizes) / len(sizes), 1),
            "min_size": min(sizes),
            "max_size": max(sizes),
        }
    else:
        stats = {"average_size": 0.0, "min_size": 0, "max_size": 0}
    total_filtered = len(filtered)
    pages = max(1, math.ceil(total_filtered / size_number)) if total_filtered else 1
    if page_number > pages:
        page_number = pages
    start = (page_number - 1) * size_number
    selected = filtered[start : start + size_number]

    return {
        "strategy": strategy_name,
        "strategy_label": indexed.strategy_label,
        "strategies": list(pipeline.strategies),
        "strategy_stats": _strategy_rows(pipeline),
        "documents": sources,
        "document_filter": document_filter,
        "search": search_text,
        "total_in_strategy": len(all_chunks),
        "total_filtered": total_filtered,
        "page": page_number,
        "page_size": size_number,
        "pages": pages,
        "stats": {
            "total_chunks": total_filtered,
            **stats,
            "chunking_time": (
                round(indexed.chunking_stats.processing_time_seconds, 4)
                if indexed.chunking_stats is not None
                else None
            ),
            "embedding_backend": pipeline.embedding_model.name,
            "embedding_backend_key": pipeline.embedding_model.backend,
            "vector_store_backend": indexed.store.backend_name,
        },
        "chunks": [
            {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "source": chunk.source,
                "page_number": chunk.page_number,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "strategy": chunk.strategy,
                "length": len(chunk.text),
                "citation": chunk.citation,
            }
            for chunk in selected
        ],
    }


# ---------------------------------------------------------------------------
# Evaluation, downloads, recommendation
# ---------------------------------------------------------------------------

def _make_evaluation_state(
    report: dict,
    dataset_label: str,
    collection_label: str,
    documents,
    dataset_kind: str,
) -> dict:
    return {
        "report": report,
        "dataset_label": dataset_label,
        "collection_label": collection_label,
        "dataset_kind": dataset_kind,
        "dataset_version": report.get("metadata", {}).get("dataset_version"),
        "collection_fingerprint": fingerprint_documents(documents),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_sample_evaluation(session: SessionState) -> dict:
    _acquire_processing(session)
    try:
        model = _resolve_model(session.backend)
        with session.lock:
            store_choice = session.store_backend
        _resolve_store(store_choice)
        sample_docs = load_sample_documents()
        try:
            dataset = load_eval_dataset(DEFAULT_DATASET_PATH)
        except DatasetValidationError as exc:
            raise ApiError(f"Sample evaluation dataset is not valid: {exc}", 400) from exc
        try:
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
        except (ValueError, RuntimeError) as exc:
            raise ApiError(f"Sample evaluation failed: {exc}", 400) from exc
        report = result["report"]
        evaluation = _make_evaluation_state(
            report,
            f"Sample labeled dataset v{dataset.version}",
            "Built-in sample documents",
            sample_docs,
            "sample",
        )
        with session.lock:
            session.data["evaluation"] = evaluation
        return evaluation_payload(session)
    finally:
        _release_processing(session)


def run_custom_evaluation(session: SessionState, raw_dataset) -> dict:
    if not isinstance(raw_dataset, dict):
        raise ApiError(
            "The labels must be a JSON object in the same format as "
            "data/eval/eval_questions.json.",
            400,
        )
    try:
        dataset = parse_dataset(raw_dataset)
    except DatasetValidationError as exc:
        raise ApiError(f"The labels are not valid: {exc}", 400) from exc

    _acquire_processing(session)
    try:
        with session.lock:
            data = session.data
            pipeline = data["pipeline"]
            docs = data["docs"]
            collection_label = data["doc_collection_label"]
            if pipeline is None or not docs:
                raise ApiError(
                    "Process documents in Document Ingestion before a custom "
                    "evaluation.",
                    409,
                )
        missing = [
            name
            for name in SUPPORTED_STRATEGIES
            if name not in pipeline.strategies
        ]
        if missing:
            raise ApiError(
                "Process all three chunking strategies (fixed, recursive, "
                "semantic) before running a custom evaluation. Missing: "
                + ", ".join(missing),
                409,
            )
        try:
            resolved = resolve_dataset_evidence(dataset, docs)
        except DatasetValidationError as exc:
            raise ApiError(
                f"The labels are not valid for these documents: {exc}", 400
            ) from exc
        try:
            result = evaluate_documents(
                docs,
                dataset,
                pipeline.embedding_model,
                pipeline=pipeline,
                query_runs=1,
                resolved_evidence=resolved,
                collection_label=collection_label or "Uploaded documents",
            )
        except (ValueError, RuntimeError) as exc:
            raise ApiError(f"Custom evaluation failed: {exc}", 400) from exc
        report = result["report"]
        evaluation = _make_evaluation_state(
            report,
            f"Custom labeled dataset v{dataset.version}",
            collection_label or "Uploaded documents",
            docs,
            "custom",
        )
        with session.lock:
            session.data["evaluation"] = evaluation
        return evaluation_payload(session)
    finally:
        _release_processing(session)


def evaluation_payload(session: SessionState) -> dict:
    with session.lock:
        data = session.data
        evaluation = data["evaluation"]
        if not evaluation:
            raise ApiError(
                "No evaluation results yet. Run an evaluation in the "
                "Evaluation Dashboard first.",
                409,
            )
        report = evaluation["report"]
        docs = data["docs"]
        pipeline = data["pipeline"]
        config = data["pipeline_config"] or {}
        matches = bool(docs) and (
            evaluation.get("collection_fingerprint") == fingerprint_documents(docs)
        )
        recommended = get_valid_recommendation(data)
        current_stats = _strategy_rows(pipeline) if pipeline is not None else []
        current_collection = {
            "indexed": pipeline is not None,
            "label": data["doc_collection_label"],
            "source": data["doc_source"],
            "strategies": list(pipeline.strategies) if pipeline is not None else [],
            "rows": current_stats,
            "chunk_size": config.get("chunk_size"),
            "overlap": config.get("overlap"),
        }
    return {
        "evaluation": evaluation,
        "report": report,
        "dataset": report.get("dataset"),
        "metadata": report.get("metadata"),
        "strategies": report.get("strategies"),
        "recommendations": report.get("recommendations"),
        "recommendation_input": report.get("recommendation_input"),
        "matches_current_documents": matches,
        "recommended_strategy_valid": recommended,
        "current_collection": current_collection,
    }


def report_download(session: SessionState, kind: str) -> tuple[bytes, str, str]:
    with session.lock:
        evaluation = session.data.get("evaluation")
    if not evaluation:
        raise ApiError(
            "No evaluation results yet. Run an evaluation before downloading "
            "a report.",
            409,
        )
    downloads = report_download_bytes(evaluation["report"])
    if kind == "json":
        return downloads["json"], "evaluation_report.json", "application/json"
    if kind == "csv":
        return downloads["csv"], "metrics_comparison.csv", "text/csv; charset=utf-8"
    raise ApiError("Unknown report format. Use 'json' or 'csv'.", 400)


def recommendation_payload(session: SessionState, mode: str) -> dict:
    mode_key = str(mode or "balanced").lower().strip()
    if mode_key not in RECOMMENDATION_MODES:
        raise ApiError(
            f"Unknown recommendation mode '{mode}'. Use one of: "
            + ", ".join(RECOMMENDATION_MODES),
            400,
        )
    with session.lock:
        data = session.data
        evaluation = data["evaluation"]
        if not evaluation:
            raise ApiError(
                "No evaluation results yet. Run an evaluation in the "
                "Evaluation Dashboard first. The recommendation uses measured "
                "results only.",
                409,
            )
        report = evaluation["report"]
        recommendations = report.get("recommendations") or {}
        recommendation = recommendations.get(mode_key)
        if not recommendation:
            raise ApiError(
                "This evaluation report has no recommendation for this mode.",
                409,
            )
        docs = data["docs"]
        matches = bool(docs) and (
            evaluation.get("collection_fingerprint") == fingerprint_documents(docs)
        )
    return {
        "mode": mode_key,
        "mode_label": MODE_LABELS[mode_key],
        "recommendation": recommendation,
        "recommendation_input": report.get("recommendation_input") or {},
        "dataset": report.get("dataset"),
        "metadata": report.get("metadata"),
        "evaluation": {
            "dataset_label": evaluation.get("dataset_label"),
            "collection_label": evaluation.get("collection_label"),
            "dataset_kind": evaluation.get("dataset_kind"),
            "created_at": evaluation.get("created_at"),
            "dataset_version": evaluation.get("dataset_version"),
        },
        "matches_current_documents": matches,
        "scope_note": (
            "This recommendation applies to the tested document collection and "
            "the documented weights and normalization only. It is not a claim "
            "that the strategy is best or fastest for every collection."
        ),
    }


# ---------------------------------------------------------------------------
# Question answering and session clearing
# ---------------------------------------------------------------------------

def ask(session: SessionState, request) -> dict:
    question = request.question if isinstance(request.question, str) else ""
    if not question.strip():
        raise ApiError("Type a question first.", 400)
    strategy = str(request.strategy or "").lower().strip()
    if not strategy:
        raise ApiError("Choose a chunking strategy.", 400)
    top_k = _to_int(request.top_k, "top_k", 1, MAX_TOP_K)
    answer_mode = str(request.answer_mode or "").lower().strip()
    if answer_mode not in ANSWER_MODES:
        raise ApiError(
            f"Unknown answer mode '{request.answer_mode}'. Use 'extractive' or "
            "'generative'.",
            400,
        )
    try:
        min_similarity = validate_min_similarity(request.min_similarity)
    except (TypeError, ValueError) as exc:
        raise ApiError(str(exc), 400) from exc
    retrieval_method, mmr_lambda = _retrieval_settings(request)

    pipeline = _require_pipeline(session)
    if strategy not in pipeline.strategies:
        raise ApiError(
            f"No index for strategy '{strategy}'. Indexed strategies: "
            + ", ".join(pipeline.strategies),
            400,
        )
    client = OllamaClient() if answer_mode == "generative" else None
    try:
        result = ask_question(
            pipeline,
            question,
            strategy,
            top_k=top_k,
            answer_mode=answer_mode,
            ollama_client=client,
            min_similarity=min_similarity,
            retrieval_method=retrieval_method,
            mmr_lambda=mmr_lambda,
        )
    except ValueError as exc:
        raise ApiError(str(exc), 400) from exc
    except (KeyError, RuntimeError) as exc:
        raise ApiError(str(exc), 400) from exc
    entry = {
        "id": secrets.token_hex(4),
        "question": result.question,
        "strategy": strategy,
        "strategy_label": result.response.strategy_label,
        "retrieval_method": retrieval_method,
        "answer_mode": answer_mode,
        "result": result.to_dict(),
        "timestamp": time.strftime("%H:%M:%S"),
    }
    with session.lock:
        session.data["chat_history"].append(entry)
    return entry


def retrieve(session: SessionState, request) -> dict:
    """Run one retrieval method and return ranked chunks (no answer)."""
    query = getattr(request, "query", "")
    if not isinstance(query, str) or not query.strip():
        raise ApiError("Type a query first.", 400)
    strategy = str(getattr(request, "strategy", "") or "").lower().strip()
    if not strategy:
        raise ApiError("Choose a chunking strategy.", 400)
    top_k = _to_int(getattr(request, "top_k", 5), "top_k", 1, MAX_TOP_K)
    retrieval_method, mmr_lambda = _retrieval_settings(request)

    pipeline = _require_pipeline(session)
    if strategy not in pipeline.strategies:
        raise ApiError(
            f"No index for strategy '{strategy}'. Indexed strategies: "
            + ", ".join(pipeline.strategies),
            400,
        )
    try:
        response = pipeline.search(
            query,
            strategy,
            top_k=top_k,
            method=retrieval_method,
            mmr_lambda=mmr_lambda,
        )
    except (ValueError, KeyError, RuntimeError) as exc:
        raise ApiError(str(exc), 400) from exc
    payload = response.to_dict()
    payload["top_k"] = top_k
    payload["count"] = len(payload["results"])
    payload["retrieval_seconds"] = round(
        response.query_embedding_seconds + response.search_seconds, 6
    )
    return payload


# ---------------------------------------------------------------------------
# Single AI agent (Week 3)
# ---------------------------------------------------------------------------

def agent_tools() -> dict:
    """Return the tool registry metadata and selection mode information."""
    return {
        "tools": agent_list_tools(),
        "tool_names": list(TOOL_NAMES),
        "tool_labels": dict(TOOL_LABELS),
        "default_tool": "auto",
        "selection_sources": list(SELECTION_SOURCES),
        "selection_source_labels": dict(SELECTION_SOURCE_LABELS),
        "agent_modes": list(AGENT_MODES),
        "agent_mode_labels": dict(AGENT_MODE_LABELS),
        "max_history": MAX_AGENT_HISTORY,
        "llm_selection_note": LLM_SELECTION_NOTE,
        "rule_selection_note": RULE_SELECTION_NOTE,
        "manual_selection_note": MANUAL_SELECTION_NOTE,
        "ollama": get_ollama_status_cached(),
    }


def agent_run(session: SessionState, request) -> dict:
    """Run one agent request and store the result in the session history."""
    message = request.message if isinstance(request.message, str) else ""
    if not message.strip():
        raise ApiError("Type a request first.", 400)
    tool = request.tool if isinstance(request.tool, str) else ""
    tool = tool.strip().lower() or "auto"
    if tool != "auto":
        try:
            agent_get_tool(tool)
        except ToolError as exc:
            raise ApiError(str(exc), 400) from exc
    strategy = str(request.strategy or "").lower().strip()
    top_k = _to_int(request.top_k, "top_k", 1, MAX_TOP_K)
    max_sentences = _to_int(request.max_sentences, "max_sentences", 1, 20)
    retrieval_method, mmr_lambda = _retrieval_settings(request)
    source = None
    if request.source is not None:
        if not isinstance(request.source, str):
            raise ApiError("source must be a document name.", 400)
        source = request.source.strip() or None
        if source is not None and len(source) > MAX_AGENT_SOURCE_LENGTH:
            raise ApiError("source name is too long.", 400)
    timezone_mode = None
    if request.timezone is not None:
        if not isinstance(request.timezone, str):
            raise ApiError("timezone must be 'local' or 'utc'.", 400)
        timezone_mode = request.timezone.strip().lower() or None
        if timezone_mode is not None and timezone_mode not in ("local", "utc"):
            raise ApiError("timezone must be 'local' or 'utc'.", 400)

    with session.lock:
        data = session.data
        pipeline = data["pipeline"]
        evaluation = data["evaluation"]
        documents = data["docs"]

    ollama_status = get_ollama_status_cached()
    client = None
    if ollama_status.get("available"):
        client = OllamaClient(
            read_timeout=2.0,
            generate_timeout=AGENT_LLM_TIMEOUT,
        )
    try:
        result = run_agent(
            message,
            pipeline=pipeline,
            evaluation=evaluation,
            documents=documents,
            tool=tool,
            strategy=strategy,
            top_k=top_k,
            retrieval_method=retrieval_method,
            mmr_lambda=mmr_lambda,
            source=source,
            max_sentences=max_sentences,
            timezone_mode=timezone_mode,
            ollama_client=client,
            ollama_status=ollama_status,
        )
    except MissingDocumentsError as exc:
        raise ApiError(str(exc), 409) from exc
    except ToolError as exc:
        raise ApiError(str(exc), 400) from exc
    entry = {
        "id": secrets.token_hex(4),
        "timestamp": time.strftime("%H:%M:%S"),
        **result.to_dict(),
    }
    from documind.api.schemas import AgentResponse

    entry = AgentResponse(**entry).model_dump()
    with session.lock:
        history = session.data["agent_history"]
        history.append(entry)
        if len(history) > MAX_AGENT_HISTORY:
            del history[:-MAX_AGENT_HISTORY]
        session.data["agent_history"] = history
    return entry


def agent_history(session: SessionState) -> dict:
    with session.lock:
        history = list(session.data["agent_history"])
    return {
        "history": history,
        "count": len(history),
        "max_history": MAX_AGENT_HISTORY,
    }


def clear_agent(session: SessionState) -> dict:
    with session.lock:
        session.data["agent_history"] = []
    return {"history": [], "count": 0, "max_history": MAX_AGENT_HISTORY}


def chat_history(session: SessionState) -> dict:
    with session.lock:
        history = list(session.data["chat_history"])
        strategies = (
            list(session.data["pipeline"].strategies)
            if session.data["pipeline"] is not None
            else []
        )
    return {"history": history, "strategies": strategies}


def clear_chat(session: SessionState) -> dict:
    with session.lock:
        session.data["chat_history"] = []
    return {"history": []}


def clear_session(session: SessionState) -> dict:
    with session.lock:
        session.data = {
            key: (list(value) if isinstance(value, list) else value)
            for key, value in DEFAULT_STATE.items()
        }
        session.pending_docs = None
        session.pending_overview = []
        session.pending_filenames = []
    return {"cleared": True}


__all__ = [
    "ApiError",
    "SESSION_COOKIE",
    "SessionState",
    "agent_history",
    "agent_run",
    "agent_tools",
    "ask",
    "build_overview",
    "chat_history",
    "chunk_page",
    "clear_agent",
    "clear_chat",
    "clear_ollama_cache",
    "clear_session",
    "clear_sessions",
    "evaluation_payload",
    "get_ollama_status_cached",
    "get_or_create_session",
    "get_session_by_id",
    "get_settings",
    "health_payload",
    "process_documents",
    "recommendation_payload",
    "report_download",
    "run_custom_evaluation",
    "run_sample_evaluation",
    "sample_dataset_info",
    "sample_documents_payload",
    "store_uploaded_files",
    "update_settings",
]
