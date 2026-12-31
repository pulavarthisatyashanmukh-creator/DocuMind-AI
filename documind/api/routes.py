"""HTTP routes for the DocuMind AI FastAPI interface."""

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse, Response as RawResponse

from documind.api import service
from documind.api.schemas import (
    AgentRequest,
    AgentResponse,
    CustomEvaluationRequest,
    ProcessRequest,
    QARequest,
    RetrievalSearchRequest,
    SettingsRequest,
)
from documind.api.service import SESSION_COOKIE, ApiError, SessionState
from documind.ui.service import MAX_UPLOAD_BYTES

router = APIRouter(prefix="/api")


def get_session(request: Request, response: Response) -> SessionState:
    """Return the session for the cookie, or start a new session."""
    raw = request.cookies.get(SESSION_COOKIE)
    session, created = service.get_or_create_session(raw)
    if created:
        response.set_cookie(
            key=SESSION_COOKIE,
            value=session.sid,
            httponly=True,
            samesite="lax",
            max_age=7 * 24 * 3600,
            path="/",
        )
    return session


# ---------------------------------------------------------------------------
# Health, overview, settings
# ---------------------------------------------------------------------------

@router.get("/health")
def health():
    return service.health_payload()


@router.get("/overview")
def overview(session: SessionState = Depends(get_session)):
    return service.build_overview(session)


@router.get("/settings")
def read_settings(session: SessionState = Depends(get_session)):
    return service.get_settings(session)


@router.post("/settings")
def change_settings(
    payload: SettingsRequest, session: SessionState = Depends(get_session)
):
    return service.update_settings(
        session, backend=payload.backend, store_backend=payload.store_backend
    )


@router.get("/ollama/status")
def ollama_status_endpoint():
    return service.get_ollama_status_cached()


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

@router.get("/documents/sample")
def sample_documents():
    return service.sample_documents_payload()


@router.post("/documents/upload")
def upload_documents(
    files: list[UploadFile] = File(...),
    session: SessionState = Depends(get_session),
):
    pairs: list[tuple[str, bytes]] = []
    for upload in files:
        filename = upload.filename or ""
        try:
            data = upload.file.read(MAX_UPLOAD_BYTES + 1)
        except OSError as exc:
            raise ApiError(f"'{filename}' could not be read.", 400) from exc
        pairs.append((filename, data))
    if not pairs:
        raise ApiError("No files were uploaded.", 400)
    return service.store_uploaded_files(session, pairs)


@router.post("/documents/process")
def process_documents(
    payload: ProcessRequest, session: SessionState = Depends(get_session)
):
    return service.process_documents(
        session,
        source=payload.source,
        chunk_size=payload.chunk_size,
        overlap=payload.overlap,
        strategies=payload.strategies,
        process_all=payload.process_all,
    )


# ---------------------------------------------------------------------------
# Chunk explorer
# ---------------------------------------------------------------------------

@router.get("/chunks")
def chunks(
    strategy: str | None = Query(default=None),
    document: str | None = Query(default=None),
    page: int = Query(default=1),
    page_size: int = Query(default=10),
    search: str = Query(default=""),
    session: SessionState = Depends(get_session),
):
    return service.chunk_page(
        session,
        strategy=strategy,
        document=document,
        page=page,
        page_size=page_size,
        search=search,
    )


# ---------------------------------------------------------------------------
# Evaluation and downloads
# ---------------------------------------------------------------------------

@router.get("/evaluation/sample-info")
def sample_evaluation_info():
    return service.sample_dataset_info()


@router.post("/evaluation/sample")
def run_sample_evaluation(session: SessionState = Depends(get_session)):
    return service.run_sample_evaluation(session)


@router.post("/evaluation/custom")
def run_custom_evaluation(
    payload: CustomEvaluationRequest, session: SessionState = Depends(get_session)
):
    return service.run_custom_evaluation(session, payload.dataset)


@router.get("/evaluation/results")
def evaluation_results(session: SessionState = Depends(get_session)):
    return service.evaluation_payload(session)


@router.get("/evaluation/report.{kind}")
def evaluation_report(kind: str, session: SessionState = Depends(get_session)):
    if kind not in ("json", "csv"):
        raise ApiError("Unknown report format. Use 'json' or 'csv'.", 400)
    content, filename, media_type = service.report_download(session, kind)
    headers = {
        "Content-Disposition": f'attachment; filename="{filename}"',
        "Cache-Control": "no-store",
    }
    return RawResponse(content=content, media_type=media_type, headers=headers)


# ---------------------------------------------------------------------------
# Recommendation
# ---------------------------------------------------------------------------

@router.get("/recommendation")
def recommendation(
    mode: str = Query(default="balanced"),
    session: SessionState = Depends(get_session),
):
    return service.recommendation_payload(session, mode)


# ---------------------------------------------------------------------------
# Retrieval methods (semantic, BM25, hybrid, MMR)
# ---------------------------------------------------------------------------

@router.post("/retrieval/search")
def retrieval_search(
    payload: RetrievalSearchRequest, session: SessionState = Depends(get_session)
):
    return service.retrieve(session, payload)


# ---------------------------------------------------------------------------
# Single AI agent (Week 3)
# ---------------------------------------------------------------------------

@router.get("/agent/tools")
def agent_tools():
    return service.agent_tools()


@router.post("/agent/run", response_model=AgentResponse)
def agent_run(payload: AgentRequest, session: SessionState = Depends(get_session)):
    return service.agent_run(session, payload)


@router.get("/agent/history")
def agent_history(session: SessionState = Depends(get_session)):
    return service.agent_history(session)


@router.post("/agent/clear")
def agent_clear(session: SessionState = Depends(get_session)):
    return service.clear_agent(session)


# ---------------------------------------------------------------------------
# Question answering
# ---------------------------------------------------------------------------

@router.get("/qa")
def qa_history(session: SessionState = Depends(get_session)):
    return service.chat_history(session)


@router.post("/qa")
def qa_ask(payload: QARequest, session: SessionState = Depends(get_session)):
    return service.ask(session, payload)


@router.post("/qa/clear")
def qa_clear(session: SessionState = Depends(get_session)):
    return service.clear_chat(session)


@router.post("/session/clear")
def session_clear(session: SessionState = Depends(get_session)):
    return service.clear_session(session)


__all__ = ["router"]
