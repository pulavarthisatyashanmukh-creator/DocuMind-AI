"""DocuMind AI web application entry point (FastAPI + static frontend).

Start the app from the project folder:

    .venv/Scripts/python.exe main.py

or:

    .venv/Scripts/python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

Then open http://127.0.0.1:8000 in a browser.
"""

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from documind.api.routes import router
from documind.api.service import ApiError

PROJECT_ROOT = Path(__file__).resolve().parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(
    title="DocuMind AI",
    description="Intelligent RAG pipeline with chunking strategy evaluation and recommendation.",
    version="7.0.0",
)

app.include_router(router)


@app.exception_handler(ApiError)
async def api_error_handler(request, exc: ApiError):
    return JSONResponse({"detail": exc.message}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc: RequestValidationError):
    errors = exc.errors()
    first = errors[0] if errors else {}
    location = ".".join(
        str(part)
        for part in first.get("loc", [])
        if part not in ("body", "query", "path")
    )
    message = first.get("msg", "Invalid request")
    if location:
        detail = f"Invalid request field '{location}': {message}"
    else:
        detail = f"Invalid request: {message}"
    return JSONResponse({"detail": detail}, status_code=400)


app.mount(
    "/css", StaticFiles(directory=str(FRONTEND_DIR / "css")), name="css"
)
app.mount(
    "/js", StaticFiles(directory=str(FRONTEND_DIR / "js")), name="js"
)


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(
        FRONTEND_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("DOCUMIND_PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
