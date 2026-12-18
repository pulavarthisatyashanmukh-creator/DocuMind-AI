"""Helper functions for the DocuMind AI Streamlit interface.

These functions are independent of Streamlit so they can be tested directly:
file upload validation, safe loading through a temporary folder, document
overviews, fingerprints for index invalidation, report downloads and
pipeline freshness checks.
"""

import csv
import hashlib
import io
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from documind.chunking.base import validate_chunk_size, validate_overlap
from documind.config import SAMPLE_DOCS_DIR, SUPPORTED_EXTENSIONS
from documind.generation.ollama_client import DEFAULT_BASE_URL, OllamaClient
from documind.ingestion.loaders import DocumentLoadError, load_document, load_directory
from documind.evaluation.report import CSV_COLUMNS, comparison_rows

MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB per file
MAX_UPLOAD_FILES = 20


class UploadValidationError(ValueError):
    """An uploaded file or the upload set is not valid."""


def sanitize_filename(filename: str) -> str:
    """Return only the base file name (no folders, no drive letters)."""
    if not isinstance(filename, str) or not filename.strip():
        raise UploadValidationError("The file has no name.")
    base = filename.replace("\\", "/").split("/")[-1].strip()
    if not base or base in (".", ".."):
        raise UploadValidationError(f"'{filename}' has an invalid file name.")
    return base


def validate_upload(
    filename: str, data: bytes, max_bytes: int = MAX_UPLOAD_BYTES
) -> str:
    """Validate one uploaded file. Returns the safe base file name.

    Raises:
        UploadValidationError: Missing name, unsupported type, empty data or
            a file above the size limit.
    """
    name = sanitize_filename(filename)
    suffix = PurePosixPath(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UploadValidationError(
            f"'{name}' has an unsupported file type ({suffix or 'none'}). "
            "Use PDF or TXT files."
        )
    if not isinstance(data, (bytes, bytearray)):
        raise UploadValidationError(f"'{name}' has invalid file data.")
    if len(data) == 0:
        raise UploadValidationError(f"'{name}' is empty.")
    if len(data) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        size_mb = len(data) / (1024 * 1024)
        raise UploadValidationError(
            f"'{name}' is too large ({size_mb:.1f} MB). "
            f"The limit is {limit_mb:.1f} MB per file."
        )
    return name


def load_uploaded_documents(
    files,
    max_bytes: int = MAX_UPLOAD_BYTES,
    max_files: int = MAX_UPLOAD_FILES,
) -> list:
    """Validate uploaded (filename, bytes) pairs and load them safely.

    Files are written to a temporary folder inside the session temp area,
    loaded with the normal loaders, and the temporary folder is removed
    immediately. Document content is never executed.

    Raises:
        UploadValidationError: With a readable message for any bad file.
    """
    file_list = list(files)
    if not file_list:
        raise UploadValidationError("No files were uploaded.")
    if len(file_list) > max_files:
        raise UploadValidationError(
            f"Too many files ({len(file_list)}). The limit is {max_files} files."
        )

    validated: list[tuple[str, bytes]] = []
    seen_names: set[str] = set()
    for filename, data in file_list:
        name = validate_upload(filename, data, max_bytes=max_bytes)
        if name.lower() in seen_names:
            raise UploadValidationError(
                f"Duplicate file name '{name}'. Rename one of the files."
            )
        seen_names.add(name.lower())
        validated.append((name, bytes(data)))

    documents: list = []
    with tempfile.TemporaryDirectory(prefix="documind_upload_") as temp_dir:
        root = Path(temp_dir)
        for index, (name, data) in enumerate(validated):
            folder = root / f"file_{index}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / name
            path.write_bytes(data)
            try:
                documents.extend(load_document(path))
            except DocumentLoadError as exc:
                raise UploadValidationError(f"{name}: {exc}") from exc
            except OSError as exc:
                raise UploadValidationError(
                    f"{name}: the file could not be read ({type(exc).__name__})."
                ) from exc
    if not documents:
        raise UploadValidationError("No readable text was found in the uploaded files.")
    return documents


def shorten_text(text: str, limit: int = 300) -> str:
    """Collapse whitespace and cut the text to a short preview."""
    flat = " ".join(str(text).split())
    if len(flat) <= limit:
        return flat
    return flat[: max(0, limit - 3)] + "..."


def document_overview(documents) -> list[dict]:
    """Build preview rows grouped by source file name."""
    grouped: dict[str, dict] = {}
    order: list[str] = []
    for doc in documents:
        if doc.source not in grouped:
            order.append(doc.source)
            grouped[doc.source] = {
                "file_name": doc.source,
                "file_type": doc.doc_type.upper(),
                "pages": 0 if doc.doc_type == "pdf" else None,
                "characters": 0,
                "preview": "",
                "_preview_doc": doc,
            }
        entry = grouped[doc.source]
        entry["characters"] += len(doc.text)
        if doc.doc_type == "pdf" and doc.page_number is not None:
            entry["pages"] += 1
    rows: list[dict] = []
    for name in order:
        entry = grouped[name]
        entry["preview"] = shorten_text(entry.pop("_preview_doc").text, 300)
        rows.append(entry)
    return rows


def validate_chunk_settings(chunk_size: int, overlap: int) -> tuple[int, int]:
    """Validate chunk size and overlap. Raises ValueError with clear text."""
    size = validate_chunk_size(chunk_size)
    overlap_value = validate_overlap(overlap, size)
    return size, overlap_value


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fingerprint_documents(documents) -> str:
    """Deterministic hash of document sources, pages and text."""
    digest = hashlib.sha256()
    for doc in documents:
        digest.update(doc.source.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(doc.page_number).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_text(doc.text).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def index_fingerprint(
    documents,
    chunk_size: int,
    overlap: int,
    embedding_id: str,
    store_backend: str,
) -> str:
    """Hash of everything that defines a set of indexes."""
    digest = hashlib.sha256()
    digest.update(fingerprint_documents(documents).encode("utf-8"))
    digest.update(f"|{chunk_size}|{overlap}|{embedding_id}|{store_backend}".encode("utf-8"))
    return digest.hexdigest()


def report_download_bytes(report: dict) -> dict[str, bytes]:
    """Return JSON and CSV report content as bytes for download buttons."""
    json_bytes = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8")
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    for row in comparison_rows(report):
        writer.writerow(row)
    csv_bytes = buffer.getvalue().encode("utf-8")
    return {"json": json_bytes, "csv": csv_bytes}


def load_sample_documents():
    """Load the built-in sample documents."""
    return load_directory(SAMPLE_DOCS_DIR, skip_errors=False)


def sample_file_names() -> list[str]:
    """Return the sample document file names, sorted."""
    return sorted(
        path.name
        for path in Path(SAMPLE_DOCS_DIR).iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def ollama_status(
    base_url: str = DEFAULT_BASE_URL, connect_timeout: float = 0.5
) -> dict:
    """Check the local Ollama server quickly. Never raises."""
    return OllamaClient(
        base_url=base_url, connect_timeout=connect_timeout, read_timeout=2.0
    ).status()


@dataclass
class FreshnessResult:
    """Result of comparing the stored pipeline with current settings."""

    fresh: bool
    reason: str = ""


def check_pipeline_freshness(
    pipeline_config: dict | None,
    documents,
    current_embedding_id: str,
    current_store_backend: str,
) -> FreshnessResult:
    """Check whether stored indexes still match documents and settings."""
    if pipeline_config is None:
        return FreshnessResult(True, "")
    if pipeline_config.get("embedding_id") != current_embedding_id:
        return FreshnessResult(
            False,
            "The embedding configuration changed. Process the documents again "
            "to build new indexes with the current embedding model.",
        )
    if pipeline_config.get("store_backend") != current_store_backend:
        return FreshnessResult(
            False,
            "The vector store backend changed. Process the documents again.",
        )
    if documents is not None:
        expected_hash = pipeline_config.get("doc_fingerprint")
        if expected_hash != fingerprint_documents(documents):
            return FreshnessResult(
                False,
                "The document collection changed. Process the documents again.",
            )
    return FreshnessResult(True, "")


__all__ = [
    "MAX_UPLOAD_BYTES",
    "MAX_UPLOAD_FILES",
    "FreshnessResult",
    "UploadValidationError",
    "check_pipeline_freshness",
    "document_overview",
    "fingerprint_documents",
    "index_fingerprint",
    "load_sample_documents",
    "load_uploaded_documents",
    "ollama_status",
    "report_download_bytes",
    "sample_file_names",
    "sanitize_filename",
    "sha256_text",
    "shorten_text",
    "validate_chunk_settings",
    "validate_upload",
]
