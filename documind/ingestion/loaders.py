"""Document loaders for DocuMind AI.

This module reads PDF and TXT files and returns cleaned Document objects.

Error types:
    DocumentLoadError: Base class for all loading errors.
    UnsupportedFileTypeError: File extension is not .pdf or .txt.
    EmptyDocumentError: File has no text after preprocessing.
    CorruptedDocumentError: File cannot be parsed (for example, a broken PDF).
    UnreadableFileError: File is missing, is a folder, or cannot be read.
"""

import logging
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from documind.config import SUPPORTED_EXTENSIONS
from documind.ingestion.preprocessing import preprocess_text
from documind.models import Document

logger = logging.getLogger(__name__)


class DocumentLoadError(Exception):
    """Base error for document loading problems."""


class UnsupportedFileTypeError(DocumentLoadError):
    """The file type is not supported."""


class EmptyDocumentError(DocumentLoadError):
    """The document contains no text after preprocessing."""


class CorruptedDocumentError(DocumentLoadError):
    """The file is damaged or cannot be parsed."""


class UnreadableFileError(DocumentLoadError):
    """The file is missing, is a directory, or cannot be read."""


def is_supported_file(path: str | Path) -> bool:
    """Return True if the path has a supported extension (.pdf or .txt)."""
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


def _check_file_readable(path: Path) -> None:
    """Raise UnreadableFileError if the path is not a readable regular file."""
    if not path.exists():
        raise UnreadableFileError(f"File not found: {path}")
    if path.is_dir():
        raise UnreadableFileError(f"Path is a folder, not a file: {path}")
    if not path.is_file():
        raise UnreadableFileError(f"Path is not a regular file: {path}")


def _decode_bytes(raw: bytes, path: Path) -> str:
    """Decode raw text bytes to a string.

    UTF-8 with or without BOM is tried first. UTF-16 is tried only when a
    UTF-16 BOM is present. Then Windows code page 1252 and Latin-1 are tried.
    Latin-1 accepts every byte, so decoding always ends with a result or a
    CorruptedDocumentError from an earlier unexpected state.
    """
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16", "utf-8-sig", "cp1252", "latin-1")
    else:
        encodings = ("utf-8-sig", "cp1252", "latin-1")

    for encoding in encodings:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            logger.debug("Decoding %s as %s failed", path.name, encoding)

    raise CorruptedDocumentError(f"Could not decode text file: {path}")


def load_pdf(path: str | Path) -> list[Document]:
    """Load a PDF file and return one Document for each non-empty page.

    Args:
        path: Path to the PDF file.

    Returns:
        A list of documents with 1-based page numbers and citation metadata.

    Raises:
        UnreadableFileError, EmptyDocumentError, CorruptedDocumentError.
    """
    path = Path(path)
    _check_file_readable(path)

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise UnreadableFileError(f"Cannot read file: {path} ({exc})") from exc

    if not raw.strip():
        raise EmptyDocumentError(f"File is empty: {path.name}")

    try:
        reader = PdfReader(path)
    except (PdfReadError, Exception) as exc:  # pypdf can raise several errors
        raise CorruptedDocumentError(
            f"Cannot parse PDF {path.name}: {exc}"
        ) from exc

    # A password-protected PDF cannot be read without the password.
    if reader.is_encrypted:
        raise CorruptedDocumentError(
            f"PDF is password protected and cannot be read: {path.name}"
        )

    try:
        page_count = len(reader.pages)
    except (PdfReadError, Exception) as exc:
        raise CorruptedDocumentError(
            f"Cannot read PDF pages in {path.name}: {exc}"
        ) from exc

    if page_count == 0:
        raise EmptyDocumentError(f"PDF has no pages: {path.name}")

    documents: list[Document] = []
    for index, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except (PdfReadError, Exception) as exc:
            raise CorruptedDocumentError(
                f"Cannot extract text from page {index} of {path.name}: {exc}"
            ) from exc

        text = preprocess_text(raw_text)
        if not text:
            # Some pages (for example, image-only pages) have no text.
            logger.warning("Page %d of %s has no extractable text", index, path.name)
            continue

        documents.append(
            Document(
                text=text,
                source=path.name,
                doc_type="pdf",
                page_number=index,
                metadata={"path": str(path), "page_count": page_count},
            )
        )

    if not documents:
        raise EmptyDocumentError(
            f"PDF has no extractable text (it may be scanned images): {path.name}"
        )

    return documents


def load_txt(path: str | Path) -> list[Document]:
    """Load a text file and return it as one Document.

    The encoding is detected in this order: UTF-8, UTF-16 (with BOM only),
    Windows-1252, Latin-1.

    Args:
        path: Path to the text file.

    Returns:
        A list with one Document (page_number is None).

    Raises:
        UnreadableFileError, EmptyDocumentError, CorruptedDocumentError.
    """
    path = Path(path)
    _check_file_readable(path)

    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise UnreadableFileError(f"Cannot read file: {path} ({exc})") from exc

    decoded = _decode_bytes(raw, path)
    text = preprocess_text(decoded)

    if not text:
        raise EmptyDocumentError(f"File is empty: {path.name}")

    return [
        Document(
            text=text,
            source=path.name,
            doc_type="txt",
            page_number=None,
            metadata={"path": str(path)},
        )
    ]


def load_document(path: str | Path) -> list[Document]:
    """Load one PDF or TXT file based on its extension.

    Args:
        path: Path to the file.

    Returns:
        A list of Document objects.

    Raises:
        UnsupportedFileTypeError, UnreadableFileError, EmptyDocumentError,
        CorruptedDocumentError.
    """
    path = Path(path)
    extension = path.suffix.lower()

    if extension == ".pdf":
        return load_pdf(path)
    if extension == ".txt":
        return load_txt(path)

    raise UnsupportedFileTypeError(
        f"Unsupported file type '{extension or '(none)'}' for {path.name}. "
        "Supported types: .pdf, .txt"
    )


def load_documents(
    paths: Iterable[str | Path], skip_errors: bool = False
) -> list[Document]:
    """Load several documents and join them into one list.

    Args:
        paths: Paths of the files to load.
        skip_errors: If True, log a warning for failed files and continue.
            If False (default), stop at the first error.

    Returns:
        All Document objects from all files that were loaded.

    Raises:
        DocumentLoadError: When skip_errors is False and a file fails.
    """
    documents: list[Document] = []

    for path in paths:
        try:
            documents.extend(load_document(path))
        except DocumentLoadError as exc:
            if not skip_errors:
                raise
            logger.warning("Skipped %s: %s", Path(path).name, exc)

    return documents


def load_directory(
    folder: str | Path, recursive: bool = False, skip_errors: bool = True
) -> list[Document]:
    """Load all supported files from a folder.

    Args:
        folder: Folder to scan.
        recursive: If True, also scan subfolders.
        skip_errors: If True (default), skip files that fail to load.

    Returns:
        Document objects from all loaded files, sorted by file name.

    Raises:
        UnreadableFileError: If the folder does not exist or is not a folder.
    """
    folder = Path(folder)
    if not folder.is_dir():
        raise UnreadableFileError(f"Folder not found: {folder}")

    pattern = "**/*" if recursive else "*"
    files = sorted(
        (p for p in folder.glob(pattern) if p.is_file() and is_supported_file(p)),
        key=lambda p: str(p).lower(),
    )

    return load_documents(files, skip_errors=skip_errors)
