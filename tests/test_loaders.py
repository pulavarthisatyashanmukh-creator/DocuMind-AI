"""Tests for PDF and TXT document loaders."""

import pytest

from documind.ingestion.loaders import (
    CorruptedDocumentError,
    EmptyDocumentError,
    UnreadableFileError,
    UnsupportedFileTypeError,
    is_supported_file,
    load_directory,
    load_document,
    load_documents,
    load_pdf,
    load_txt,
)
from documind.models import Document
from scripts.make_sample_pdf import build_pdf


# ---------------------------------------------------------------------------
# TXT loading
# ---------------------------------------------------------------------------

def test_load_txt_returns_one_document_with_metadata(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("First paragraph.\n\nSecond paragraph.", encoding="utf-8")

    docs = load_txt(path)

    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert doc.text == "First paragraph.\n\nSecond paragraph."
    assert doc.source == "notes.txt"
    assert doc.doc_type == "txt"
    assert doc.page_number is None
    assert doc.citation == "notes.txt"


def test_load_txt_handles_utf8_bom(tmp_path):
    path = tmp_path / "bom.txt"
    path.write_bytes("\ufeffHello world.".encode("utf-8"))

    docs = load_txt(path)

    assert docs[0].text == "Hello world."


def test_load_txt_handles_utf16_with_bom(tmp_path):
    path = tmp_path / "utf16.txt"
    path.write_bytes("Unicode text: café.".encode("utf-16"))

    docs = load_txt(path)

    assert docs[0].text == "Unicode text: café."


def test_load_txt_handles_windows_1252(tmp_path):
    path = tmp_path / "cp1252.txt"
    path.write_bytes("Price: 10 €".encode("cp1252"))

    docs = load_txt(path)

    assert docs[0].text == "Price: 10 €"


def test_load_txt_preprocesses_text(tmp_path):
    path = tmp_path / "messy.txt"
    path.write_text("Too   many\tspaces.\r\n\r\n\r\n\r\nNext paragraph.", encoding="utf-8")

    docs = load_txt(path)

    assert docs[0].text == "Too many spaces.\n\nNext paragraph."


def test_load_txt_empty_file_raises(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="utf-8")

    with pytest.raises(EmptyDocumentError):
        load_txt(path)


def test_load_txt_whitespace_only_file_raises(tmp_path):
    path = tmp_path / "spaces.txt"
    path.write_text("   \n\n\t  ", encoding="utf-8")

    with pytest.raises(EmptyDocumentError):
        load_txt(path)


# ---------------------------------------------------------------------------
# PDF loading
# ---------------------------------------------------------------------------

def test_load_pdf_returns_documents_with_page_numbers(tmp_path):
    path = tmp_path / "sample.pdf"
    path.write_bytes(
        build_pdf([["Page one content."], ["Page two content."], ["Page three."]])
    )

    docs = load_pdf(path)

    assert len(docs) == 3
    assert [d.page_number for d in docs] == [1, 2, 3]
    assert all(d.doc_type == "pdf" for d in docs)
    assert all(d.source == "sample.pdf" for d in docs)
    assert "Page one content." in docs[0].text
    assert "Page two content." in docs[1].text
    assert docs[1].citation == "sample.pdf (page 2)"
    assert docs[0].metadata["page_count"] == 3


def test_load_pdf_skips_empty_pages(tmp_path):
    path = tmp_path / "blank_page.pdf"
    # Page 2 has only whitespace, so it has no extractable text.
    path.write_bytes(build_pdf([["Page one."], ["   "], ["Page three."]]))

    docs = load_pdf(path)

    assert [d.page_number for d in docs] == [1, 3]


def test_load_pdf_corrupted_file_raises(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a valid pdf file")

    with pytest.raises(CorruptedDocumentError):
        load_pdf(path)


def test_load_pdf_empty_file_raises(tmp_path):
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")

    with pytest.raises(EmptyDocumentError):
        load_pdf(path)


def test_load_pdf_without_text_raises(tmp_path):
    path = tmp_path / "no_text.pdf"
    path.write_bytes(build_pdf([["   "], [""]]))

    with pytest.raises(EmptyDocumentError):
        load_pdf(path)


# ---------------------------------------------------------------------------
# General loading and error handling
# ---------------------------------------------------------------------------

def test_load_document_dispatches_by_extension(tmp_path):
    txt_path = tmp_path / "a.txt"
    txt_path.write_text("Text file.", encoding="utf-8")
    pdf_path = tmp_path / "b.pdf"
    pdf_path.write_bytes(build_pdf([["PDF file."]]))

    assert load_document(txt_path)[0].doc_type == "txt"
    assert load_document(pdf_path)[0].doc_type == "pdf"


def test_unsupported_extension_raises(tmp_path):
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2", encoding="utf-8")

    assert not is_supported_file(path)
    with pytest.raises(UnsupportedFileTypeError):
        load_document(path)


def test_missing_file_raises_unreadable(tmp_path):
    with pytest.raises(UnreadableFileError):
        load_document(tmp_path / "missing.txt")


def test_folder_path_raises_unreadable(tmp_path):
    folder = tmp_path / "folder.txt"
    folder.mkdir()

    with pytest.raises(UnreadableFileError):
        load_document(folder)


def test_uppercase_extension_is_supported(tmp_path):
    path = tmp_path / "UPPER.TXT"
    path.write_text("Upper case extension.", encoding="utf-8")

    docs = load_document(path)

    assert docs[0].doc_type == "txt"


def test_load_documents_combines_multiple_files(tmp_path):
    first = tmp_path / "one.txt"
    first.write_text("Document one.", encoding="utf-8")
    second = tmp_path / "two.pdf"
    second.write_bytes(build_pdf([["Document two, page one."], ["Document two, page two."]]))

    docs = load_documents([first, second])

    assert len(docs) == 3
    assert [d.source for d in docs] == ["one.txt", "two.pdf", "two.pdf"]


def test_load_documents_raises_on_error_by_default(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("Good file.", encoding="utf-8")
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\x00\x01")

    with pytest.raises(UnsupportedFileTypeError):
        load_documents([good, bad])


def test_load_documents_skip_errors_continues(tmp_path):
    good = tmp_path / "good.txt"
    good.write_text("Good file.", encoding="utf-8")
    bad = tmp_path / "bad.bin"
    bad.write_bytes(b"\x00\x01")
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")

    docs = load_documents([bad, empty, good], skip_errors=True)

    assert len(docs) == 1
    assert docs[0].source == "good.txt"


def test_load_directory_loads_supported_files(tmp_path):
    (tmp_path / "a.txt").write_text("A text file.", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.pdf").write_bytes(build_pdf([["B pdf file."]]))
    (tmp_path / "ignore.csv").write_text("x,y", encoding="utf-8")

    docs = load_directory(tmp_path, recursive=False)
    assert [d.source for d in docs] == ["a.txt"]

    docs_recursive = load_directory(tmp_path, recursive=True)
    assert [d.source for d in docs_recursive] == ["a.txt", "b.pdf"]


def test_load_directory_missing_folder_raises(tmp_path):
    with pytest.raises(UnreadableFileError):
        load_directory(tmp_path / "no_such_folder")


# ---------------------------------------------------------------------------
# Sample documents
# ---------------------------------------------------------------------------

def test_sample_documents_load_successfully():
    from documind.config import SAMPLE_DOCS_DIR

    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)

    sources = {d.source for d in docs}
    assert "python_basics.txt" in sources
    assert "artificial_intelligence.txt" in sources
    assert "machine_learning.txt" in sources
    assert "retrieval_augmented_generation.pdf" in sources
    assert all(len(d.text) > 200 for d in docs)
