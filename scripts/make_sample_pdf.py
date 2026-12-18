"""Create a simple text-only sample PDF without extra dependencies.

This script builds a valid PDF with the Python standard library only. It is
used to make the sample RAG document and the test PDF files.

Run from the project root:
    python -m scripts.make_sample_pdf
"""

from pathlib import Path

from documind.config import SAMPLE_DOCS_DIR


def _escape_pdf_text(text: str) -> str:
    """Escape characters that have a special meaning in PDF text strings."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _wrap_line(text: str, width: int = 88) -> list[str]:
    """Break a paragraph into lines of at most 'width' characters."""
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= width:
            current += " " + word
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def build_pdf(pages: list[list[str]], title: str = "Sample Document") -> bytes:
    """Build a PDF file as bytes.

    Args:
        pages: A list of pages. Each page is a list of paragraphs.
        title: PDF title shown in document properties.

    Returns:
        The PDF file content as bytes.
    """
    # Objects are numbered from 1. Object 1 is the catalog, object 2 is the
    # page tree, object 3 is the font. Page and content objects follow.
    objects: dict[int, bytes] = {}

    page_ids: list[int] = []
    first_page_id = 4
    for page_index, paragraphs in enumerate(pages):
        page_id = first_page_id + page_index * 2
        content_id = page_id + 1
        page_ids.append(page_id)

        # Build the page drawing commands. 12pt Helvetica, 14pt line spacing.
        commands = ["BT", "/F1 12 Tf", "14 TL", "56 760 Td"]
        for para_index, paragraph in enumerate(paragraphs):
            if para_index > 0:
                # Empty line between paragraphs.
                commands.append("T*")
            for line in _wrap_line(paragraph):
                commands.append(f"({_escape_pdf_text(line)}) Tj T*")
        commands.append("ET")
        stream = "\n".join(commands).encode("latin-1", errors="replace")

        objects[page_id] = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {content_id} 0 R >>"
        ).encode("ascii")
        objects[content_id] = (
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii")
            + stream
            + b"\nendstream"
        )

    safe_title = _escape_pdf_text(title)
    objects[1] = b"<< /Type /Catalog /Pages 2 0 R >>"
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[2] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>"
    ).encode("ascii")
    objects[3] = (
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica "
        b"/Encoding /WinAnsiEncoding >>"
    )
    objects[0] = (
        f"<< /Title ({safe_title}) /Producer (DocuMind AI) >>"
    ).encode("latin-1", errors="replace")

    # Assemble the file and record the byte offset of each object.
    output = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    total_objects = max(objects) + 1
    offsets: dict[int, int] = {}

    # Object 0 is the info dictionary.
    order = [0, 1, 2, 3] + [
        obj_id for obj_id in range(first_page_id, total_objects)
    ]
    for obj_id in order:
        offsets[obj_id] = len(output)
        body = objects[obj_id]
        output += f"{obj_id} 0 obj\n".encode("ascii")
        output += body + b"\nendobj\n"

    # Cross-reference table and trailer.
    xref_offset = len(output)
    output += f"xref\n0 {total_objects}\n".encode("ascii")
    output += b"0000000000 65535 f \n"
    for obj_id in range(1, total_objects):
        output += f"{offsets[obj_id]:010d} 00000 n \n".encode("ascii")
    output += (
        f"trailer\n<< /Size {total_objects} /Root 1 0 R /Info 0 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode("ascii")

    return bytes(output)


def main() -> None:
    """Write the sample RAG PDF into data/sample_docs."""
    output_path: Path = SAMPLE_DOCS_DIR / "retrieval_augmented_generation.pdf"

    pages = [
        [
            "Retrieval-Augmented Generation, or RAG, is a method that helps a "
            "language model answer questions from a specific collection of "
            "documents. A plain language model answers only from patterns "
            "learned during training. A RAG system first finds relevant text "
            "in a document store, then gives that text to the model as "
            "context. The model writes its answer from this context.",
            "A RAG pipeline has two main stages: indexing and querying. "
            "Indexing prepares the documents for search. Querying uses the "
            "index to answer a user question. The two stages are separate, so "
            "new documents can be added without retraining the model.",
            "The indexing stage starts with document ingestion. The system "
            "reads PDF and TXT files and extracts their text. Preprocessing "
            "then removes extra spaces and control characters. Clean text "
            "gives better chunks and better search results.",
        ],
        [
            "After preprocessing, the text is split into chunks. A chunk is a "
            "small piece of a document, for example 300 to 800 characters. "
            "Chunk size matters. Chunks that are too small lose context. "
            "Chunks that are too large add noise and make answers less "
            "precise. Overlap repeats a small part of one chunk at the start "
            "of the next chunk so that a sentence cut at a boundary can still "
            "be found.",
            "Each chunk is converted into an embedding. An embedding is a "
            "list of numbers that represents the meaning of the text. Texts "
            "with similar meaning have embeddings that are close together. "
            "The model all-MiniLM-L6-v2 is a small sentence embedding model. "
            "It runs well on a CPU and produces 384 numbers for each chunk.",
            "The embeddings are stored in a vector index. FAISS is a library "
            "for fast similarity search over vectors. At query time, the "
            "system embeds the question and asks FAISS for the closest chunk "
            "embeddings. The chunks with the highest similarity scores are "
            "the retrieval results.",
        ],
        [
            "Retrieval quality depends strongly on the chunking strategy. "
            "Fixed-size chunking cuts the text at a fixed character count. It "
            "is fast and simple, but it can split sentences and paragraphs. "
            "Recursive chunking tries larger separators first, such as "
            "paragraph breaks, then lines, then sentences. Semantic chunking "
            "measures the similarity between sentence embeddings and starts a "
            "new chunk where the topic changes.",
            "Because no single strategy is best for every document, a RAG "
            "system should measure its strategies. The evaluation uses "
            "labeled questions. Each question has a known answer or a known "
            "source passage. The system checks whether the correct passage "
            "appears in the top search results. This score is called "
            "retrieval accuracy. The chunk count, average chunk size, "
            "processing time and retrieval accuracy together show which "
            "strategy fits the current document collection.",
            "The final answer step is optional. A local language model, such "
            "as one served by Ollama, can read the retrieved chunks and write "
            "a short answer. Every answer should include its sources so that "
            "the user can check the facts in the original document.",
        ],
    ]

    pdf_bytes = build_pdf(pages, title="Retrieval-Augmented Generation")
    output_path.write_bytes(pdf_bytes)
    print(f"Wrote {output_path} ({len(pdf_bytes)} bytes)")


if __name__ == "__main__":
    main()
