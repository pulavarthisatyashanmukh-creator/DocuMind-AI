"""Shared data structures for DocuMind AI.

A Document is one loaded piece of text with its metadata. Chunking, retrieval
and source citations all build on this structure.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Document:
    """One loaded document unit.

    Attributes:
        text: Cleaned text content.
        source: File name of the original document, for example "python.txt".
        doc_type: File type without the dot: "pdf" or "txt".
        page_number: 1-based page number for PDF files. None for TXT files.
        metadata: Extra optional information, such as the full file path.
    """

    text: str
    source: str
    doc_type: str
    page_number: int | None = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Normalise the file type so comparisons are simple and safe.
        object.__setattr__(self, "doc_type", self.doc_type.lower().lstrip("."))

    @property
    def citation(self) -> str:
        """Short source reference, for example 'python.txt (page 2)'."""
        if self.page_number is not None:
            return f"{self.source} (page {self.page_number})"
        return self.source
