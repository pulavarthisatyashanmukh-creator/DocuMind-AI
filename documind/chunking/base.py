"""Shared chunk data structures and helpers for DocuMind AI.

Every chunking strategy builds Chunk objects with exact character offsets.
A chunk text is always equal to document.text[start_char:end_char].
"""

import time
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Iterable

from documind.models import Document

# Default settings used by all strategies.
DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP = 100


@dataclass(frozen=True)
class Chunk:
    """One piece of a document with a link back to its source.

    Attributes:
        chunk_id: Unique, readable ID, for example
            "recursive:python_basics.txt:p0:c3".
        text: Chunk text. Equal to the slice document.text[start_char:end_char].
        source: Source file name.
        page_number: 1-based page number for PDF files, None for TXT files.
        strategy: Name of the chunking strategy that made this chunk.
        start_char: Start offset in the cleaned document text (inclusive).
        end_char: End offset in the cleaned document text (exclusive).
        metadata: Extra information copied from the document plus chunk data.
    """

    chunk_id: str
    text: str
    source: str
    page_number: int | None
    strategy: str
    start_char: int
    end_char: int
    metadata: dict = field(default_factory=dict)

    @property
    def citation(self) -> str:
        """Source reference for answers, for example 'file.pdf (page 2)'."""
        if self.page_number is not None:
            return f"{self.source} (page {self.page_number})"
        return self.source

    @property
    def char_count(self) -> int:
        """Number of characters in the chunk text."""
        return len(self.text)


@dataclass
class ChunkingStats:
    """Measured statistics for one chunking run."""

    strategy: str
    total_chunks: int
    average_chunk_size: float
    min_chunk_size: int
    max_chunk_size: int
    processing_time_seconds: float
    document_count: int = 0
    embedding_backend: str | None = None
    strategy_label: str | None = None

    def to_dict(self) -> dict:
        """Return the statistics as a plain dictionary."""
        data = asdict(self)
        data["average_chunk_size"] = round(self.average_chunk_size, 2)
        data["processing_time_seconds"] = round(self.processing_time_seconds, 4)
        return data


@dataclass
class ChunkingResult:
    """Chunks and statistics returned by one chunking run."""

    chunks: list[Chunk]
    stats: ChunkingStats


def validate_chunk_size(chunk_size: int) -> int:
    """Check chunk_size and return it. Raises ValueError when invalid."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise ValueError("chunk_size must be an integer number of characters")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    return chunk_size


def validate_overlap(overlap: int, chunk_size: int) -> int:
    """Check overlap and return it. Raises ValueError when invalid."""
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise ValueError("overlap must be an integer number of characters")
    if overlap < 0:
        raise ValueError("overlap must be 0 or greater")
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    return overlap


def trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    """Remove whitespace at the edges of a span.

    Returns:
        (start, end) with no edge whitespace, or None if the span is empty.
    """
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def pack_spans(
    text: str, spans: list[tuple[int, int]], chunk_size: int, overlap: int
) -> list[tuple[int, int]]:
    """Join small spans into chunks and add overlap between chunks.

    Args:
        text: Full document text. Spans are offsets into this text.
        spans: Ordered, non-overlapping (start, end) spans. Each span must be
            at most chunk_size characters long.
        chunk_size: Maximum characters in one chunk.
        overlap: Maximum characters repeated from the end of the previous chunk
            at the start of the next chunk.

    Returns:
        List of (start, end) offsets for the new chunks.
    """
    packed: list[tuple[int, int]] = []
    current_start: int | None = None
    current_end = 0

    for raw_start, raw_end in spans:
        trimmed = trim_span(text, raw_start, raw_end)
        if trimmed is None:
            continue
        span_start, span_end = trimmed

        if span_end - span_start > chunk_size:
            # Callers must split large spans before packing.
            raise ValueError("Span is larger than chunk_size; split it first")

        if current_start is None:
            current_start, current_end = span_start, span_end
            continue

        if span_end - current_start <= chunk_size:
            # The span fits into the current chunk.
            current_end = span_end
            continue

        # The span does not fit. Close the current chunk and start a new one.
        packed.append((current_start, current_end))

        new_start = span_start
        if overlap > 0:
            # Start inside the previous chunk, but keep the new chunk within
            # chunk_size and do not start before the previous chunk.
            new_start = max(
                current_start, current_end - overlap, span_end - chunk_size
            )
        current_start, current_end = new_start, span_end

    if current_start is not None:
        packed.append((current_start, current_end))

    return packed


class BaseChunker(ABC):
    """Common logic for all chunking strategies.

    Subclasses implement _build_spans(text), which returns final chunk
    offsets (start, end) in the document text, including overlap.
    """

    strategy_name = "base"

    def __init__(
        self, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
    ):
        self.chunk_size = validate_chunk_size(chunk_size)
        self.overlap = validate_overlap(overlap, self.chunk_size)
        # Set by strategies that use an embedding model (semantic chunking).
        self.backend_name: str | None = None
        # Optional readable label, for example for the lexical fallback.
        self._strategy_label: str | None = None

    @property
    def strategy_label(self) -> str:
        """Readable name of the active strategy variant."""
        return self._strategy_label or self.strategy_name

    @abstractmethod
    def _build_spans(self, text: str) -> list[tuple[int, int]]:
        """Return ordered chunk offsets for the given text."""

    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Split one Document into chunks.

        Args:
            doc: Document to split.

        Returns:
            List of Chunk objects. An empty or whitespace-only document
            returns an empty list.

        Raises:
            TypeError: If doc is not a Document.
            ValueError: If a strategy produces a chunk larger than chunk_size.
        """
        if not isinstance(doc, Document):
            raise TypeError("doc must be a documind.models.Document")
        if not doc.text or not doc.text.strip():
            return []

        spans = self._build_spans(doc.text)
        chunks: list[Chunk] = []

        for raw_start, raw_end in spans:
            trimmed = trim_span(doc.text, raw_start, raw_end)
            if trimmed is None:
                continue
            start, end = trimmed
            if end - start > self.chunk_size:
                raise ValueError(
                    f"Chunk is larger than chunk_size ({end - start} > "
                    f"{self.chunk_size})"
                )

            index = len(chunks)
            metadata = dict(doc.metadata)
            metadata.update(
                {
                    "doc_type": doc.doc_type,
                    "chunk_index": index,
                    "char_count": end - start,
                    "chunker": self.strategy_name,
                    "chunk_size": self.chunk_size,
                    "overlap": self.overlap,
                    "strategy_label": self.strategy_label,
                }
            )
            if self.backend_name:
                metadata["embedding_backend"] = self.backend_name

            page_part = doc.page_number if doc.page_number is not None else 0
            chunks.append(
                Chunk(
                    chunk_id=(
                        f"{self.strategy_name}:{doc.source}:p{page_part}:c{index}"
                    ),
                    text=doc.text[start:end],
                    source=doc.source,
                    page_number=doc.page_number,
                    strategy=self.strategy_name,
                    start_char=start,
                    end_char=end,
                    metadata=metadata,
                )
            )

        return chunks

    def chunk_documents(
        self, documents: Iterable[Document]
    ) -> ChunkingResult:
        """Split many documents and measure the run.

        Returns:
            ChunkingResult with all chunks and real measured statistics:
            total chunks, average/min/max chunk size and processing time.
        """
        docs = list(documents)
        start_time = time.perf_counter()
        all_chunks: list[Chunk] = []
        for doc in docs:
            all_chunks.extend(self.chunk_document(doc))
        elapsed = time.perf_counter() - start_time

        sizes = [len(chunk.text) for chunk in all_chunks]
        stats = ChunkingStats(
            strategy=self.strategy_name,
            total_chunks=len(sizes),
            average_chunk_size=(sum(sizes) / len(sizes)) if sizes else 0.0,
            min_chunk_size=min(sizes) if sizes else 0,
            max_chunk_size=max(sizes) if sizes else 0,
            processing_time_seconds=elapsed,
            document_count=len(docs),
            embedding_backend=self.backend_name,
            strategy_label=self.strategy_label,
        )
        return ChunkingResult(chunks=all_chunks, stats=stats)
