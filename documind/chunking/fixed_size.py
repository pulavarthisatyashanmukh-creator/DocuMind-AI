"""Fixed-size chunking with configurable overlap.

The text is cut every chunk_size characters. Each new chunk starts
'overlap' characters before the end of the previous chunk, so the boundary
text appears in both chunks.
"""

from documind.chunking.base import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    BaseChunker,
    trim_span,
)


class FixedSizeChunker(BaseChunker):
    """Split text into fixed-size character windows with overlap."""

    strategy_name = "fixed"

    def __init__(
        self, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP
    ):
        super().__init__(chunk_size=chunk_size, overlap=overlap)

    def _build_spans(self, text: str) -> list[tuple[int, int]]:
        length = len(text)
        spans: list[tuple[int, int]] = []
        start = 0

        while start < length:
            raw_end = min(start + self.chunk_size, length)
            trimmed = trim_span(text, start, raw_end)
            if trimmed is not None:
                spans.append(trimmed)

            if raw_end >= length:
                break

            # Move back by 'overlap' characters for the next window.
            # overlap < chunk_size is checked in __init__, so start grows.
            start = raw_end - self.overlap

        return spans
