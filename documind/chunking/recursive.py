"""Recursive chunking using natural text boundaries.

The splitter tries the largest boundary first: paragraphs, then lines,
then sentences, then words. It only cuts inside a word when no boundary
fits. Small pieces are joined again up to chunk_size, and the configured
overlap is added between chunks.
"""

from documind.chunking.base import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    BaseChunker,
    pack_spans,
    trim_span,
)

# Separators in priority order, from the largest boundary to the smallest.
DEFAULT_SEPARATORS = ("\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ")


def _split_on_separator(
    text: str, start: int, end: int, separator: str
) -> list[tuple[int, int]]:
    """Cut a span after each occurrence of separator.

    The separator stays with the piece before it, so sentence punctuation is
    kept. Returns the original span when no cut is possible.
    """
    pieces: list[tuple[int, int]] = []
    piece_start = start
    position = start

    while True:
        found = text.find(separator, position, end)
        if found == -1:
            break
        cut = found + len(separator)
        if cut >= end:
            # Separator is at the very end; there is nothing after it.
            break
        pieces.append((piece_start, cut))
        piece_start = cut
        position = cut

    pieces.append((piece_start, end))
    return pieces


def hard_split_span(
    text: str, start: int, end: int, chunk_size: int
) -> list[tuple[int, int]]:
    """Split a span into pieces of at most chunk_size characters.

    Cuts at the last space, tab or newline before the limit when possible.
    Used as the last step of recursive chunking and for long sentences in
    semantic chunking.
    """
    spans: list[tuple[int, int]] = []
    position = start

    while end - position > chunk_size:
        limit = position + chunk_size
        cut = limit

        # Look for whitespace near the limit to avoid cutting inside a word.
        for whitespace in (" ", "\n", "\t"):
            found = text.rfind(whitespace, position + 1, limit + 1)
            if found > position and found < cut:
                cut = found

        trimmed = trim_span(text, position, cut)
        if trimmed is not None:
            spans.append(trimmed)
        position = cut

    trimmed = trim_span(text, position, end)
    if trimmed is not None:
        spans.append(trimmed)

    return spans


def _split_span(
    text: str,
    start: int,
    end: int,
    separators: tuple[str, ...],
    chunk_size: int,
) -> list[tuple[int, int]]:
    """Recursively split one span into ordered pieces <= chunk_size."""
    trimmed = trim_span(text, start, end)
    if trimmed is None:
        return []
    start, end = trimmed

    if end - start <= chunk_size:
        return [(start, end)]

    for index, separator in enumerate(separators):
        pieces = _split_on_separator(text, start, end, separator)
        if len(pieces) > 1:
            result: list[tuple[int, int]] = []
            remaining = separators[index + 1 :]
            for piece_start, piece_end in pieces:
                result.extend(
                    _split_span(text, piece_start, piece_end, remaining, chunk_size)
                )
            return result

    # No separator worked, so cut by character count.
    return hard_split_span(text, start, end, chunk_size)


class RecursiveChunker(BaseChunker):
    """Split text by paragraphs, lines, sentences and words."""

    strategy_name = "recursive"

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        separators: tuple[str, ...] | None = None,
    ):
        super().__init__(chunk_size=chunk_size, overlap=overlap)
        chosen = DEFAULT_SEPARATORS if separators is None else tuple(separators)
        if not chosen or any(not isinstance(s, str) or s == "" for s in chosen):
            raise ValueError("separators must be a non-empty list of non-empty strings")
        self.separators = chosen

    def _split_spans(self, text: str) -> list[tuple[int, int]]:
        """Return small boundary-aligned pieces of at most chunk_size."""
        return _split_span(
            text, 0, len(text), self.separators, self.chunk_size
        )

    def _build_spans(self, text: str) -> list[tuple[int, int]]:
        pieces = self._split_spans(text)
        return pack_spans(text, pieces, self.chunk_size, self.overlap)
