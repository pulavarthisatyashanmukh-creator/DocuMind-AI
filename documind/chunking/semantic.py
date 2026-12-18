"""Semantic chunking based on sentence similarity.

Sentences are embedded one by one. Neighbouring sentences with high cosine
similarity stay in the same group. A new group starts where similarity drops
below a threshold. Groups are then limited to chunk_size characters.

Embedding backends:
    - ONNX Runtime all-MiniLM-L6-v2 or Sentence Transformers when available.
    - Otherwise a lexical hash fallback (shared words, not meaning).
The active backend name is stored in chunk metadata and chunk statistics.
When only the lexical fallback is available, the chunk label is set to
"lexical sentence-similarity chunking (not neural)".
"""

import re

import numpy as np

from documind.chunking.base import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    BaseChunker,
    pack_spans,
    trim_span,
)
from documind.chunking.recursive import hard_split_span
from documind.embeddings.sentence_embedder import (
    BaseSentenceEmbedder,
    consecutive_cosine_similarities,
    create_sentence_embedder,
)

# Default percentile for the automatic similarity threshold. A new group
# starts where similarity is in the lowest 20% of sentence transitions.
DEFAULT_BOUNDARY_PERCENTILE = 20.0

# Punctuation that can close a sentence after . ! ?
_CLOSING_CHARS = "\"')]}\u201d\u2019"

# Common abbreviations. A full stop after these words does not end a sentence.
_ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "eg",
    "ie", "fig", "figs", "vol", "pp", "inc", "ltd", "co", "corp", "dept",
    "approx", "eq", "ref", "al", "ed", "eds", "cf", "phd", "mt", "ft",
    "est", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "resp", "e.g", "i.e", "u.s", "u.k",
}

_DOTTED_ABBREVIATION = re.compile(r"(?:[a-z]+\.)+[a-z]+", re.IGNORECASE)
_DOTTED_ACRONYM = re.compile(r"(?:[A-Za-z]+\.)+[A-Za-z]+")

# Words that often start a new sentence. A dotted acronym (U.S.) followed by
# one of these words is treated as the end of a sentence. This is a heuristic:
# "U.S. Army" stays one sentence, "U.S. The law changed" becomes two.
_SENTENCE_STARTERS = {
    "a", "after", "also", "an", "and", "another", "as", "at", "because",
    "before", "both", "but", "by", "each", "every", "finally", "first",
    "for", "from", "furthermore", "he", "her", "here", "his", "however",
    "i", "if", "in", "it", "its", "later", "many", "modern", "more",
    "most", "my", "next", "no", "now", "on", "one", "or", "our",
    "researchers", "she", "since", "so", "some", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "those", "to",
    "today", "two", "we", "when", "where", "while", "with", "you",
    "your",
}


def _abbreviation_token(text: str, period_index: int) -> str:
    """Return the word before the full stop at period_index."""
    start = period_index
    while start > 0 and (text[start - 1].isalpha() or text[start - 1] == "."):
        start -= 1
    return text[start:period_index]


def _is_abbreviation(text: str, period_index: int) -> bool:
    """Return True if the full stop at period_index belongs to an abbreviation."""
    token = _abbreviation_token(text, period_index)
    if not token:
        return False
    lowered = token.lower()
    if lowered in _ABBREVIATIONS:
        return True
    # A single letter initial, for example "J. Smith".
    if len(token) == 1 and token.isalpha():
        return True
    # Dotted forms, for example "e.g", "i.e", "U.S".
    if _DOTTED_ABBREVIATION.fullmatch(token):
        return True
    return False


def _next_word(text: str, position: int) -> str:
    """Return the next word after position, or an empty string."""
    length = len(text)
    while position < length and text[position].isspace():
        position += 1
    start = position
    while position < length and (text[position].isalpha() or text[position] == "."):
        position += 1
    return text[start:position]


def _is_dotted_acronym(token: str) -> bool:
    """Return True for dotted acronyms such as U.S., U.K., Ph.D., a.m. and p.m."""
    if not _DOTTED_ACRONYM.fullmatch(token):
        return False
    lowered = token.lower()
    # Lower-case dotted forms such as e.g. and i.e. never end a sentence.
    if lowered in ("e.g", "i.e"):
        return False
    if lowered in ("a.m", "p.m"):
        return True
    return any(char.isupper() for char in token)


def _dotted_acronym_ends_sentence(text: str, index: int, after: int) -> bool:
    """Decide if a dotted acronym (U.S., U.K.) ends a sentence here.

    Mid-sentence acronyms ("U.S. Army", "U.S. and Canada") stay joined.
    An acronym before a common sentence starter ("U.S. Next year...") ends
    the sentence. The rule cannot tell a name from a new sentence in every
    case, so a rare ambiguous case stays joined.
    """
    token = _abbreviation_token(text, index)
    if not _is_dotted_acronym(token):
        return False
    next_word = _next_word(text, after).strip(".")
    # Only a capitalised starter word starts a new sentence. This keeps
    # "U.S. and Canada" together and splits "U.S. Next year ...".
    if not next_word or not next_word[0].isupper():
        return False
    return next_word.lower() in _SENTENCE_STARTERS


def _find_sentence_boundary(text: str, index: int) -> int | None:
    """Return the end offset of a sentence that ends at text[index], or None."""
    length = len(text)
    position = index + 1
    while position < length and text[position] in ".!?":
        position += 1
    while position < length and text[position] in _CLOSING_CHARS:
        position += 1

    # A boundary needs whitespace or the end of the text after the punctuation.
    if position < length and not text[position].isspace():
        return None

    punctuation = text[index:position].rstrip(_CLOSING_CHARS)
    if punctuation == "." and _is_abbreviation(text, index):
        # Dotted acronyms such as U.S. can still end a sentence.
        if _dotted_acronym_ends_sentence(text, index, position):
            return position
        return None
    return position


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return trimmed (start, end) offsets for each sentence in the text.

    Rules:
        - Sentences end at . ! or ? followed by whitespace or end of text.
        - Closing quotes and brackets stay with the sentence.
        - Full stops in common abbreviations (Dr., e.g., etc.) and in dotted
          abbreviations (U.S.) do not end a sentence.
        - A dotted acronym such as U.S. or U.K. ends a sentence when the next
          word is a common sentence starter (he, the, next, ...). This is a
          heuristic; "U.S. Army" stays one sentence.
        - Decimal numbers such as 3.14 do not end a sentence, because no
          whitespace follows the full stop.
        - Line breaks also end a sentence, so multiline text is split
          line by line.
    """
    spans: list[tuple[int, int]] = []
    length = len(text)
    start = 0
    index = 0

    while index < length:
        char = text[index]

        if char == "\n":
            trimmed = trim_span(text, start, index)
            if trimmed is not None:
                spans.append(trimmed)
            start = index + 1
            index += 1
            continue

        if char in ".!?":
            boundary = _find_sentence_boundary(text, index)
            if boundary is not None:
                trimmed = trim_span(text, start, boundary)
                if trimmed is not None:
                    spans.append(trimmed)
                start = boundary
                index = boundary
                continue

        index += 1

    trimmed = trim_span(text, start, length)
    if trimmed is not None:
        spans.append(trimmed)

    return spans


class SemanticChunker(BaseChunker):
    """Split text where sentence-to-sentence similarity drops.

    Args:
        chunk_size: Maximum characters per chunk.
        overlap: Maximum characters repeated between chunks.
        similarity_threshold: Similarity value in [-1, 1]. A new group
            starts when similarity is below this value. None means the
            threshold is found from the data with boundary_percentile.
        boundary_percentile: Percentile (0-100) used when
            similarity_threshold is None.
        embedder: Optional embedder object. Default uses
            create_sentence_embedder("auto"): neural if available,
            lexical fallback otherwise.
        backend: Passed to create_sentence_embedder when embedder is None.
            Use "lexical" to force the NumPy fallback, "onnx" or
            "sentence_transformers" for a neural backend.
    """

    strategy_name = "semantic"

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        similarity_threshold: float | None = None,
        boundary_percentile: float = DEFAULT_BOUNDARY_PERCENTILE,
        embedder: BaseSentenceEmbedder | None = None,
        backend: str = "auto",
    ):
        super().__init__(chunk_size=chunk_size, overlap=overlap)

        if similarity_threshold is not None:
            if isinstance(similarity_threshold, bool) or not isinstance(
                similarity_threshold, (int, float)
            ):
                raise ValueError("similarity_threshold must be a number or None")
            if not -1.0 <= similarity_threshold <= 1.0:
                raise ValueError("similarity_threshold must be between -1 and 1")

        if isinstance(boundary_percentile, bool) or not isinstance(
            boundary_percentile, (int, float)
        ):
            raise ValueError("boundary_percentile must be a number")
        if not 0.0 <= boundary_percentile <= 100.0:
            raise ValueError("boundary_percentile must be between 0 and 100")

        self.similarity_threshold = similarity_threshold
        self.boundary_percentile = float(boundary_percentile)
        self._embedder = embedder
        self._backend = backend

        # Information from the last chunking call, useful for inspection.
        self.last_similarities: list[float] = []
        self.last_threshold: float | None = None

    @property
    def embedder(self) -> BaseSentenceEmbedder:
        """The active embedder. Created on first use to save startup time."""
        if self._embedder is None:
            self._embedder = create_sentence_embedder(self._backend)
        return self._embedder

    def _record_backend(self) -> None:
        """Store backend name and strategy label for the active embedder."""
        embedder = self.embedder
        self.backend_name = embedder.name
        if embedder.is_neural:
            self._strategy_label = "semantic chunking (neural sentence embeddings)"
        else:
            self._strategy_label = (
                "lexical sentence-similarity chunking (not neural)"
            )

    def _group_sentences(
        self, text: str, sentences: list[tuple[int, int]]
    ) -> list[tuple[int, int]]:
        """Join neighbouring sentences into topic groups."""
        self._record_backend()
        embedder = self.embedder

        sentence_texts = [text[start:end] for start, end in sentences]
        vectors = embedder.embed(sentence_texts)
        similarities = consecutive_cosine_similarities(np.asarray(vectors))

        if self.similarity_threshold is None:
            threshold = float(
                np.percentile(similarities, self.boundary_percentile)
            )
        else:
            threshold = float(self.similarity_threshold)

        self.last_similarities = [float(value) for value in similarities]
        self.last_threshold = threshold

        groups: list[tuple[int, int]] = []
        group_start, group_end = sentences[0]

        for index in range(1, len(sentences)):
            sentence_start, sentence_end = sentences[index]
            if similarities[index - 1] < threshold:
                # Topic change: close the current group.
                groups.append((group_start, group_end))
                group_start, group_end = sentence_start, sentence_end
            else:
                group_end = sentence_end

        groups.append((group_start, group_end))
        return groups

    def _build_spans(self, text: str) -> list[tuple[int, int]]:
        sentences = split_sentences(text)
        if not sentences:
            return []

        if len(sentences) == 1:
            # No similarity to measure; just respect chunk_size.
            groups = sentences
            self._record_backend()
        else:
            groups = self._group_sentences(text, sentences)

        # Long groups are split by words and character count.
        pieces: list[tuple[int, int]] = []
        for group_start, group_end in groups:
            if group_end - group_start <= self.chunk_size:
                pieces.append((group_start, group_end))
            else:
                pieces.extend(
                    hard_split_span(text, group_start, group_end, self.chunk_size)
                )

        return pack_spans(text, pieces, self.chunk_size, self.overlap)


# Friendly aliases used in the rest of the project.
__all__ = ["SemanticChunker", "split_sentences", "DEFAULT_CHUNK_SIZE", "DEFAULT_OVERLAP"]
