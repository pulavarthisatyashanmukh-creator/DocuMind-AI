"""BM25 keyword retrieval with Python and NumPy.

The index is built once from the chunks of one chunking strategy and reused
for every query. BM25 scores are unbounded. They are not cosine similarities
and must not be compared with them or used with a cosine threshold.

Formula (per query term, summed over query terms):
    idf = ln(1 + (N - df + 0.5) / (df + 0.5))
    score = idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))
Defaults: k1 = 1.5, b = 0.75.
"""

import math
import re

import numpy as np

from documind.retrieval.base import DEFAULT_BM25_B, DEFAULT_BM25_K1
from documind.vectorstore.base import SearchResult

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Split text into lower-case word tokens."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return _TOKEN_PATTERN.findall(text.lower())


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    return top_k


class BM25Index:
    """BM25 index over a list of chunks. Empty indexes are allowed."""

    def __init__(
        self,
        chunks,
        k1: float = DEFAULT_BM25_K1,
        b: float = DEFAULT_BM25_B,
    ):
        if isinstance(k1, bool) or not isinstance(k1, (int, float)):
            raise ValueError("k1 must be a positive number")
        if isinstance(b, bool) or not isinstance(b, (int, float)):
            raise ValueError("b must be a number between 0 and 1")
        if not math.isfinite(float(k1)) or float(k1) <= 0.0:
            raise ValueError("k1 must be a positive number")
        if not math.isfinite(float(b)) or not 0.0 <= float(b) <= 1.0:
            raise ValueError("b must be a number between 0 and 1")

        self.chunks = list(chunks)
        self.k1 = float(k1)
        self.b = float(b)
        self._term_frequencies: list[dict[str, int]] = []
        self._doc_lengths = np.zeros(len(self.chunks), dtype=np.float64)
        self._postings: dict[str, list[int]] = {}

        for position, chunk in enumerate(self.chunks):
            tokens = tokenize(chunk.text)
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self._term_frequencies.append(counts)
            self._doc_lengths[position] = float(len(tokens))
            for term in counts:
                self._postings.setdefault(term, []).append(position)

        self._average_length = (
            float(self._doc_lengths.mean()) if self.chunks else 0.0
        )

    @property
    def document_count(self) -> int:
        return len(self.chunks)

    @property
    def average_document_length(self) -> float:
        return self._average_length

    def idf(self, term: str) -> float:
        """Inverse document frequency of one term (0 for missing terms)."""
        count = len(self._postings.get(term, ()))
        total = self.document_count
        if count == 0 or total == 0:
            return 0.0
        return float(math.log(1.0 + (total - count + 0.5) / (count + 0.5)))

    def scores(self, query: str) -> np.ndarray:
        """Return one BM25 score per chunk. Missing terms add zero."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        result = np.zeros(self.document_count, dtype=np.float64)
        terms = tokenize(query)
        if not terms or self.document_count == 0 or self._average_length <= 0.0:
            return result

        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self.idf(term)
            if idf == 0.0:
                continue
            for position in postings:
                term_frequency = float(self._term_frequencies[position][term])
                doc_length = float(self._doc_lengths[position])
                denominator = term_frequency + self.k1 * (
                    1.0 - self.b + self.b * doc_length / self._average_length
                )
                result[position] += (
                    idf * term_frequency * (self.k1 + 1.0) / denominator
                )
        return result

    def ranked_indices(self, query: str, limit: int) -> list[int]:
        """Chunk positions with a positive score, best first."""
        _validate_top_k(limit)
        values = self.scores(query)
        if values.size == 0:
            return []
        order = sorted(
            range(values.size), key=lambda index: (-float(values[index]), index)
        )
        ranked: list[int] = []
        for index in order:
            if float(values[index]) <= 0.0:
                break
            ranked.append(index)
            if len(ranked) >= limit:
                break
        return ranked

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """Return matching chunks ranked by BM25 score.

        An empty query, missing terms or an empty index return an empty list.
        """
        _validate_top_k(top_k)
        values = self.scores(query)
        if values.size == 0:
            return []
        results: list[SearchResult] = []
        for index in self.ranked_indices(query, values.size):
            results.append(
                SearchResult(
                    chunk=self.chunks[index],
                    score=float(values[index]),
                    rank=len(results) + 1,
                )
            )
            if len(results) >= top_k:
                break
        return results


def bm25_search(query: str, chunks, top_k: int = 5) -> list[SearchResult]:
    """Build a BM25 index for chunks and run one query (convenience helper)."""
    return BM25Index(chunks).search(query, top_k=top_k)


__all__ = ["BM25Index", "bm25_search", "tokenize"]
