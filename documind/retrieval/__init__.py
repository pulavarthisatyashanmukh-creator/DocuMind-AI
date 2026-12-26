"""Retrieval methods for DocuMind AI (Week 2).

Four retrieval pipelines reuse the existing chunk indexes and embeddings:

    - semantic : ONNX query embedding + FAISS (or NumPy) cosine search.
    - bm25     : keyword ranking with BM25 (k1=1.5, b=0.75), Python + NumPy.
    - hybrid   : Reciprocal Rank Fusion (RRF) of semantic and BM25 rankings.
    - mmr      : Maximal Marginal Relevance over existing chunk vectors.

Each method has its own score scale. The score label from this package tells
the user what the score means. Cosine similarity thresholds are valid for
semantic retrieval only.
"""

from documind.retrieval.base import (
    DEFAULT_BM25_B,
    DEFAULT_BM25_K1,
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RETRIEVAL_METHOD,
    DEFAULT_RRF_K,
    RETRIEVAL_METHODS,
    RETRIEVAL_METHOD_LABELS,
    score_label_for,
    validate_mmr_lambda,
    validate_retrieval_method,
)
from documind.retrieval.bm25 import BM25Index, bm25_search, tokenize
from documind.retrieval.hybrid import rrf_fuse
from documind.retrieval.mmr import mmr_select

__all__ = [
    "BM25Index",
    "DEFAULT_BM25_B",
    "DEFAULT_BM25_K1",
    "DEFAULT_MMR_LAMBDA",
    "DEFAULT_RETRIEVAL_METHOD",
    "DEFAULT_RRF_K",
    "RETRIEVAL_METHODS",
    "RETRIEVAL_METHOD_LABELS",
    "bm25_search",
    "mmr_select",
    "rrf_fuse",
    "score_label_for",
    "tokenize",
    "validate_mmr_lambda",
    "validate_retrieval_method",
]
