"""Chunking strategies for DocuMind AI."""

from documind.chunking.base import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    BaseChunker,
    Chunk,
    ChunkingResult,
    ChunkingStats,
)
from documind.chunking.fixed_size import FixedSizeChunker
from documind.chunking.recursive import RecursiveChunker
from documind.chunking.semantic import SemanticChunker

__all__ = [
    "BaseChunker",
    "Chunk",
    "ChunkingResult",
    "ChunkingStats",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_OVERLAP",
    "FixedSizeChunker",
    "RecursiveChunker",
    "SemanticChunker",
]
