"""End-to-end retrieval pipeline for DocuMind AI (Phase 4).

Document loading -> text preprocessing -> chunking -> embedding generation
-> vector indexing -> query embedding -> similarity search -> ranked chunks
with source citations.

One RAGPipeline keeps one vector index per chunking strategy. Indexes are
built once and reused for every query.
"""

import time
from dataclasses import dataclass, field

from documind.chunking import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_OVERLAP,
    BaseChunker,
    Chunk,
    FixedSizeChunker,
    RecursiveChunker,
    SemanticChunker,
)
from documind.chunking.base import ChunkingStats
from documind.embeddings.embedder import EmbeddingModel, get_embedding_model
from documind.models import Document
from documind.vectorstore import (
    BaseVectorStore,
    SearchResult,
    create_vector_store,
    load_vector_store,
)

SUPPORTED_STRATEGIES = ("fixed", "recursive", "semantic")


def _directory_size_bytes(folder) -> int:
    """Return the total size of all files in an index folder, in bytes."""
    try:
        from pathlib import Path

        path = Path(folder)
        if not path.is_dir():
            return 0
        return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    except OSError:
        return 0


def chunking_config_for(chunker: BaseChunker) -> dict:
    """Chunking configuration saved next to each vector index."""
    return {
        "strategy": chunker.strategy_name,
        "chunk_size": chunker.chunk_size,
        "overlap": chunker.overlap,
    }


def build_chunker(
    strategy: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
    embedder=None,
) -> BaseChunker:
    """Create a chunker for a strategy name.

    The semantic chunker uses the same embedder as the pipeline, so chunk
    boundaries and vector index use one embedding configuration.
    """
    name = (strategy or "").lower().strip()
    if name == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
    if name == "recursive":
        return RecursiveChunker(chunk_size=chunk_size, overlap=overlap)
    if name == "semantic":
        return SemanticChunker(
            chunk_size=chunk_size, overlap=overlap, embedder=embedder
        )
    raise ValueError(
        f"Unknown chunking strategy '{strategy}'. "
        f"Use one of: {', '.join(SUPPORTED_STRATEGIES)}"
    )


@dataclass
class IndexedStrategy:
    """One chunking strategy with its chunks and vector index."""

    strategy: str
    chunker: BaseChunker
    chunks: list[Chunk]
    store: BaseVectorStore
    chunking_stats: ChunkingStats | None = None
    chunking_seconds: float = 0.0
    embedding_seconds: float = 0.0
    index_build_seconds: float = 0.0
    index_save_seconds: float = 0.0
    index_storage_bytes: int | None = None

    @property
    def strategy_label(self) -> str:
        return getattr(self.chunker, "strategy_label", self.strategy)

    def timings(self) -> dict:
        """Measured timings for indexing this strategy."""
        return {
            "chunking_seconds": round(self.chunking_seconds, 4),
            "embedding_seconds": round(self.embedding_seconds, 4),
            "index_build_seconds": round(self.index_build_seconds, 4),
            "index_save_seconds": round(self.index_save_seconds, 4),
        }


@dataclass
class SearchResponse:
    """Retrieval result for one query on one strategy."""

    query: str
    strategy: str
    strategy_label: str
    results: list[SearchResult]
    query_embedding_seconds: float
    search_seconds: float
    embedding_backend: str
    embedding_id: str
    vector_store_backend: str

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "strategy": self.strategy,
            "strategy_label": self.strategy_label,
            "embedding_backend": self.embedding_backend,
            "embedding_id": self.embedding_id,
            "vector_store_backend": self.vector_store_backend,
            "query_embedding_seconds": round(self.query_embedding_seconds, 4),
            "search_seconds": round(self.search_seconds, 4),
            "results": [
                {
                    "rank": result.rank,
                    "score": round(result.score, 4),
                    "chunk_id": result.chunk.chunk_id,
                    "source": result.chunk.source,
                    "page_number": result.chunk.page_number,
                    "citation": result.chunk.citation,
                    "start_char": result.chunk.start_char,
                    "end_char": result.chunk.end_char,
                    "strategy": result.chunk.strategy,
                    "text": result.chunk.text,
                }
                for result in self.results
            ],
        }


class RAGPipeline:
    """Build vector indexes per chunking strategy and search them."""

    def __init__(
        self,
        embedding_model: EmbeddingModel | None = None,
        backend: str = "auto",
        store_backend: str = "auto",
    ):
        self.embedding_model = embedding_model or get_embedding_model(backend=backend)
        self.store_backend = store_backend
        self._indexes: dict[str, IndexedStrategy] = {}

    @property
    def strategies(self) -> list[str]:
        return list(self._indexes)

    def get_index(self, strategy: str) -> IndexedStrategy:
        if strategy not in self._indexes:
            raise KeyError(
                f"No index for strategy '{strategy}'. "
                f"Indexed strategies: {self.strategies}"
            )
        return self._indexes[strategy]

    def index_documents(
        self,
        documents,
        strategy: str = "fixed",
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        store_backend: str | None = None,
        persist_dir=None,
    ) -> IndexedStrategy:
        """Chunk, embed and index documents for one strategy."""
        docs = list(documents)
        chunker = build_chunker(
            strategy,
            chunk_size=chunk_size,
            overlap=overlap,
            embedder=self.embedding_model.embedder,
        )
        name = chunker.strategy_name

        start = time.perf_counter()
        chunking_result = chunker.chunk_documents(docs)
        chunking_seconds = time.perf_counter() - start

        start = time.perf_counter()
        vectors = self.embedding_model.embed_chunks(chunking_result.chunks)
        embedding_seconds = time.perf_counter() - start

        start = time.perf_counter()
        store = create_vector_store(
            vectors,
            chunking_result.chunks,
            embedding_config=self.embedding_model.config.to_dict(),
            chunking_config=chunking_config_for(chunker),
            backend=store_backend or self.store_backend,
            dimension=self.embedding_model.dimension,
        )
        index_build_seconds = time.perf_counter() - start

        index_save_seconds = 0.0
        index_storage_bytes = None
        if persist_dir is not None:
            start = time.perf_counter()
            folder = store.save(f"{persist_dir}/{name}")
            index_save_seconds = time.perf_counter() - start
            index_storage_bytes = _directory_size_bytes(folder)

        indexed = IndexedStrategy(
            strategy=name,
            chunker=chunker,
            chunks=chunking_result.chunks,
            store=store,
            chunking_stats=chunking_result.stats,
            chunking_seconds=chunking_seconds,
            embedding_seconds=embedding_seconds,
            index_build_seconds=index_build_seconds,
            index_save_seconds=index_save_seconds,
            index_storage_bytes=index_storage_bytes,
        )
        self._indexes[name] = indexed
        return indexed

    def index_all_strategies(
        self,
        documents,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        overlap: int = DEFAULT_OVERLAP,
        store_backend: str | None = None,
        persist_dir=None,
    ) -> dict[str, IndexedStrategy]:
        """Build one index for each supported chunking strategy."""
        docs = list(documents)
        result: dict[str, IndexedStrategy] = {}
        for strategy in SUPPORTED_STRATEGIES:
            result[strategy] = self.index_documents(
                docs,
                strategy=strategy,
                chunk_size=chunk_size,
                overlap=overlap,
                store_backend=store_backend,
                persist_dir=persist_dir,
            )
        return result

    def load_index(self, directory, strategy: str | None = None) -> IndexedStrategy:
        """Load a saved index after checking embedding compatibility.

        The chunking settings stored in the index are used to rebuild the
        chunker, so queries keep the same strategy metadata.
        """
        store = load_vector_store(
            directory,
            backend="auto",
            expected_embedding_config=self.embedding_model.config.to_dict(),
            expected_dimension=self.embedding_model.dimension,
        )
        config = store.chunking_config
        name = strategy or str(config.get("strategy", "unknown"))
        chunker = build_chunker(
            name,
            chunk_size=int(config.get("chunk_size", DEFAULT_CHUNK_SIZE)),
            overlap=int(config.get("overlap", DEFAULT_OVERLAP)),
            embedder=self.embedding_model.embedder,
        )
        folder = directory if hasattr(directory, "is_dir") else None
        if folder is None:
            from pathlib import Path

            folder = Path(directory)
        indexed = IndexedStrategy(
            strategy=name,
            chunker=chunker,
            chunks=store.chunks,
            store=store,
            index_storage_bytes=_directory_size_bytes(folder),
        )
        self._indexes[name] = indexed
        return indexed

    def search(self, query: str, strategy: str, top_k: int = 5) -> SearchResponse:
        """Embed the query and return ranked chunks for one strategy."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        indexed = self.get_index(strategy)

        start = time.perf_counter()
        query_vector = self.embedding_model.embed_query(query)
        query_embedding_seconds = time.perf_counter() - start

        start = time.perf_counter()
        results = indexed.store.search(query_vector, top_k=top_k)
        search_seconds = time.perf_counter() - start

        return SearchResponse(
            query=query,
            strategy=strategy,
            strategy_label=indexed.strategy_label,
            results=results,
            query_embedding_seconds=query_embedding_seconds,
            search_seconds=search_seconds,
            embedding_backend=self.embedding_model.name,
            embedding_id=self.embedding_model.config.embedding_id,
            vector_store_backend=indexed.store.backend_name,
        )

    def search_all(self, query: str, top_k: int = 5) -> dict[str, SearchResponse]:
        """Run the same query against every indexed strategy."""
        return {
            strategy: self.search(query, strategy, top_k=top_k)
            for strategy in self._indexes
        }


__all__ = [
    "IndexedStrategy",
    "RAGPipeline",
    "SUPPORTED_STRATEGIES",
    "SearchResponse",
    "build_chunker",
    "chunking_config_for",
]
