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
from documind.retrieval import (
    DEFAULT_MMR_LAMBDA,
    DEFAULT_RETRIEVAL_METHOD,
    DEFAULT_RRF_K,
    BM25Index,
    mmr_select,
    rrf_fuse,
    score_label_for,
    validate_mmr_lambda,
    validate_retrieval_method,
    RETRIEVAL_METHOD_LABELS,
)
from documind.vectorstore import (
    BaseVectorStore,
    SearchResult,
    create_vector_store,
    load_vector_store,
)

SUPPORTED_STRATEGIES = ("fixed", "recursive", "semantic")
# Candidate pool multiplier for hybrid and MMR retrieval.
RETRIEVAL_CANDIDATE_MULTIPLIER = 4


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
    retrieval_method: str = DEFAULT_RETRIEVAL_METHOD
    retrieval_method_label: str = "Semantic search"
    score_label: str = "Cosine similarity (higher is better, range -1 to 1)"
    mmr_lambda: float | None = None

    def to_dict(self) -> dict:
        return {
            "query": self.query,
            "strategy": self.strategy,
            "strategy_label": self.strategy_label,
            "embedding_backend": self.embedding_backend,
            "embedding_id": self.embedding_id,
            "vector_store_backend": self.vector_store_backend,
            "retrieval_method": self.retrieval_method,
            "retrieval_method_label": self.retrieval_method_label,
            "score_label": self.score_label,
            "mmr_lambda": self.mmr_lambda,
            "query_embedding_seconds": round(self.query_embedding_seconds, 4),
            "search_seconds": round(self.search_seconds, 4),
            "results": [
                {
                    "rank": result.rank,
                    "score": round(result.score, 4),
                    "score_label": self.score_label,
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
        # BM25 keyword indexes built once per chunking strategy and reused.
        self._bm25_indexes: dict[str, BM25Index] = {}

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
        self._bm25_indexes.pop(name, None)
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
        self._bm25_indexes.pop(name, None)
        return indexed

    def get_bm25_index(self, strategy: str) -> BM25Index:
        """Return the cached BM25 index for a strategy, built once."""
        indexed = self.get_index(strategy)
        name = indexed.strategy
        if name not in self._bm25_indexes:
            self._bm25_indexes[name] = BM25Index(indexed.chunks)
        return self._bm25_indexes[name]

    @staticmethod
    def _chunk_positions(indexed: IndexedStrategy) -> dict[str, int]:
        return {chunk.chunk_id: position for position, chunk in enumerate(indexed.chunks)}

    def _hybrid_results(
        self,
        indexed: IndexedStrategy,
        query_text: str,
        query_vector,
        top_k: int,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> list[SearchResult]:
        """Fuse semantic and BM25 rankings with equal-weight RRF."""
        total = len(indexed.chunks)
        if total == 0:
            return []
        candidate_k = min(
            total, max(top_k * RETRIEVAL_CANDIDATE_MULTIPLIER, top_k)
        )
        positions = self._chunk_positions(indexed)
        semantic = indexed.store.search(query_vector, top_k=candidate_k)
        semantic_ranking = [
            positions[result.chunk.chunk_id]
            for result in semantic
            if result.chunk.chunk_id in positions
        ]
        bm25_ranking = self.get_bm25_index(indexed.strategy).ranked_indices(
            query_text, limit=candidate_k
        )
        fused = rrf_fuse(
            [semantic_ranking, bm25_ranking],
            k=rrf_k,
            weights=[1.0, 1.0],
        )
        results: list[SearchResult] = []
        for rank, (position, score) in enumerate(fused[:top_k], start=1):
            results.append(
                SearchResult(
                    chunk=indexed.chunks[position],
                    score=float(score),
                    rank=rank,
                )
            )
        return results

    def _mmr_results(
        self,
        indexed: IndexedStrategy,
        query_vector,
        top_k: int,
        mmr_lambda: float,
    ) -> list[SearchResult]:
        """Re-rank a semantic candidate pool with greedy MMR."""
        total = len(indexed.chunks)
        if total == 0:
            return []
        candidate_k = min(
            total, max(top_k * RETRIEVAL_CANDIDATE_MULTIPLIER, top_k)
        )
        positions = self._chunk_positions(indexed)
        candidates = indexed.store.search(query_vector, top_k=candidate_k)
        candidate_positions = [
            positions[result.chunk.chunk_id]
            for result in candidates
            if result.chunk.chunk_id in positions
        ]
        if not candidate_positions:
            return []
        candidate_vectors = indexed.store.vectors[candidate_positions]
        selected = mmr_select(
            query_vector,
            candidate_vectors,
            top_k=top_k,
            lambda_=mmr_lambda,
        )
        results: list[SearchResult] = []
        for rank, (local_position, score) in enumerate(selected, start=1):
            chunk_position = candidate_positions[local_position]
            results.append(
                SearchResult(
                    chunk=indexed.chunks[chunk_position],
                    score=float(score),
                    rank=rank,
                )
            )
        return results

    def search(
        self,
        query: str,
        strategy: str,
        top_k: int = 5,
        method: str = DEFAULT_RETRIEVAL_METHOD,
        mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    ) -> SearchResponse:
        """Return ranked chunks for one strategy and one retrieval method.

        Methods: semantic (default), bm25, hybrid (RRF) and mmr. The default
        is semantic search, so existing callers keep their current behavior.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        method_name = validate_retrieval_method(method)
        lambda_value = validate_mmr_lambda(mmr_lambda)
        indexed = self.get_index(strategy)
        query_text = query.strip()

        # BM25 needs no query embedding. The other methods reuse the existing
        # query embedder.
        query_vector = None
        query_embedding_seconds = 0.0
        if method_name in ("semantic", "hybrid", "mmr"):
            start = time.perf_counter()
            query_vector = self.embedding_model.embed_query(query_text)
            query_embedding_seconds = time.perf_counter() - start

        start = time.perf_counter()
        if method_name == "semantic":
            results = indexed.store.search(query_vector, top_k=top_k)
        elif method_name == "bm25":
            results = self.get_bm25_index(indexed.strategy).search(
                query_text, top_k=top_k
            )
        elif method_name == "hybrid":
            results = self._hybrid_results(
                indexed, query_text, query_vector, top_k
            )
        else:
            results = self._mmr_results(
                indexed, query_vector, top_k, lambda_value
            )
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
            retrieval_method=method_name,
            retrieval_method_label=RETRIEVAL_METHOD_LABELS[method_name],
            score_label=score_label_for(method_name, lambda_value),
            mmr_lambda=lambda_value if method_name == "mmr" else None,
        )

    def search_all(
        self,
        query: str,
        top_k: int = 5,
        method: str = DEFAULT_RETRIEVAL_METHOD,
        mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    ) -> dict[str, SearchResponse]:
        """Run the same query against every indexed strategy."""
        return {
            strategy: self.search(
                query,
                strategy,
                top_k=top_k,
                method=method,
                mmr_lambda=mmr_lambda,
            )
            for strategy in self._indexes
        }


__all__ = [
    "IndexedStrategy",
    "RAGPipeline",
    "RETRIEVAL_CANDIDATE_MULTIPLIER",
    "SUPPORTED_STRATEGIES",
    "SearchResponse",
    "build_chunker",
    "chunking_config_for",
]
