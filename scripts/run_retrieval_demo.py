"""Phase 4 demo: end-to-end retrieval on the sample documents.

Run from the project root:

    .venv/Scripts/python.exe -m scripts.run_retrieval_demo

It loads the sample documents, builds one vector index per chunking strategy
with the active embedding backend, and answers several questions. All printed
numbers are real measurements from this run.
"""

import time

from documind.config import SAMPLE_DOCS_DIR
from documind.embeddings import EmbeddingModel
from documind.ingestion.loaders import load_directory
from documind.pipeline import RAGPipeline, SUPPORTED_STRATEGIES

QUERIES = [
    "What is Python used for?",
    "What is artificial intelligence?",
    "What is machine learning?",
    "What is retrieval augmented generation?",
    "How can a system find useful text pieces and give them to a language model?",
]


def short(text: str, limit: int = 150) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def main() -> None:
    t0 = time.perf_counter()
    docs = load_directory(SAMPLE_DOCS_DIR, skip_errors=False)
    load_seconds = time.perf_counter() - t0

    model = EmbeddingModel(backend="auto")
    print(f"Documents: {len(docs)} (load {load_seconds:.4f}s)")
    print(f"Embedding backend: {model.name}")
    print(f"Embedding config: {model.config.to_dict()}")
    print(f"Model initialization: {model.initialization_seconds:.4f}s")
    print()

    pipeline = RAGPipeline(embedding_model=model, store_backend="auto")
    for strategy in SUPPORTED_STRATEGIES:
        indexed = pipeline.index_documents(docs, strategy=strategy)
        stats = indexed.chunking_stats
        print(
            f"[{strategy}] chunks={stats.total_chunks} avg={stats.average_chunk_size:.2f} "
            f"min={stats.min_chunk_size} max={stats.max_chunk_size} "
            f"store={indexed.store.backend_name} "
            f"timings={indexed.timings()}"
        )
        print(f"  label: {indexed.strategy_label}")
    print()

    for query in QUERIES:
        print("=" * 78)
        print("QUERY:", query)
        for strategy in SUPPORTED_STRATEGIES:
            response = pipeline.search(query, strategy, top_k=3)
            print(
                f"  [{strategy}] store={response.vector_store_backend} "
                f"query_embed={response.query_embedding_seconds * 1000:.2f}ms "
                f"search={response.search_seconds * 1000:.2f}ms"
            )
            for result in response.results[:2]:
                chunk = result.chunk
                print(
                    f"    #{result.rank} score={result.score:.4f} "
                    f"source={chunk.source} page={chunk.page_number} "
                    f"id={chunk.chunk_id} chars={chunk.start_char}:{chunk.end_char}"
                )
                print(f"       {short(chunk.text)}")


if __name__ == "__main__":
    main()
