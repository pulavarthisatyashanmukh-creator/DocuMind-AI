"""Document Summarization tool (offline extractive).

Reuses existing document chunks and the existing sentence splitter. It removes
duplicate sentences, preserves document order and returns source citations.
The summary is extractive text from the documents and is not LLM-generated.
"""

import re
from collections import Counter

from documind.agent.base import (
    MissingDocumentsError,
    TOOL_SUMMARIZE,
    ToolError,
    ToolResult,
)
from documind.chunking.semantic import split_sentences
from documind.generation.extractive import tokenize_terms

MIN_SENTENCES = 1
MAX_SENTENCES = 20
DEFAULT_MAX_SENTENCES = 5


def validate_arguments(arguments: dict) -> dict:
    strategy = arguments.get("strategy", "")
    if strategy is None:
        strategy = ""
    if not isinstance(strategy, str):
        raise ToolError("strategy must be a strategy name.")
    source = arguments.get("source")
    if source is not None:
        if not isinstance(source, str):
            raise ToolError("source must be a document name.")
        source = source.strip()
        if not source or source.lower() == "all":
            source = None
        elif len(source) > 200:
            raise ToolError("source name is too long.")
    max_sentences = arguments.get("max_sentences", DEFAULT_MAX_SENTENCES)
    if isinstance(max_sentences, bool) or not isinstance(max_sentences, int):
        raise ToolError("max_sentences must be an integer between 1 and 20.")
    if max_sentences < MIN_SENTENCES or max_sentences > MAX_SENTENCES:
        raise ToolError("max_sentences must be between 1 and 20.")
    return {
        "strategy": strategy.strip().lower(),
        "source": source,
        "max_sentences": max_sentences,
    }


def _normalize_sentence(text: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.lower()).split())


def _resolve_strategy(pipeline, strategy: str) -> tuple[str, object]:
    strategies = list(pipeline.strategies)
    if not strategies:
        raise MissingDocumentsError(
            "No documents are indexed in this session. Process documents in "
            "Document Ingestion before using the Document Summarization tool."
        )
    chosen = strategy or strategies[0]
    if chosen not in strategies:
        raise ToolError(
            f"No index for strategy '{chosen}'. Indexed strategies: "
            + ", ".join(strategies)
        )
    return chosen, pipeline.get_index(chosen)


def _resolve_source(chunks, source: str | None) -> str | None:
    if source is None:
        return None
    available = sorted({chunk.source for chunk in chunks})
    if source in available:
        return source
    lowered = {name.lower(): name for name in available}
    if source.lower() in lowered:
        return lowered[source.lower()]
    raise ToolError(
        f"Document '{source}' is not in this collection. Available documents: "
        + (", ".join(available) if available else "none")
    )


def _collect_sentences(chunks):
    entries = []
    seen = set()
    for chunk in chunks:
        positions = split_sentences(chunk.text)
        if not positions:
            positions = [(0, len(chunk.text))]
        for start, end in positions:
            sentence = chunk.text[start:end].strip()
            if not sentence:
                continue
            key = _normalize_sentence(sentence)
            if not key or key in seen:
                continue
            seen.add(key)
            trimmed_start = start
            while trimmed_start < end and chunk.text[trimmed_start].isspace():
                trimmed_start += 1
            trimmed_end = end
            while trimmed_end > trimmed_start and chunk.text[trimmed_end - 1].isspace():
                trimmed_end -= 1
            entries.append(
                {
                    "order": len(entries),
                    "sentence": sentence,
                    "key": key,
                    "citation": chunk.citation,
                    "source": chunk.source,
                    "page_number": chunk.page_number,
                    "chunk_id": chunk.chunk_id,
                    "start_char": chunk.start_char + trimmed_start,
                    "end_char": chunk.start_char + trimmed_end,
                }
            )
    return entries


def extractive_summary(chunks, max_sentences: int = DEFAULT_MAX_SENTENCES) -> list[dict]:
    """Select unique sentences with high term frequency, in document order."""
    entries = _collect_sentences(chunks)
    if not entries:
        return []
    frequencies = Counter()
    entry_terms = []
    for entry in entries:
        terms = tokenize_terms(entry["sentence"])
        entry_terms.append(terms)
        frequencies.update(terms)
    scored = []
    for entry, terms in zip(entries, entry_terms):
        if terms:
            score = sum(frequencies[term] for term in terms) / (len(terms) ** 0.5)
        else:
            score = 0.0
        entry["score"] = round(float(score), 6)
        scored.append(entry)
    ranked = sorted(scored, key=lambda item: (-item["score"], item["order"]))
    selected = ranked[:max_sentences]
    selected.sort(key=lambda item: item["order"])
    return selected


def execute(arguments: dict, context: dict) -> ToolResult:
    pipeline = context.get("pipeline")
    if pipeline is None:
        raise MissingDocumentsError(
            "No documents are indexed in this session. Process documents in "
            "Document Ingestion before using the Document Summarization tool."
        )
    strategy, indexed = _resolve_strategy(pipeline, arguments["strategy"])
    chunks = list(indexed.chunks)
    available_sources = sorted({chunk.source for chunk in chunks})
    source_filter = _resolve_source(chunks, arguments["source"])
    if source_filter is not None:
        chunks = [chunk for chunk in chunks if chunk.source == source_filter]
    if not chunks:
        raise ToolError(
            "No document chunks are available for this summary. Process "
            "documents in Document Ingestion first."
        )
    selected = extractive_summary(chunks, max_sentences=arguments["max_sentences"])
    if not selected:
        raise ToolError("No sentences are available to summarize in these documents.")

    summary_rows = []
    sources = []
    lines = []
    for index, entry in enumerate(selected, start=1):
        row = {
            "index": index,
            "sentence": entry["sentence"],
            "citation": entry["citation"],
            "source": entry["source"],
            "page_number": entry["page_number"],
            "chunk_id": entry["chunk_id"],
            "start_char": entry["start_char"],
            "end_char": entry["end_char"],
            "score": entry["score"],
        }
        summary_rows.append(row)
        sources.append(
            {
                "index": index,
                "citation": entry["citation"],
                "source": entry["source"],
                "page_number": entry["page_number"],
                "chunk_id": entry["chunk_id"],
                "start_char": entry["start_char"],
                "end_char": entry["end_char"],
            }
        )
        lines.append(f"{index}. {entry['sentence']} [{entry['citation']}]")

    return ToolResult(
        tool=TOOL_SUMMARIZE,
        answer_text="\n".join(lines),
        message=(
            "Extractive summary: selected sentences from existing document "
            "chunks. Duplicate sentences are removed and document order is "
            "kept. This is not LLM-generated text."
        ),
        mode_label="Extractive summarization (offline, not LLM-generated)",
        data={
            "summary_mode": "extractive",
            "summary_label": "Extractive summary · not LLM-generated",
            "strategy": strategy,
            "strategy_label": getattr(indexed, "strategy_label", strategy),
            "source_filter": source_filter,
            "available_sources": available_sources,
            "max_sentences": arguments["max_sentences"],
            "sentence_count": len(summary_rows),
            "summary_sentences": summary_rows,
            "note": (
                "Offline extractive summarization from existing chunks. "
                "No language model was used to write this summary."
            ),
        },
        sources=sources,
    )


__all__ = [
    "DEFAULT_MAX_SENTENCES",
    "MAX_SENTENCES",
    "MIN_SENTENCES",
    "execute",
    "extractive_summary",
    "validate_arguments",
]
