"""Strategy-independent evidence matching.

A retrieved chunk is relevant to a question when it covers enough of the
verified evidence passage. Matching uses the character span of the evidence
in the original document, so it does not depend on chunk IDs, chunk text or
the chunking strategy.
"""

from typing import Sequence

DEFAULT_OVERLAP_THRESHOLD = 0.5


def normalize_with_index(text: str) -> tuple[str, list[int]]:
    """Collapse whitespace and lower-case text, keeping original offsets.

    Returns:
        (normalized, index_map). index_map[i] is the index in the original
        text of normalized character i.
    """
    characters: list[str] = []
    index_map: list[int] = []
    previous_was_space = True
    for index, char in enumerate(text):
        if char.isspace():
            if previous_was_space:
                continue
            characters.append(" ")
            index_map.append(index)
            previous_was_space = True
        else:
            characters.append(char.lower())
            index_map.append(index)
            previous_was_space = False
    if characters and characters[-1] == " ":
        characters.pop()
        index_map.pop()
    return "".join(characters), index_map


def find_evidence_span(doc_text: str, evidence: str) -> tuple[int, int] | None:
    """Find the evidence passage in doc_text.

    Whitespace runs and letter case are ignored when matching. Returns
    (start, end) offsets in doc_text, or None when not found.
    """
    if not isinstance(doc_text, str) or not isinstance(evidence, str):
        raise TypeError("doc_text and evidence must be strings")
    normalized_doc, index_map = normalize_with_index(doc_text)
    normalized_evidence, _ = normalize_with_index(evidence)
    if not normalized_evidence:
        return None
    position = normalized_doc.find(normalized_evidence)
    if position == -1:
        return None
    start = index_map[position]
    end = index_map[position + len(normalized_evidence) - 1] + 1
    return start, end


def overlap_ratio(chunk, evidence) -> float:
    """Return the share of the evidence span covered by a chunk.

    Args:
        chunk: Chunk object with source, page_number, start_char, end_char.
        evidence: ResolvedEvidence object.

    Returns:
        Value in [0, 1]. Zero for a different source or page.
    """
    if chunk.source != evidence.source:
        return 0.0
    if chunk.page_number != evidence.page_number:
        return 0.0
    evidence_length = evidence.end_char - evidence.start_char
    if evidence_length <= 0:
        return 0.0
    intersection = min(chunk.end_char, evidence.end_char) - max(
        chunk.start_char, evidence.start_char
    )
    if intersection <= 0:
        return 0.0
    return min(1.0, intersection / evidence_length)


def chunk_matches_evidence(
    chunk, evidence, overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD
) -> bool:
    """Return True if the chunk covers enough of the evidence passage."""
    if not 0.0 < overlap_threshold <= 1.0:
        raise ValueError("overlap_threshold must be in the range (0, 1]")
    return overlap_ratio(chunk, evidence) >= overlap_threshold


def matched_evidence_ids(
    chunk, evidence_list: Sequence, overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD
) -> set[str]:
    """Return the evidence IDs that a chunk matches (deduplicated evidence)."""
    matches: set[str] = set()
    for evidence in evidence_list:
        if chunk_matches_evidence(chunk, evidence, overlap_threshold):
            matches.add(evidence.evidence_id)
    return matches


__all__ = [
    "DEFAULT_OVERLAP_THRESHOLD",
    "chunk_matches_evidence",
    "find_evidence_span",
    "matched_evidence_ids",
    "normalize_with_index",
    "overlap_ratio",
]
