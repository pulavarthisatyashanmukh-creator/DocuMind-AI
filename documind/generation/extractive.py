"""Extractive answer mode: select document sentences, no language model.

This mode works with the existing retrieval pipeline only. It selects short
sentences from the retrieved chunks that share terms with the question and
shows them with source citations. It is labeled as an extractive response and
is not LLM-generated text.

Insufficient evidence handling:
    - No retrieved chunks -> insufficient evidence.
    - Top similarity score below min_similarity -> insufficient evidence.
      min_similarity is a configurable heuristic, not a calibrated probability
      that an answer exists.
    - No retrieved sentence shares a term with the question -> insufficient.
"""

import re
from dataclasses import asdict, dataclass, field

from documind.chunking.semantic import split_sentences

# Heuristic default score gate. It was chosen before looking at individual
# evaluation questions. It is not a calibrated probability and was not tuned
# on the five unanswerable questions.
DEFAULT_MIN_SIMILARITY = 0.20

_WORD_PATTERN = re.compile(r"[a-z0-9]+", re.UNICODE)

_STOPWORDS = {
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as",
    "at", "be", "because", "been", "before", "but", "by", "can", "could",
    "did", "do", "does", "each", "for", "from", "had", "has", "have", "how",
    "if", "in", "into", "is", "it", "its", "may", "more", "most", "no", "not",
    "of", "on", "one", "or", "our", "should", "so", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "to", "two", "use", "used", "using", "was", "we", "were", "what",
    "when", "where", "which", "while", "who", "why", "will", "with", "would",
    "you", "your", "tell", "me", "explain", "give",
}


def validate_min_similarity(value: float) -> float:
    """Check the similarity threshold is a number in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("min_similarity must be a number between 0 and 1")
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError("min_similarity must be between 0 and 1")
    return number


def tokenize_terms(text: str) -> list[str]:
    """Return unique content words of the text, in order."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    seen: list[str] = []
    for token in _WORD_PATTERN.findall(text.lower()):
        if len(token) < 2 or token in _STOPWORDS:
            continue
        if token not in seen:
            seen.append(token)
    return seen


@dataclass(frozen=True)
class ExtractedSentence:
    """One selected sentence with its source citation and offsets."""

    sentence: str
    citation: str
    source: str
    page_number: int | None
    chunk_id: str
    chunk_rank: int
    similarity_score: float
    sentence_score: float
    start_char: int
    end_char: int

    def to_dict(self) -> dict:
        data = asdict(self)
        data["similarity_score"] = round(self.similarity_score, 6)
        data["sentence_score"] = round(self.sentence_score, 6)
        return data


@dataclass
class AnswerResult:
    """Answer object for extractive, generative or insufficient-evidence output."""

    mode: str
    answer_text: str
    extracts: list[ExtractedSentence] = field(default_factory=list)
    sources: list[dict] = field(default_factory=list)
    insufficient: bool = False
    message: str = ""
    requested_mode: str = "extractive"
    model: str | None = None
    generation_seconds: float | None = None
    min_similarity: float | None = None

    @property
    def is_generative(self) -> bool:
        return self.mode == "generative"

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "requested_mode": self.requested_mode,
            "answer_text": self.answer_text,
            "extracts": [item.to_dict() for item in self.extracts],
            "sources": self.sources,
            "insufficient": self.insufficient,
            "message": self.message,
            "model": self.model,
            "generation_seconds": self.generation_seconds,
            "min_similarity": self.min_similarity,
        }


def check_sufficient_evidence(
    question: str,
    results,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    apply_score_threshold: bool = True,
) -> tuple[bool, str]:
    """Return (is_sufficient, reason) using a documented heuristic score gate.

    The highest similarity score is not treated as proof that the question is
    answerable. The threshold is a heuristic, not a calibrated probability.

    apply_score_threshold is True for semantic retrieval only. BM25, RRF and
    MMR scores do not use the cosine similarity scale, so the threshold is
    not applied to them.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    threshold = validate_min_similarity(min_similarity)
    result_list = list(results)
    if not result_list:
        return (
            False,
            "No document chunks were retrieved for this question. "
            "There is not enough evidence to answer.",
        )
    top_score = float(result_list[0].score)
    if apply_score_threshold and top_score < threshold:
        return (
            False,
            f"The best matching passage has a similarity score of "
            f"{top_score:.3f}, below the heuristic threshold {threshold:.2f}. "
            "The retrieved evidence may not answer the question. "
            "This threshold is a configurable heuristic, not a calibrated "
            "probability.",
        )
    return True, ""


def extract_sentences(
    question: str,
    results,
    max_sentences: int = 3,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    min_term_matches: int = 1,
    apply_score_threshold: bool = True,
) -> list[ExtractedSentence]:
    """Select the most relevant sentences from the retrieved chunks."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")
    threshold = validate_min_similarity(min_similarity)
    if isinstance(max_sentences, bool) or not isinstance(max_sentences, int) or max_sentences <= 0:
        raise ValueError("max_sentences must be a positive integer")
    if isinstance(min_term_matches, bool) or not isinstance(min_term_matches, int) or min_term_matches <= 0:
        raise ValueError("min_term_matches must be a positive integer")

    question_terms = tokenize_terms(question)
    if not question_terms:
        return []

    candidates: list[tuple[float, int, int, ExtractedSentence]] = []
    seen_sentences: set[str] = set()
    term_set = set(question_terms)

    for result in results:
        chunk = result.chunk
        if apply_score_threshold and float(result.score) < threshold:
            continue
        positions = split_sentences(chunk.text)
        if not positions:
            positions = [(0, len(chunk.text))]
        for sentence_index, (start, end) in enumerate(positions):
            sentence = chunk.text[start:end].strip()
            if not sentence:
                continue
            words = set(_WORD_PATTERN.findall(sentence.lower()))
            matched = term_set & words
            # Light plural handling: "blocks" matches "block".
            for term in term_set - matched:
                if term.endswith("s") and term[:-1] in words:
                    matched.add(term)
                elif term + "s" in words:
                    matched.add(term)
            if len(matched) < min_term_matches:
                continue
            normalized = " ".join(sentence.lower().split())
            if normalized in seen_sentences:
                continue
            seen_sentences.add(normalized)
            overlap = len(matched) / len(term_set)
            if apply_score_threshold:
                score = 0.65 * overlap + 0.35 * max(0.0, float(result.score))
            else:
                # Non-cosine scores (BM25, RRF, MMR) stay out of the sentence
                # ranking. Sentence selection uses question-term overlap only.
                score = overlap
            trimmed_start = start
            while trimmed_start < end and chunk.text[trimmed_start].isspace():
                trimmed_start += 1
            trimmed_end = end
            while trimmed_end > trimmed_start and chunk.text[trimmed_end - 1].isspace():
                trimmed_end -= 1
            global_start = chunk.start_char + trimmed_start
            global_end = chunk.start_char + trimmed_end
            candidates.append(
                (
                    score,
                    int(result.rank),
                    sentence_index,
                    ExtractedSentence(
                        sentence=sentence,
                        citation=chunk.citation,
                        source=chunk.source,
                        page_number=chunk.page_number,
                        chunk_id=chunk.chunk_id,
                        chunk_rank=int(result.rank),
                        similarity_score=float(result.score),
                        sentence_score=float(score),
                        start_char=global_start,
                        end_char=global_end,
                    ),
                )
            )

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    return [item[3] for item in candidates[:max_sentences]]


def _sources_from_extracts(extracts: list[ExtractedSentence]) -> list[dict]:
    sources: list[dict] = []
    for index, item in enumerate(extracts, start=1):
        sources.append(
            {
                "index": index,
                "citation": item.citation,
                "source": item.source,
                "page_number": item.page_number,
                "chunk_id": item.chunk_id,
                "similarity": round(item.similarity_score, 6),
                "start_char": item.start_char,
                "end_char": item.end_char,
            }
        )
    return sources


def extractive_answer(
    question: str,
    results,
    max_sentences: int = 3,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    apply_score_threshold: bool = True,
) -> AnswerResult:
    """Build an extractive, citation-preserving answer from retrieved chunks."""
    threshold = validate_min_similarity(min_similarity)
    sufficient, reason = check_sufficient_evidence(
        question, results, threshold, apply_score_threshold=apply_score_threshold
    )
    if not sufficient:
        return AnswerResult(
            mode="insufficient_evidence",
            answer_text=reason,
            insufficient=True,
            message=reason,
            requested_mode="extractive",
            min_similarity=threshold,
        )

    extracts = extract_sentences(
        question,
        results,
        max_sentences=max_sentences,
        min_similarity=threshold,
        apply_score_threshold=apply_score_threshold,
    )
    if not extracts:
        message = (
            "The retrieved passages do not contain sentences that match the "
            "question terms. There is not enough evidence to give an "
            "extractive answer."
        )
        return AnswerResult(
            mode="insufficient_evidence",
            answer_text=message,
            insufficient=True,
            message=message,
            requested_mode="extractive",
            min_similarity=threshold,
        )

    lines = [
        f"{index}. {item.sentence} [{index}]"
        for index, item in enumerate(extracts, start=1)
    ]
    return AnswerResult(
        mode="extractive",
        answer_text="\n".join(lines),
        extracts=extracts,
        sources=_sources_from_extracts(extracts),
        insufficient=False,
        message=(
            "Extractive response: selected document sentences with citations. "
            "This is not LLM-generated text."
        ),
        requested_mode="extractive",
        min_similarity=threshold,
    )


__all__ = [
    "DEFAULT_MIN_SIMILARITY",
    "AnswerResult",
    "ExtractedSentence",
    "check_sufficient_evidence",
    "extract_sentences",
    "extractive_answer",
    "tokenize_terms",
    "validate_min_similarity",
]
