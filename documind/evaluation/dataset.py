"""Evaluation dataset loading, validation and evidence resolution.

The dataset is a JSON file in data/eval/. It holds:
    - answerable questions, each with a verified evidence passage from a
      sample document,
    - a separate list of unanswerable questions.

Labels are grounded in the documents. Evidence passages are checked against
the loaded document text at evaluation time.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from documind.config import EVAL_DIR
from documind.evaluation.matching import find_evidence_span

DEFAULT_DATASET_PATH = EVAL_DIR / "eval_questions.json"
ALLOWED_QUESTION_TYPES = ("factual", "conceptual", "paraphrased", "explanatory")


class DatasetError(ValueError):
    """Base error for evaluation dataset problems."""


class DatasetValidationError(DatasetError):
    """The dataset is malformed or its evidence does not match the documents."""


@dataclass(frozen=True)
class EvalQuestion:
    """One answerable evaluation question with a verified evidence passage."""

    id: str
    question: str
    category: str
    question_type: str
    answer: str
    source: str
    page_number: int | None
    evidence: str


@dataclass(frozen=True)
class UnanswerableQuestion:
    """One question that the sample documents do not answer."""

    id: str
    question: str
    reason: str


@dataclass(frozen=True)
class EvaluationDataset:
    """Loaded evaluation dataset.

    Attributes:
        version: Dataset version text, saved in reports.
        description: Short description of the dataset.
        documents: Source file names used by the dataset.
        questions: Answerable questions used for retrieval metrics.
        unanswerable: Unanswerable questions, kept apart from metrics.
    """

    version: str
    description: str
    documents: tuple[str, ...]
    questions: tuple[EvalQuestion, ...]
    unanswerable: tuple[UnanswerableQuestion, ...] = ()

    @property
    def answerable_count(self) -> int:
        return len(self.questions)

    @property
    def unanswerable_count(self) -> int:
        return len(self.unanswerable)

    def category_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for question in self.questions:
            counts[question.category] = counts.get(question.category, 0) + 1
        return counts

    def question_type_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for question in self.questions:
            counts[question.question_type] = counts.get(question.question_type, 0) + 1
        return counts

    @property
    def direct_questions(self) -> list[EvalQuestion]:
        """Questions that are not paraphrased."""
        return [q for q in self.questions if q.question_type != "paraphrased"]

    @property
    def paraphrased_questions(self) -> list[EvalQuestion]:
        return [q for q in self.questions if q.question_type == "paraphrased"]


@dataclass(frozen=True)
class ResolvedEvidence:
    """Evidence passage located in a loaded document with exact offsets."""

    question_id: str
    evidence_id: str
    source: str
    page_number: int | None
    start_char: int
    end_char: int
    text: str


def _require_text(record: dict, key: str, context: str) -> str:
    if key not in record:
        raise DatasetValidationError(f"{context}: missing field '{key}'")
    value = record[key]
    if not isinstance(value, str) or not value.strip():
        raise DatasetValidationError(f"{context}: field '{key}' must be a non-empty string")
    return value


def _parse_question(record, seen_ids: set[str], index: int) -> EvalQuestion:
    context = f"question[{index}]"
    if not isinstance(record, dict):
        raise DatasetValidationError(f"{context}: entry must be an object")
    question_id = _require_text(record, "id", context).strip()
    context = f"question '{question_id}'"
    if question_id in seen_ids:
        raise DatasetValidationError(f"{context}: duplicate id")
    seen_ids.add(question_id)

    question_type = _require_text(record, "question_type", context).strip().lower()
    if question_type not in ALLOWED_QUESTION_TYPES:
        raise DatasetValidationError(
            f"{context}: unknown question_type '{question_type}'. "
            f"Allowed: {', '.join(ALLOWED_QUESTION_TYPES)}"
        )

    page_number = record.get("page_number")
    if page_number is not None:
        if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
            raise DatasetValidationError(
                f"{context}: page_number must be a positive integer or null"
            )

    return EvalQuestion(
        id=question_id,
        question=_require_text(record, "question", context).strip(),
        category=_require_text(record, "category", context).strip().lower(),
        question_type=question_type,
        answer=_require_text(record, "answer", context).strip(),
        source=_require_text(record, "source", context).strip(),
        page_number=page_number,
        evidence=_require_text(record, "evidence", context).strip(),
    )


def _parse_unanswerable(record, seen_ids: set[str], index: int) -> UnanswerableQuestion:
    context = f"unanswerable[{index}]"
    if not isinstance(record, dict):
        raise DatasetValidationError(f"{context}: entry must be an object")
    question_id = _require_text(record, "id", context).strip()
    context = f"unanswerable '{question_id}'"
    if question_id in seen_ids:
        raise DatasetValidationError(f"{context}: duplicate id")
    seen_ids.add(question_id)
    return UnanswerableQuestion(
        id=question_id,
        question=_require_text(record, "question", context).strip(),
        reason=_require_text(record, "reason", context).strip(),
    )


def parse_dataset(data: dict) -> EvaluationDataset:
    """Validate and convert a decoded JSON object into an EvaluationDataset."""
    if not isinstance(data, dict):
        raise DatasetValidationError("dataset must be a JSON object")
    version = _require_text(data, "version", "dataset").strip()

    documents = data.get("documents", [])
    if not isinstance(documents, list) or not all(
        isinstance(item, str) and item.strip() for item in documents
    ):
        raise DatasetValidationError("dataset: 'documents' must be a list of file names")

    raw_questions = data.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise DatasetValidationError("dataset: 'questions' must be a non-empty list")

    raw_unanswerable = data.get("unanswerable", [])
    if not isinstance(raw_unanswerable, list):
        raise DatasetValidationError("dataset: 'unanswerable' must be a list")

    seen_ids: set[str] = set()
    questions = tuple(
        _parse_question(item, seen_ids, index)
        for index, item in enumerate(raw_questions)
    )
    unanswerable = tuple(
        _parse_unanswerable(item, seen_ids, index)
        for index, item in enumerate(raw_unanswerable)
    )

    return EvaluationDataset(
        version=version,
        description=str(data.get("description", "")),
        documents=tuple(documents),
        questions=questions,
        unanswerable=unanswerable,
    )


def load_eval_dataset(path: str | Path = DEFAULT_DATASET_PATH) -> EvaluationDataset:
    """Load and validate an evaluation dataset JSON file."""
    path = Path(path)
    if not path.is_file():
        raise DatasetValidationError(f"Evaluation dataset not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(f"Invalid JSON in {path}: {exc}") from exc
    return parse_dataset(data)


def resolve_dataset_evidence(
    dataset: EvaluationDataset, documents
) -> dict[str, ResolvedEvidence]:
    """Locate every evidence passage in the loaded documents.

    Returns:
        Mapping question_id -> ResolvedEvidence with exact character offsets.

    Raises:
        DatasetValidationError: When the source file or page is missing or
            the evidence text is not in the document.
    """
    lookup: dict[tuple[str, int | None], object] = {}
    for doc in documents:
        lookup[(doc.source, doc.page_number)] = doc

    resolved: dict[str, ResolvedEvidence] = {}
    problems: list[str] = []
    for question in dataset.questions:
        key = (question.source, question.page_number)
        doc = lookup.get(key)
        if doc is None:
            problems.append(
                f"{question.id}: source {question.source} "
                f"(page {question.page_number}) is not in the loaded documents"
            )
            continue
        span = find_evidence_span(doc.text, question.evidence)
        if span is None:
            problems.append(
                f"{question.id}: evidence passage not found in "
                f"{question.source} (page {question.page_number})"
            )
            continue
        start, end = span
        resolved[question.id] = ResolvedEvidence(
            question_id=question.id,
            evidence_id=question.id,
            source=question.source,
            page_number=question.page_number,
            start_char=start,
            end_char=end,
            text=doc.text[start:end],
        )
    if problems:
        raise DatasetValidationError(
            "Evidence validation failed: " + "; ".join(problems)
        )
    return resolved


__all__ = [
    "ALLOWED_QUESTION_TYPES",
    "DEFAULT_DATASET_PATH",
    "DatasetError",
    "DatasetValidationError",
    "EvalQuestion",
    "EvaluationDataset",
    "ResolvedEvidence",
    "UnanswerableQuestion",
    "load_eval_dataset",
    "parse_dataset",
    "resolve_dataset_evidence",
]
