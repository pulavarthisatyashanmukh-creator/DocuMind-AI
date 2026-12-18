"""Phase 5 tests: evaluation dataset loading, validation and evidence grounding."""

import json

import pytest

from documind.config import SAMPLE_DOCS_DIR
from documind.evaluation import (
    ALLOWED_QUESTION_TYPES,
    DEFAULT_DATASET_PATH,
    DatasetValidationError,
    EvaluationDataset,
    load_eval_dataset,
    parse_dataset,
    resolve_dataset_evidence,
)
from documind.evaluation.matching import find_evidence_span, normalize_with_index
from documind.ingestion.loaders import load_directory


@pytest.fixture(scope="module")
def documents():
    return load_directory(SAMPLE_DOCS_DIR, skip_errors=False)


@pytest.fixture(scope="module")
def dataset():
    return load_eval_dataset(DEFAULT_DATASET_PATH)


def copy_raw_dataset() -> dict:
    return json.loads(DEFAULT_DATASET_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Default dataset structure and grounding
# ---------------------------------------------------------------------------

def test_default_dataset_has_enough_grounded_questions(dataset):
    assert dataset.version == "1.0"
    assert dataset.answerable_count >= 24
    assert dataset.answerable_count == 30
    assert dataset.unanswerable_count >= 1
    assert dataset.unanswerable_count == 5
    assert dataset.answerable_count + dataset.unanswerable_count == len(
        dataset.questions
    ) + len(dataset.unanswerable)


def test_default_dataset_covers_all_categories_and_types(dataset):
    categories = dataset.category_counts()
    for category in (
        "python",
        "artificial_intelligence",
        "machine_learning",
        "retrieval_augmented_generation",
    ):
        assert categories.get(category, 0) >= 5
    assert sum(categories.values()) == dataset.answerable_count

    types = dataset.question_type_counts()
    for question_type in ALLOWED_QUESTION_TYPES:
        assert types.get(question_type, 0) >= 1
    assert set(types) <= set(ALLOWED_QUESTION_TYPES)
    assert len(dataset.paraphrased_questions) == 7
    assert len(dataset.direct_questions) == 23


def test_default_dataset_question_fields_are_complete_and_unique(dataset):
    ids = [q.id for q in dataset.questions] + [q.id for q in dataset.unanswerable]
    assert len(ids) == len(set(ids))
    for question in dataset.questions:
        assert question.question.strip()
        assert question.answer.strip()
        assert question.evidence.strip()
        assert question.source in dataset.documents
        assert question.category
        assert question.question_type in ALLOWED_QUESTION_TYPES
        if question.source.endswith(".pdf"):
            assert isinstance(question.page_number, int) and question.page_number >= 1
        else:
            assert question.page_number is None
    for question in dataset.unanswerable:
        assert question.question.strip()
        assert question.reason.strip()


def test_every_evidence_passage_exists_in_the_sample_documents(dataset, documents):
    resolved = resolve_dataset_evidence(dataset, documents)
    assert set(resolved) == {q.id for q in dataset.questions}
    for question in dataset.questions:
        evidence = resolved[question.id]
        doc = next(
            d
            for d in documents
            if d.source == question.source and d.page_number == question.page_number
        )
        assert evidence.start_char < evidence.end_char
        assert evidence.text == doc.text[evidence.start_char:evidence.end_char]
        doc_norm, _ = normalize_with_index(doc.text)
        ev_norm, _ = normalize_with_index(evidence.text)
        assert ev_norm and ev_norm in doc_norm
        assert evidence.evidence_id == question.id


def test_unanswerable_questions_are_stored_separately(dataset):
    answerable_ids = {q.id for q in dataset.questions}
    unanswerable_ids = {q.id for q in dataset.unanswerable}
    assert unanswerable_ids and not (answerable_ids & unanswerable_ids)
    assert all(q.id.startswith("unans-") for q in dataset.unanswerable)


# ---------------------------------------------------------------------------
# Validation failures
# ---------------------------------------------------------------------------

def test_missing_evidence_in_documents_is_rejected(dataset, documents):
    raw = copy_raw_dataset()
    raw["questions"][0]["evidence"] = "This sentence is not in the document."
    changed = parse_dataset(raw)
    with pytest.raises(DatasetValidationError, match="evidence passage not found"):
        resolve_dataset_evidence(changed, documents)


def test_wrong_page_number_is_rejected(dataset, documents):
    raw = copy_raw_dataset()
    rag = next(q for q in raw["questions"] if q["source"].endswith(".pdf"))
    rag["page_number"] = 3 if rag["page_number"] != 3 else 2
    changed = parse_dataset(raw)
    with pytest.raises(DatasetValidationError, match="evidence passage not found"):
        resolve_dataset_evidence(changed, documents)


def test_missing_source_document_is_rejected(documents):
    raw = copy_raw_dataset()
    raw["questions"][0]["source"] = "missing.txt"
    changed = parse_dataset(raw)
    with pytest.raises(DatasetValidationError, match="not in the loaded documents"):
        resolve_dataset_evidence(changed, documents)


def test_parse_dataset_rejects_malformed_datasets():
    raw = copy_raw_dataset()

    with pytest.raises(DatasetValidationError):
        parse_dataset([])
    with pytest.raises(DatasetValidationError):
        parse_dataset({"version": "1", "questions": []})
    with pytest.raises(DatasetValidationError):
        parse_dataset({"questions": copy_raw_dataset()["questions"]})

    broken = copy_raw_dataset()
    broken["questions"][0]["question_type"] = "trick"
    with pytest.raises(DatasetValidationError, match="question_type"):
        parse_dataset(broken)

    broken = copy_raw_dataset()
    del broken["questions"][0]["evidence"]
    with pytest.raises(DatasetValidationError, match="evidence"):
        parse_dataset(broken)

    broken = copy_raw_dataset()
    del broken["questions"][0]["answer"]
    with pytest.raises(DatasetValidationError, match="answer"):
        parse_dataset(broken)

    broken = copy_raw_dataset()
    broken["questions"][0]["page_number"] = 0
    with pytest.raises(DatasetValidationError, match="page_number"):
        parse_dataset(broken)

    broken = copy_raw_dataset()
    broken["questions"][1]["id"] = broken["questions"][0]["id"]
    with pytest.raises(DatasetValidationError, match="duplicate id"):
        parse_dataset(broken)

    broken = copy_raw_dataset()
    broken["unanswerable"][0]["id"] = broken["questions"][0]["id"]
    with pytest.raises(DatasetValidationError, match="duplicate id"):
        parse_dataset(broken)

    broken = copy_raw_dataset()
    broken["documents"] = "not a list"
    with pytest.raises(DatasetValidationError):
        parse_dataset(broken)


def test_load_eval_dataset_errors(tmp_path):
    with pytest.raises(DatasetValidationError, match="not found"):
        load_eval_dataset(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(DatasetValidationError, match="Invalid JSON"):
        load_eval_dataset(bad)


def test_empty_question_list_is_rejected():
    with pytest.raises(DatasetValidationError):
        parse_dataset({"version": "1.0", "questions": [], "unanswerable": []})


# ---------------------------------------------------------------------------
# Evidence span matching helper
# ---------------------------------------------------------------------------

def test_find_evidence_span_handles_whitespace_and_case():
    text = "First line.\nSecond   line with  U.S. text."
    span = find_evidence_span(text, "second line with u.s. text.")
    assert span is not None
    assert text[span[0]:span[1]] == "Second   line with  U.S. text."
    assert find_evidence_span(text, "not present") is None
    assert find_evidence_span(text, "   ") is None
    with pytest.raises(TypeError):
        find_evidence_span(text, None)
