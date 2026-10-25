
from src.evaluation import validate_evidence_ids


def test_valid_citation_is_accepted():
    records = [{"id": "P1"}, {"id": "P2"}]
    answer = "The first paper [P1] discusses retrieval."

    assert validate_evidence_ids(answer, records) == []


def test_unretrieved_citation_is_flagged():
    records = [{"id": "P1"}]
    answer = "The result is supported by [P1] and [P99]."

    assert validate_evidence_ids(answer, records) == ["P99"]


def test_answer_without_citations_has_no_invalid_ids():
    records = [{"id": "P1"}]

    assert validate_evidence_ids("No citations included.", records) == []
