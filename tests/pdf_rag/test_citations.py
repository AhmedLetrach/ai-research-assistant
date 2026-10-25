
import pytest

from src.pdf_rag.citations import (
    extract_citations,
    validate_citations,
)


def test_extracts_single_citation():
    answer = "The result is promising [paper.pdf, p. 12]."

    citations = extract_citations(answer)

    assert len(citations) == 1
    assert citations[0]["filename"] == "paper.pdf"
    assert citations[0]["page_number"] == 12


def test_extracts_multiple_citations():
    answer = (
        "First result [first.pdf, p. 2]. "
        "Second result [second.pdf, p. 15]."
    )

    citations = extract_citations(answer)

    assert len(citations) == 2
    assert citations[1]["filename"] == "second.pdf"
    assert citations[1]["page_number"] == 15


def test_returns_empty_list_without_citations():
    assert extract_citations("No references here.") == []


def test_rejects_non_string_answer():
    with pytest.raises(ValueError):
        extract_citations(None)


def test_validates_citation_against_evidence():
    answer = "The method works [paper.pdf, p. 3]."
    evidence = [
        {"filename": "paper.pdf", "page_number": 3}
    ]

    result = validate_citations(answer, evidence)

    assert result["citation_count"] == 1
    assert result["all_citations_valid"] is True
    assert result["invalid_citations"] == []


def test_detects_citation_not_in_evidence():
    answer = "The method works [paper.pdf, p. 99]."
    evidence = [
        {"filename": "paper.pdf", "page_number": 3}
    ]

    result = validate_citations(answer, evidence)

    assert result["all_citations_valid"] is False
    assert len(result["invalid_citations"]) == 1


def test_answer_without_citations_is_not_validated_as_grounded():
    result = validate_citations(
        "The method works.",
        [{"filename": "paper.pdf", "page_number": 3}],
    )

    assert result["citation_count"] == 0
    assert result["all_citations_valid"] is False
