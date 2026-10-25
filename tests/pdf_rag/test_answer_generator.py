
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.pdf_rag.answer_generator import (
    PDFAnswerGenerator,
    build_evidence_context,
    validate_pdf_citations,
)


@pytest.fixture
def evidence():
    return [
        {
            "chunk_id": "paper-a-p1-c0",
            "filename": "paper_a.pdf",
            "page_number": 1,
            "text": "The proposed method reduces retrieval latency.",
            "similarity_score": 0.91,
        },
        {
            "chunk_id": "paper-a-p2-c1",
            "filename": "paper_a.pdf",
            "page_number": 2,
            "text": "The evaluation uses three benchmark datasets.",
            "similarity_score": 0.85,
        },
    ]


def test_build_evidence_context_includes_source_and_text(evidence):
    context = build_evidence_context(evidence)

    assert "paper_a.pdf" in context
    assert "page 1" in context
    assert "reduces retrieval latency" in context
    assert "page 2" in context


def test_build_evidence_context_rejects_empty_evidence():
    with pytest.raises(ValueError, match="evidence"):
        build_evidence_context([])


@pytest.mark.parametrize(
    "bad_item",
    [
        {"filename": "paper.pdf", "page_number": 1, "text": ""},
        {"filename": "", "page_number": 1, "text": "Some text"},
        {"filename": "paper.pdf", "page_number": 0, "text": "Some text"},
        {"filename": "paper.pdf", "page_number": 1.5, "text": "Some text"},
    ],
)
def test_build_evidence_context_rejects_invalid_passages(bad_item):
    with pytest.raises(ValueError):
        build_evidence_context([bad_item])


def test_validate_pdf_citations_accepts_valid_citations(evidence):
    result = validate_pdf_citations(
        "The method reduces latency [paper_a.pdf, p. 1].",
        evidence,
    )

    assert result["citations_found"] == 1
    assert result["invalid_citations"] == []
    assert result["all_citations_valid"] is True


def test_validate_pdf_citations_detects_wrong_page(evidence):
    result = validate_pdf_citations(
        "The method reduces latency [paper_a.pdf, p. 99].",
        evidence,
    )

    assert result["citations_found"] == 1
    assert result["all_citations_valid"] is False
    assert result["invalid_citations"][0]["page_number"] == 99


def test_validate_pdf_citations_requires_at_least_one_citation(evidence):
    result = validate_pdf_citations(
        "The method reduces latency.",
        evidence,
    )

    assert result["citations_found"] == 0
    assert result["all_citations_valid"] is False


def test_generate_answer_uses_model_and_returns_validation(
    monkeypatch, evidence
):
    mock_client = Mock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=(
                        "The method reduces latency "
                        "[paper_a.pdf, p. 1]."
                    )
                )
            )
        ]
    )

    generator = PDFAnswerGenerator("test/model")
    monkeypatch.setattr(generator, "_get_client", lambda: mock_client)

    result = generator.generate_answer(
        "What does the method improve?",
        evidence,
    )

    assert "reduces latency" in result["answer"]
    assert result["model_id"] == "test/model"
    assert result["citations"]["all_citations_valid"] is True
    assert result["warnings"] == []
    mock_client.chat.completions.create.assert_called_once()


def test_generate_answer_warns_about_invalid_citations(
    monkeypatch, evidence
):
    mock_client = Mock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="It improves performance [paper_a.pdf, p. 99]."
                )
            )
        ]
    )

    generator = PDFAnswerGenerator("test/model")
    monkeypatch.setattr(generator, "_get_client", lambda: mock_client)

    result = generator.generate_answer("What improves?", evidence)

    assert result["citations"]["all_citations_valid"] is False
    assert result["warnings"]


def test_empty_question_is_rejected_without_api_call(evidence):
    generator = PDFAnswerGenerator("test/model")

    with pytest.raises(ValueError, match="question"):
        generator.generate_answer(" ", evidence)

    assert generator.client is None


def test_empty_evidence_is_rejected_without_api_call():
    generator = PDFAnswerGenerator("test/model")

    with pytest.raises(ValueError, match="evidence"):
        generator.generate_answer("What is the result?", [])

    assert generator.client is None


@pytest.mark.parametrize("max_tokens", [0, -1, True])
def test_invalid_max_tokens_are_rejected(evidence, max_tokens):
    generator = PDFAnswerGenerator("test/model")

    with pytest.raises(ValueError, match="max_tokens"):
        generator.generate_answer(
            "What is the result?",
            evidence,
            max_tokens=max_tokens,
        )

    assert generator.client is None


def test_empty_model_id_is_rejected():
    with pytest.raises(ValueError, match="model_id"):
        PDFAnswerGenerator(" ")
