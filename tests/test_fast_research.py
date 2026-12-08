
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src import fast_research
from src.evaluation import (
    sanitize_citations,
    validate_research_answer,
)


@pytest.fixture
def local_record():
    return {
        "id": "P001",
        "title": "Local sample paper",
        "abstract": "Research about retrieval systems.",
        "year": 2025,
    }


@pytest.fixture
def academic_record():
    return {
        "id": "OA-W123",
        "title": "Academic research paper",
        "abstract": "Evidence about hybrid retrieval.",
        "year": 2025,
        "authors": ["Researcher"],
        "url": "https://example.org/paper",
    }


@pytest.fixture
def pdf_record():
    return {
        "filename": "research.pdf",
        "page_number": 3,
        "collection_id": "collection-1",
        "collection_name": "Research",
        "chunk_position": 4,
        "text": "Hybrid retrieval combines rankings.",
    }


@pytest.fixture
def mocked_services(
    monkeypatch,
    local_record,
    academic_record,
):
    local_search = Mock(
        return_value=[local_record]
    )

    academic_search = Mock(
        return_value=[academic_record]
    )

    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Retrieved evidence [OA-W123]."
                ),
                finish_reason="stop",
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=300,
            completion_tokens=30,
            total_tokens=330,
        ),
    )

    client = Mock()

    client.with_options.return_value = client

    client.chat.completions.create.return_value = (
        response
    )

    client_factory = Mock(return_value=client)

    monkeypatch.setattr(
        fast_research,
        "search_papers",
        local_search,
    )

    monkeypatch.setattr(
        fast_research,
        "search_academic_papers",
        academic_search,
    )

    monkeypatch.setattr(
        fast_research,
        "create_client",
        client_factory,
    )

    return SimpleNamespace(
        local_search=local_search,
        academic_search=academic_search,
        client=client,
        client_factory=client_factory,
        response=response,
    )


def test_single_generation_call(mocked_services):

    result = fast_research.run_fast_research(
        topic="Hybrid retrieval",
        model_id="test-model",
    )

    mocked_services.local_search.assert_called_once()

    mocked_services.academic_search.assert_called_once()

    mocked_services.client.chat.completions.create\
        .assert_called_once()

    mocked_services.client.close.assert_called_once()

    assert result["metrics"]["llm_calls"] == 1

    assert result["citation_check"]["is_valid"] is True


def test_token_usage(mocked_services):

    result = fast_research.run_fast_research(
        "Hybrid retrieval",
        "test-model",
    )

    assert result["metrics"]["prompt_tokens"] == 300
    assert result["metrics"]["completion_tokens"] == 30
    assert result["metrics"]["total_tokens"] == 330


def test_execution_metrics(mocked_services):

    result = fast_research.run_fast_research(
        "Hybrid retrieval",
        "test-model",
    )

    metrics = result["metrics"]

    assert metrics["academic_retrieval_seconds"] >= 0
    assert metrics["generation_seconds"] >= 0
    assert metrics["total_seconds"] >= 0


def test_pdf_evidence(mocked_services, pdf_record):

    result = fast_research.run_fast_research(
        "Hybrid retrieval",
        "test-model",
        local_pdf_evidence=[pdf_record],
    )

    pdfs = [
        item for item in result["evidence"]
        if item["source_type"] == "local_pdf"
    ]

    assert len(pdfs) == 1
    assert pdfs[0]["id"] == "PDF-001"
    assert pdfs[0]["page_number"] == 3
    assert pdfs[0]["collection_id"] == "collection-1"


def test_invalid_citation_is_sanitized(mocked_services):

    mocked_services.response.choices[0].message.content = (
        "Evidence [OA-W123] and [OA-W999]."
    )

    result = fast_research.run_fast_research(
        "Hybrid retrieval",
        "test-model",
    )

    assert "[OA-W999]" not in result["answer"]

    assert "(unverified citation)" in result["answer"]

    assert result["citation_check"]["invalid_ids"] == [
        "OA-W999"
    ]


def test_truncated_response(mocked_services):

    mocked_services.response.choices[0].finish_reason = (
        "length"
    )

    result = fast_research.run_fast_research(
        "Hybrid retrieval",
        "test-model",
    )

    assert result["metrics"]["finish_reason"] == "length"

    assert any(
        "token limit" in warning
        for warning in result["warnings"]
    )


def test_no_evidence_skips_generation(mocked_services):

    mocked_services.local_search.return_value = []
    mocked_services.academic_search.return_value = []

    result = fast_research.run_fast_research(
        "Unknown topic",
        "test-model",
    )

    mocked_services.client_factory.assert_not_called()

    assert result["metrics"]["llm_calls"] == 0
    assert result["evidence"] == []


def test_openalex_failure(mocked_services):

    mocked_services.academic_search.side_effect = (
        RuntimeError("Network unavailable")
    )

    result = fast_research.run_fast_research(
        "Hybrid retrieval",
        "test-model",
    )

    assert len(result["evidence"]) == 1

    assert any(
        "OpenAlex search failed" in warning
        for warning in result["warnings"]
    )


def test_pdf_only_evidence(mocked_services, pdf_record):

    mocked_services.local_search.return_value = []
    mocked_services.academic_search.return_value = []

    result = fast_research.run_fast_research(
        "Hybrid retrieval",
        "test-model",
        local_pdf_evidence=[pdf_record],
    )

    assert len(result["evidence"]) == 1
    assert result["metrics"]["llm_calls"] == 1


def test_deduplicate_evidence():

    records = [
        {"id": "P001", "title": "First"},
        {"id": "P001", "title": "Duplicate"},
        {"id": "P002", "title": "Second"},
    ]

    result = fast_research.deduplicate_evidence(
        records
    )

    assert len(result) == 2
    assert result[0]["title"] == "First"


def test_unique_pdf_ids(pdf_record):

    records = [
        pdf_record,
        {
            **pdf_record,
            "collection_id": "collection-2",
        },
    ]

    evidence = fast_research.prepare_pdf_evidence(
        records
    )

    assert evidence[0]["id"] == "PDF-001"
    assert evidence[1]["id"] == "PDF-002"


def test_history_limit():

    history = [
        {
            "role": "user",
            "content": f"Question {i}",
        }
        for i in range(20)
    ]

    result = fast_research.prepare_history(history)

    assert len(result) == 6
    assert result[-1]["content"] == "Question 19"


def test_no_citations():

    result = validate_research_answer(
        "An unsupported research answer.",
        [{"id": "P001"}],
    )

    assert result["is_valid"] is False
    assert result["valid_citation_count"] == 0


def test_valid_pdf_citation():

    result = validate_research_answer(
        "Retrieved passage [PDF-001].",
        [{"id": "PDF-001"}],
    )

    assert result["is_valid"] is True


def test_sanitize_preserves_valid_ids():

    result = sanitize_citations(
        "Evidence [P001] and [P999].",
        [{"id": "P001"}],
    )

    assert "[P001]" in result
    assert "[P999]" not in result


@pytest.mark.parametrize("topic", ["", " ", None])
def test_invalid_topic(topic):

    with pytest.raises(ValueError):
        fast_research.run_fast_research(
            topic,
            "test-model",
        )


@pytest.mark.parametrize("model_id", ["", " ", None])
def test_invalid_model(model_id):

    with pytest.raises(ValueError):
        fast_research.run_fast_research(
            "Hybrid retrieval",
            model_id,
        )
