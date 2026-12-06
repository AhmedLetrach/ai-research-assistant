
from unittest.mock import Mock

import pytest

from src.research_orchestrator import ResearchOrchestrator


@pytest.fixture
def local_retriever():
    retriever = Mock()

    retriever.retrieve.return_value = [
        {
            "filename": "research_paper.pdf",
            "page_number": 3,
            "text": "BLEU measures n-gram overlap.",
            "similarity_score": 0.91,
            "collection_id": "research",
            "collection_name": "Research Papers",
        }
    ]

    return retriever


@pytest.fixture
def workflow_runner():
    runner = Mock()

    runner.return_value = {
        "answer": "Research answer.",
    }

    return runner


@pytest.fixture
def orchestrator(local_retriever, workflow_runner):
    return ResearchOrchestrator(
        local_retriever=local_retriever,
        workflow_runner=workflow_runner,
    )


def test_runs_academic_research_only(
    orchestrator,
    local_retriever,
    workflow_runner,
):
    result = orchestrator.run(
        question="What is RAG?",
        model_id="test-model",
    )

    local_retriever.retrieve.assert_not_called()

    workflow_runner.assert_called_once_with(
        topic="What is RAG?",
        model_id="test-model",
        conversation_history=None,
        local_pdf_evidence=[],
    )

    assert result["metadata"]["research_mode"] == "academic"
    assert result["local_pdf_evidence"] == []
    assert result["warnings"] == []


def test_runs_hybrid_research(
    orchestrator,
    local_retriever,
    workflow_runner,
):
    result = orchestrator.run(
        question="Explain BLEU.",
        model_id="test-model",
        use_local_files=True,
        allow_remote=True,
        top_k=3,
        min_score=0.5,
    )

    local_retriever.retrieve.assert_called_once_with(
        query="Explain BLEU.",
        top_k=3,
        min_score=0.5,
    )

    workflow_runner.assert_called_once_with(
        topic="Explain BLEU.",
        model_id="test-model",
        conversation_history=None,
        local_pdf_evidence=(
            local_retriever.retrieve.return_value
        ),
    )

    assert result["metadata"]["research_mode"] == "hybrid"
    assert result["metadata"]["local_pdf_evidence_count"] == 1
    assert result["metadata"]["remote_pdf_processing_authorized"]
    assert result["warnings"] == []


def test_rejects_unauthorized_remote_processing(
    orchestrator,
    local_retriever,
    workflow_runner,
):
    with pytest.raises(PermissionError, match="consent"):
        orchestrator.run(
            question="Explain my private document.",
            model_id="test-model",
            use_local_files=True,
            allow_remote=False,
        )

    local_retriever.retrieve.assert_not_called()
    workflow_runner.assert_not_called()


def test_academic_research_does_not_require_pdf_consent(
    orchestrator,
    workflow_runner,
):
    orchestrator.run(
        question="What is machine learning?",
        model_id="test-model",
        use_local_files=False,
        allow_remote=False,
    )

    workflow_runner.assert_called_once()


def test_handles_empty_local_evidence(
    orchestrator,
    local_retriever,
    workflow_runner,
):
    local_retriever.retrieve.return_value = []

    result = orchestrator.run(
        question="Explain BLEU.",
        model_id="test-model",
        use_local_files=True,
        allow_remote=True,
    )

    assert result["metadata"]["research_mode"] == "academic"
    assert result["metadata"]["local_pdf_evidence_count"] == 0
    assert len(result["warnings"]) == 1

    workflow_runner.assert_called_once_with(
        topic="Explain BLEU.",
        model_id="test-model",
        conversation_history=None,
        local_pdf_evidence=[],
    )



def test_preserves_conversation_history(
    orchestrator,
    workflow_runner,
):
    history = [
        {
            "role": "user",
            "content": "Explain RAG.",
            "contains_private_context": False,
        },
        {
            "role": "assistant",
            "content": "RAG combines retrieval and generation.",
            "contains_private_context": False,
        },
    ]

    orchestrator.run(
        question="What are its limitations?",
        model_id="test-model",
        conversation_history=history,
    )

    assert (
        workflow_runner.call_args.kwargs[
            "conversation_history"
        ]
        == history
    )


def test_preserves_original_workflow_result(
    orchestrator,
    workflow_runner,
):
    result = orchestrator.run(
        question="Explain RAG.",
        model_id="test-model",
    )

    assert (
        result["workflow_result"]
        is workflow_runner.return_value
    )


def test_requires_configured_local_retriever(
    workflow_runner,
):
    orchestrator = ResearchOrchestrator(
        workflow_runner=workflow_runner,
    )

    with pytest.raises(RuntimeError, match="not configured"):
        orchestrator.run(
            question="Explain my documents.",
            model_id="test-model",
            use_local_files=True,
            allow_remote=True,
        )

    workflow_runner.assert_not_called()


def test_does_not_call_workflow_when_retrieval_fails(
    orchestrator,
    local_retriever,
    workflow_runner,
):
    local_retriever.retrieve.side_effect = RuntimeError(
        "Collection index is corrupted."
    )

    with pytest.raises(RuntimeError, match="corrupted"):
        orchestrator.run(
            question="Explain my documents.",
            model_id="test-model",
            use_local_files=True,
            allow_remote=True,
        )

    workflow_runner.assert_not_called()


@pytest.mark.parametrize("question", ["", "   ", None])
def test_rejects_invalid_question(
    orchestrator,
    question,
    workflow_runner,
):
    with pytest.raises(ValueError, match="question"):
        orchestrator.run(
            question=question,
            model_id="test-model",
        )

    workflow_runner.assert_not_called()


@pytest.mark.parametrize("model_id", ["", "   ", None])
def test_rejects_invalid_model_id(
    orchestrator,
    model_id,
    workflow_runner,
):
    with pytest.raises(ValueError, match="model_id"):
        orchestrator.run(
            question="Explain RAG.",
            model_id=model_id,
        )

    workflow_runner.assert_not_called()


@pytest.mark.parametrize("value", ["false", 1, None])
def test_rejects_invalid_consent(
    orchestrator,
    value,
    workflow_runner,
):
    with pytest.raises(ValueError, match="allow_remote"):
        orchestrator.run(
            question="Explain RAG.",
            model_id="test-model",
            allow_remote=value,
        )

    workflow_runner.assert_not_called()


@pytest.mark.parametrize("value", ["true", 1, None])
def test_rejects_invalid_local_files_flag(
    orchestrator,
    value,
    workflow_runner,
):
    with pytest.raises(ValueError, match="use_local_files"):
        orchestrator.run(
            question="Explain RAG.",
            model_id="test-model",
            use_local_files=value,
        )

    workflow_runner.assert_not_called()
