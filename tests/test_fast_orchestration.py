
from unittest.mock import Mock

import pytest

from src.research_orchestrator import ResearchOrchestrator


@pytest.fixture
def orchestrator():

    fast_runner = Mock(
        return_value={
            "answer": "Research answer [P001].",
            "evidence": [
                {
                    "id": "P001",
                    "source_type": "local_dataset",
                }
            ],
            "citation_check": {
                "is_valid": True,
            },
            "warnings": [],
            "metrics": {
                "llm_calls": 1,
            },
        }
    )

    deep_runner = Mock(
        return_value="Deep research answer."
    )

    local_retriever = Mock()

    local_retriever.retrieve.return_value = [
        {
            "filename": "research.pdf",
            "page_number": 1,
            "text": "Retrieved evidence.",
        }
    ]

    return ResearchOrchestrator(
        local_retriever=local_retriever,
        workflow_runner=deep_runner,
        fast_runner=fast_runner,
    )


def test_fast_execution(orchestrator):

    result = orchestrator.run(
        question="Hybrid retrieval",
        model_id="test-model",
        execution_mode="fast",
    )

    orchestrator.fast_runner.assert_called_once()

    orchestrator.workflow_runner.assert_not_called()

    assert result["metadata"]["execution_mode"] == "fast"
    assert result["metrics"]["llm_calls"] == 1


def test_deep_execution(orchestrator):

    result = orchestrator.run(
        question="Hybrid retrieval",
        model_id="test-model",
        execution_mode="deep",
    )

    orchestrator.workflow_runner.assert_called_once()

    orchestrator.fast_runner.assert_not_called()

    assert result["metadata"]["execution_mode"] == "deep"


def test_fast_requires_pdf_consent(orchestrator):

    with pytest.raises(PermissionError):

        orchestrator.run(
            question="Hybrid retrieval",
            model_id="test-model",
            execution_mode="fast",
            use_local_files=True,
            allow_remote=False,
        )

    orchestrator.fast_runner.assert_not_called()

    orchestrator.local_retriever.retrieve\
        .assert_not_called()


def test_fast_excludes_private_history(orchestrator):

    history = [
        {
            "role": "assistant",
            "content": "Private document information.",
            "contains_private_context": True,
        }
    ]

    orchestrator.run(
        question="Hybrid retrieval",
        model_id="test-model",
        execution_mode="fast",
        conversation_history=history,
    )

    kwargs = orchestrator.fast_runner.call_args.kwargs

    assert kwargs["conversation_history"] == []


def test_fast_hybrid_retrieval(orchestrator):

    result = orchestrator.run(
        question="Hybrid retrieval",
        model_id="test-model",
        execution_mode="fast",
        use_local_files=True,
        allow_remote=True,
        retrieval_mode="hybrid",
    )

    orchestrator.local_retriever.retrieve\
        .assert_called_once_with(
            query="Hybrid retrieval",
            top_k=5,
            min_score=None,
            retrieval_mode="hybrid",
        )

    kwargs = orchestrator.fast_runner.call_args.kwargs

    assert len(kwargs["local_pdf_evidence"]) == 1

    assert result["metadata"]["research_mode"] == "hybrid"


def test_invalid_execution_mode(orchestrator):

    with pytest.raises(ValueError):

        orchestrator.run(
            question="Hybrid retrieval",
            model_id="test-model",
            execution_mode="unknown",
        )


def test_academic_fast_does_not_retrieve_pdfs(orchestrator):

    orchestrator.run(
        question="Hybrid retrieval",
        model_id="test-model",
        execution_mode="fast",
    )

    orchestrator.local_retriever.retrieve\
        .assert_not_called()


def test_fast_preserves_public_history(orchestrator):

    history = [
        {
            "role": "user",
            "content": "Explain RAG.",
            "contains_private_context": False,
        }
    ]

    orchestrator.run(
        question="What are its limitations?",
        model_id="test-model",
        execution_mode="fast",
        conversation_history=history,
    )

    kwargs = orchestrator.fast_runner.call_args.kwargs

    assert kwargs["conversation_history"] == history
