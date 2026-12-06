
from collections.abc import Callable
from typing import Any

from src.crew_workflow import run_research_workflow
from src.pdf_rag.multi_collection_retriever import (
    MultiCollectionRetriever,
)


class ResearchOrchestrator:
    """Coordinate academic and local PDF research workflows."""

    def __init__(
        self,
        local_retriever: MultiCollectionRetriever | None = None,
        workflow_runner: Callable[..., Any] | None = None,
    ):
        self.local_retriever = local_retriever
        self.workflow_runner = (
            workflow_runner
            if workflow_runner is not None
            else run_research_workflow
        )

    def run(
        self,
        question: str,
        model_id: str,
        conversation_history: list[dict[str, Any]] | None = None,
        use_local_files: bool = False,
        allow_remote: bool = False,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> dict[str, Any]:
        """Run academic research with optional local PDF evidence."""

        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string.")

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")

        if not isinstance(use_local_files, bool):
            raise ValueError("use_local_files must be a boolean.")

        if not isinstance(allow_remote, bool):
            raise ValueError("allow_remote must be a boolean.")

        question = question.strip()
        model_id = model_id.strip()

        local_evidence = []
        warnings = []

        # Enforce consent before retrieving private documents
        # or invoking the remote research workflow.
        if use_local_files and not allow_remote:
            raise PermissionError(
                "Remote processing consent is required "
                "to include local PDF evidence."
            )

        if use_local_files:
            if self.local_retriever is None:
                raise RuntimeError(
                    "Local PDF retrieval is not configured."
                )

            local_evidence = self.local_retriever.retrieve(
                query=question,
                top_k=top_k,
                min_score=min_score,
            )

            if not local_evidence:
                warnings.append(
                    "No local PDF evidence was retrieved. "
                    "Continuing with academic research only."
                )

        # Delegate academic retrieval and evidence synthesis
        # to the existing CrewAI workflow.
        workflow_result = self.workflow_runner(
            topic=question,
            model_id=model_id,
            conversation_history=conversation_history,
            local_pdf_evidence=local_evidence,
        )

        return {
            "workflow_result": workflow_result,
            "local_pdf_evidence": local_evidence,
            "warnings": warnings,
            "metadata": {
                "model_id": model_id,
                "use_local_files": use_local_files,
                "local_pdf_evidence_count": len(local_evidence),
                "remote_pdf_processing_authorized": (
                    use_local_files and allow_remote
                ),
                "research_mode": (
                    "hybrid" if local_evidence else "academic"
                ),
            },
        }
