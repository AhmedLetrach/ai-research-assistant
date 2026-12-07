
from __future__ import annotations

from collections.abc import Callable
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from src.pdf_rag.multi_collection_retriever import (
        MultiCollectionRetriever,
    )


# --------------------------------------------------
# Lazy workflow loading
# --------------------------------------------------

def run_research_workflow(*args: Any, **kwargs: Any) -> Any:
    """Load the CrewAI workflow only when research is requested."""

    from src.crew_workflow import (
        run_research_workflow as execute_workflow,
    )

    return execute_workflow(*args, **kwargs)


# --------------------------------------------------
# Conversation privacy
# --------------------------------------------------

def prepare_remote_history(
    conversation_history: list[dict[str, Any]] | None,
    allow_private_context: bool = False,
) -> list[dict[str, Any]] | None:
    """Exclude history of unknown or private provenance without consent."""

    if not conversation_history:
        return conversation_history

    if allow_private_context is True:
        return conversation_history

    if any(
        message.get("contains_private_context", True) is not False
        for message in conversation_history
    ):
        return []

    return conversation_history


# --------------------------------------------------
# Research orchestrator
# --------------------------------------------------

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
        retrieval_mode: str = "semantic",
    ) -> dict[str, Any]:
        """
        Run academic research with optional local PDF evidence.

        Supported retrieval modes:
            semantic: Local embeddings and FAISS.
            lexical: Native Rust BM25 retrieval.
            hybrid: Semantic and lexical retrieval with RRF.
        """

        # --------------------------------------------------
        # 1. Input validation
        # --------------------------------------------------

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "question must be a non-empty string."
            )

        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(
                "model_id must be a non-empty string."
            )

        if not isinstance(use_local_files, bool):
            raise ValueError(
                "use_local_files must be a boolean."
            )

        if not isinstance(allow_remote, bool):
            raise ValueError(
                "allow_remote must be a boolean."
            )

        if (
            not isinstance(retrieval_mode, str)
            or retrieval_mode not in {
                "semantic",
                "lexical",
                "hybrid",
            }
        ):
            raise ValueError("Invalid retrieval mode.")

        question = question.strip()
        model_id = model_id.strip()

        local_evidence = []
        warnings = []

        # --------------------------------------------------
        # 2. Remote processing authorization
        # --------------------------------------------------

        if use_local_files and not allow_remote:
            raise PermissionError(
                "Remote processing consent is required "
                "to include local PDF evidence."
            )

        # --------------------------------------------------
        # 3. Local PDF retrieval
        # --------------------------------------------------

        if use_local_files:

            if self.local_retriever is None:
                raise RuntimeError(
                    "Local PDF retrieval is not configured."
                )

            retrieval_options = {
                "query": question,
                "top_k": top_k,
                "min_score": min_score,
            }

            # Preserve the original semantic retrieval interface.
            # Only pass the new parameter when explicitly needed.
            if retrieval_mode != "semantic":
                retrieval_options["retrieval_mode"] = (
                    retrieval_mode
                )

            local_evidence = self.local_retriever.retrieve(
                **retrieval_options
            )

            if not local_evidence:
                warnings.append(
                    "No local PDF evidence was retrieved. "
                    "Continuing with academic research only."
                )

        # --------------------------------------------------
        # 4. Prepare privacy-aware conversation history
        # --------------------------------------------------

        safe_history = prepare_remote_history(
            conversation_history=conversation_history,
            allow_private_context=(
                use_local_files and allow_remote
            ),
        )

        if conversation_history and not safe_history:
            warnings.append(
                "Previous conversation context was excluded "
                "because it may contain private information. "
                "Your current question will be processed "
                "independently."
            )

        # --------------------------------------------------
        # 5. Execute the research workflow
        # --------------------------------------------------

        workflow_result = self.workflow_runner(
            topic=question,
            model_id=model_id,
            conversation_history=safe_history,
            local_pdf_evidence=local_evidence,
        )

        # --------------------------------------------------
        # 6. Return the unified research result
        # --------------------------------------------------

        return {
            "workflow_result": workflow_result,
            "local_pdf_evidence": local_evidence,
            "warnings": warnings,
            "metadata": {
                "model_id": model_id,
                "use_local_files": use_local_files,
                "local_pdf_evidence_count": len(
                    local_evidence
                ),
                "remote_pdf_processing_authorized": (
                    use_local_files and allow_remote
                ),
                "research_mode": (
                    "hybrid"
                    if local_evidence
                    else "academic"
                ),
                "retrieval_mode": (
                    retrieval_mode
                    if use_local_files
                    else None
                ),
            },
        }
