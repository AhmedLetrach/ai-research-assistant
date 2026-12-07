from __future__ import annotations
from collections.abc import Callable
from time import perf_counter
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from src.pdf_rag.multi_collection_retriever import MultiCollectionRetriever


def run_research_workflow(*args, **kwargs):
    from src.crew_workflow import run_research_workflow as execute
    return execute(*args, **kwargs)


def run_fast_research(*args, **kwargs):
    from src.fast_research import run_fast_research as execute
    return execute(*args, **kwargs)


def prepare_remote_history(conversation_history, allow_private_context=False):
    if not conversation_history or allow_private_context is True:
        return conversation_history
    if any(m.get('contains_private_context', True) is not False for m in conversation_history):
        return []
    return conversation_history


class ResearchOrchestrator:
    def __init__(self, local_retriever: MultiCollectionRetriever | None = None,
                 workflow_runner: Callable[..., Any] | None = None,
                 fast_runner: Callable[..., Any] | None = None):
        self.local_retriever = local_retriever
        self.workflow_runner = workflow_runner if workflow_runner is not None else run_research_workflow
        self.fast_runner = fast_runner if fast_runner is not None else run_fast_research

    def run(self, question: str, model_id: str, conversation_history=None,
            use_local_files: bool = False, allow_remote: bool = False,
            top_k: int = 5, min_score: float | None = None,
            retrieval_mode: str = 'semantic', execution_mode: str = 'deep',
            selected_documents: list[tuple[str, str]] | None = None):
        started = perf_counter()
        if not isinstance(question, str) or not question.strip():
            raise ValueError('question must be a non-empty string.')
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError('model_id must be a non-empty string.')
        if not isinstance(use_local_files, bool):
            raise ValueError('use_local_files must be a boolean.')
        if not isinstance(allow_remote, bool):
            raise ValueError('allow_remote must be a boolean.')
        if retrieval_mode not in ('semantic', 'lexical', 'hybrid'):
            raise ValueError('Invalid retrieval mode.')
        if execution_mode not in ('fast', 'deep'):
            raise ValueError('Invalid execution mode.')
        if use_local_files and not allow_remote:
            raise PermissionError('Remote processing consent is required to include local PDF evidence.')
        question, model_id = question.strip(), model_id.strip()
        warnings, local_evidence, academic_evidence, evidence = [], [], [], []
        citation_check = None
        t = perf_counter()
        if use_local_files:
            if self.local_retriever is None:
                raise RuntimeError('Local PDF retrieval is not configured.')
            options = dict(query=question, top_k=top_k, min_score=min_score)
            if retrieval_mode != 'semantic':
                options['retrieval_mode'] = retrieval_mode
            if selected_documents is not None:
                options['selected_documents'] = selected_documents
            local_evidence = self.local_retriever.retrieve(**options)
            if selected_documents is not None:
                allowed = {tuple(item) for item in selected_documents}
                if any((item.get('collection_id'), item.get('filename')) not in allowed for item in local_evidence):
                    raise RuntimeError('Retrieved evidence outside document selection.')
            if not local_evidence:
                warnings.append('No local PDF evidence was retrieved. Continuing with academic research only.')
        local_seconds = perf_counter() - t
        # A document selection cannot safely authorize old passages from other documents.
        history = prepare_remote_history(conversation_history, use_local_files and allow_remote and selected_documents is None)
        if conversation_history and not history:
            warnings.append('Previous conversation context was excluded because it may contain private information. Your current question will be processed independently.')
        inputs = dict(topic=question, model_id=model_id, conversation_history=history, local_pdf_evidence=local_evidence)
        t = perf_counter()
        if execution_mode == 'fast':
            result = self.fast_runner(**inputs)
            answer = result['answer']
            evidence = result['evidence']
            academic_evidence = [r for r in evidence if r.get('source_type') != 'local_pdf']
            citation_check = result['citation_check']
            warnings.extend(result['warnings'])
            metrics = dict(result['metrics'])
        else:
            answer = self.workflow_runner(**inputs)
            metrics = dict(llm_calls=None, prompt_tokens=None, completion_tokens=None, total_tokens=None, finish_reason=None)
        metrics.update(execution_seconds=perf_counter()-t, local_retrieval_seconds=local_seconds, total_seconds=perf_counter()-started)
        return dict(workflow_result=answer, local_pdf_evidence=local_evidence, academic_evidence=academic_evidence,
                    evidence=evidence, citation_check=citation_check, warnings=list(dict.fromkeys(warnings)), metrics=metrics,
                    metadata=dict(model_id=model_id, use_local_files=use_local_files, local_pdf_evidence_count=len(local_evidence),
                                  remote_pdf_processing_authorized=use_local_files and allow_remote,
                                  research_mode='hybrid' if local_evidence else 'academic',
                                  retrieval_mode=retrieval_mode if use_local_files else None, execution_mode=execution_mode))
