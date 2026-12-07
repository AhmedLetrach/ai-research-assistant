import json
from unittest.mock import Mock

import pytest

from src.pdf_rag.multi_collection_retriever import MultiCollectionRetriever
from src.research_orchestrator import ResearchOrchestrator


@pytest.fixture
def retriever(tmp_path):
    pipeline = Mock()
    pipeline.collection_manager.collections_dir = tmp_path
    pipeline.collection_manager.list_collections.return_value = [
        {'collection_id': 'a', 'name': 'A'},
        {'collection_id': 'b', 'name': 'B'},
    ]
    chunks = [{'filename': 'excluded.pdf', 'text': 'retrieval', 'page_number': 1},
              {'filename': 'selected.pdf', 'text': 'retrieval evidence', 'page_number': 2}]
    for cid in ('a', 'b'):
        path = tmp_path / cid / 'vector_store'
        path.mkdir(parents=True)
        (path / 'chunks.json').write_text(json.dumps({'chunks': chunks}), encoding='utf-8')
    store = pipeline.open_collection.return_value.vector_store
    store.size = 2
    store.search.return_value = [dict(chunk, chunk_position=i, similarity_score=0.9-i*0.1) for i, chunk in enumerate(chunks)]
    return MultiCollectionRetriever(pipeline)


def test_semantic_filters_before_top_k(retriever):
    results = retriever.retrieve('retrieval', top_k=1, selected_documents=[('a', 'selected.pdf')])
    assert len(results) == 1
    assert results[0]['filename'] == 'selected.pdf'
    assert results[0]['collection_id'] == 'a'
    retriever.pipeline.open_collection.assert_called_once_with('a')
    assert retriever.pipeline.open_collection.return_value.vector_store.search.call_args.kwargs['top_k'] == 2


@pytest.mark.parametrize('mode', ['lexical', 'hybrid'])
def test_native_selection(retriever, mode):
    pytest.importorskip('research_engine')
    results = retriever.retrieve('retrieval', retrieval_mode=mode, selected_documents=[('a', 'selected.pdf')])
    assert results
    assert all((r['collection_id'], r['filename']) == ('a', 'selected.pdf') for r in results)
    if mode == 'lexical':
        retriever.pipeline.open_collection.assert_not_called()
        retriever.pipeline.embedding_model.embed_query.assert_not_called()


@pytest.mark.parametrize('mode', ['semantic', 'lexical', 'hybrid'])
def test_empty_selection(retriever, mode):
    assert retriever.retrieve('retrieval', retrieval_mode=mode, selected_documents=[]) == []
    retriever.pipeline.embedding_model.embed_query.assert_not_called()
    retriever.pipeline.open_collection.assert_not_called()


def test_selection_excludes_private_history():
    runner = Mock(return_value='answer')
    retriever = Mock()
    retriever.retrieve.return_value = [{'collection_id': 'a', 'filename': 'selected.pdf'}]
    orchestrator = ResearchOrchestrator(retriever, workflow_runner=runner)
    orchestrator.run('question', 'model', use_local_files=True, allow_remote=True,
                     selected_documents=[('a', 'selected.pdf')],
                     conversation_history=[{'role': 'assistant', 'content': 'private', 'contains_private_context': True}])
    assert runner.call_args.kwargs['conversation_history'] == []
    assert retriever.retrieve.call_args.kwargs['selected_documents'] == [('a', 'selected.pdf')]


def test_out_of_scope_evidence_never_reaches_runner():
    runner = Mock()
    retriever = Mock()
    retriever.retrieve.return_value = [{'collection_id': 'b', 'filename': 'excluded.pdf'}]
    orchestrator = ResearchOrchestrator(retriever, workflow_runner=runner)
    with pytest.raises(RuntimeError, match='outside document selection'):
        orchestrator.run('question', 'model', use_local_files=True, allow_remote=True,
                         selected_documents=[('a', 'selected.pdf')])
    runner.assert_not_called()
