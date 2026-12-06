
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from src.pdf_rag.multi_collection_retriever import (
    MultiCollectionRetriever,
)


@pytest.fixture
def fake_pipeline():
    pipeline = Mock()

    pipeline.collection_manager.list_collections.return_value = [
        {
            "collection_id": "collection-a",
            "name": "Collection A",
        },
        {
            "collection_id": "collection-b",
            "name": "Collection B",
        },
    ]

    pipeline.embedding_model.embed_query.return_value = [
        1.0, 0.0, 0.0
    ]

    store_a = Mock()
    store_a.search.return_value = [
        {
            "filename": "paper_a.pdf",
            "page_number": 1,
            "text": "Passage A1",
            "similarity_score": 0.90,
        },
        {
            "filename": "paper_a.pdf",
            "page_number": 2,
            "text": "Passage A2",
            "similarity_score": 0.60,
        },
    ]

    store_b = Mock()
    store_b.search.return_value = [
        {
            "filename": "paper_b.pdf",
            "page_number": 3,
            "text": "Passage B1",
            "similarity_score": 0.95,
        },
        {
            "filename": "paper_b.pdf",
            "page_number": 4,
            "text": "Passage B2",
            "similarity_score": 0.70,
        },
    ]

    sessions = {
        "collection-a": SimpleNamespace(vector_store=store_a),
        "collection-b": SimpleNamespace(vector_store=store_b),
    }

    pipeline.open_collection.side_effect = sessions.__getitem__

    return pipeline


def test_retrieves_global_top_k(fake_pipeline):
    retriever = MultiCollectionRetriever(fake_pipeline)

    results = retriever.retrieve("research question", top_k=2)

    assert len(results) == 2

    assert results[0]["text"] == "Passage B1"
    assert results[1]["text"] == "Passage A1"

    assert results[0]["similarity_score"] == 0.95
    assert results[1]["similarity_score"] == 0.90


def test_preserves_collection_metadata(fake_pipeline):
    retriever = MultiCollectionRetriever(fake_pipeline)

    results = retriever.retrieve("research question", top_k=1)

    assert results[0]["collection_id"] == "collection-b"
    assert results[0]["collection_name"] == "Collection B"
    assert results[0]["filename"] == "paper_b.pdf"
    assert results[0]["page_number"] == 3


def test_computes_query_embedding_once(fake_pipeline):
    retriever = MultiCollectionRetriever(fake_pipeline)

    retriever.retrieve("research question")

    fake_pipeline.embedding_model.embed_query.assert_called_once_with(
        "research question"
    )


def test_searches_all_collections(fake_pipeline):
    retriever = MultiCollectionRetriever(fake_pipeline)

    retriever.retrieve("research question")

    assert fake_pipeline.open_collection.call_count == 2

    fake_pipeline.open_collection.assert_any_call("collection-a")
    fake_pipeline.open_collection.assert_any_call("collection-b")


def test_applies_minimum_similarity(fake_pipeline):
    retriever = MultiCollectionRetriever(fake_pipeline)

    results = retriever.retrieve(
        "research question",
        top_k=5,
        min_score=0.85,
    )

    assert len(results) == 2

    assert all(
        item["similarity_score"] >= 0.85
        for item in results
    )


def test_returns_empty_when_no_collections(fake_pipeline):
    fake_pipeline.collection_manager.list_collections.return_value = []

    retriever = MultiCollectionRetriever(fake_pipeline)

    results = retriever.retrieve("research question")

    assert results == []

    fake_pipeline.embedding_model.embed_query.assert_not_called()
    fake_pipeline.open_collection.assert_not_called()


def test_returns_empty_when_no_passage_meets_threshold(fake_pipeline):
    retriever = MultiCollectionRetriever(fake_pipeline)

    results = retriever.retrieve(
        "research question",
        min_score=0.99,
    )

    assert results == []


@pytest.mark.parametrize("query", ["", "   ", None])
def test_rejects_invalid_query(fake_pipeline, query):
    retriever = MultiCollectionRetriever(fake_pipeline)

    with pytest.raises(ValueError):
        retriever.retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_rejects_invalid_top_k(fake_pipeline, top_k):
    retriever = MultiCollectionRetriever(fake_pipeline)

    with pytest.raises(ValueError):
        retriever.retrieve("research question", top_k=top_k)


@pytest.mark.parametrize(
    "min_score",
    [-1.1, 1.1, float("nan"), float("inf"), True],
)
def test_rejects_invalid_min_score(fake_pipeline, min_score):
    retriever = MultiCollectionRetriever(fake_pipeline)

    with pytest.raises(ValueError):
        retriever.retrieve(
            "research question",
            min_score=min_score,
        )


def test_reports_collection_loading_failure(fake_pipeline):
    fake_pipeline.open_collection.side_effect = ValueError(
        "Collection index is unreadable."
    )

    retriever = MultiCollectionRetriever(fake_pipeline)

    with pytest.raises(ValueError, match="unreadable"):
        retriever.retrieve("research question")
