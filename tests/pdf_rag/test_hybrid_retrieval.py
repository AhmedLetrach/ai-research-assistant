
import json
from unittest.mock import Mock

import pytest

from src.pdf_rag.lexical_retriever import LexicalRetriever
from src.pdf_rag.rank_fusion import reciprocal_rank_fusion
from src.pdf_rag.multi_collection_retriever import (
    MultiCollectionRetriever,
)


def test_rrf_rewards_agreement():
    semantic = [
        {"chunk_position": 0, "text": "A"},
        {"chunk_position": 1, "text": "B"},
    ]

    lexical = [
        {"chunk_position": 2, "text": "C"},
        {"chunk_position": 1, "text": "B"},
    ]

    results = reciprocal_rank_fusion(
        [semantic, lexical]
    )

    assert results[0]["text"] == "B"


def test_rrf_preserves_collection_identity():
    first = {
        "collection_id": "A",
        "chunk_position": 0,
        "text": "First passage",
    }

    second = {
        "collection_id": "B",
        "chunk_position": 0,
        "text": "Second passage",
    }

    results = reciprocal_rank_fusion(
        [[first], [second]]
    )

    assert len(results) == 2


def test_rrf_preserves_scores():
    semantic = [{
        "chunk_position": 0,
        "similarity_score": 0.9,
    }]

    lexical = [{
        "chunk_position": 0,
        "bm25_score": 2.5,
    }]

    result = reciprocal_rank_fusion(
        [semantic, lexical]
    )[0]

    assert result["similarity_score"] == 0.9
    assert result["bm25_score"] == 2.5
    assert result["rrf_score"] == pytest.approx(
        2 / 61
    )


def test_rrf_empty_rankings():
    assert reciprocal_rank_fusion([[], []]) == []


def test_rrf_top_k():
    ranking = [
        {"chunk_position": i}
        for i in range(10)
    ]

    results = reciprocal_rank_fusion(
        [ranking],
        top_k=3,
    )

    assert len(results) == 3


def test_rrf_ignores_duplicate_passages():
    item = {"chunk_position": 0}

    result = reciprocal_rank_fusion(
        [[item, item]]
    )[0]

    assert result["rrf_score"] == pytest.approx(
        1 / 61
    )


def test_lexical_index_reuse():
    pytest.importorskip("research_engine")

    retriever = LexicalRetriever()

    chunks = [
        {"text": "Python machine learning"},
        {"text": "Rust programming"},
    ]

    retriever.retrieve("Python", chunks)
    first_index = retriever._index

    retriever.retrieve("Rust", chunks)

    assert retriever._index is first_index


def test_lexical_index_rebuild():
    pytest.importorskip("research_engine")

    retriever = LexicalRetriever()

    retriever.retrieve(
        "Python",
        [{"text": "Python"}],
    )

    first_index = retriever._index

    retriever.retrieve(
        "Rust",
        [{"text": "Rust"}],
    )

    assert retriever._index is not first_index


def test_lexical_empty_corpus():
    retriever = LexicalRetriever()

    assert retriever.retrieve("Python", []) == []


def test_lexical_no_match():
    pytest.importorskip("research_engine")

    retriever = LexicalRetriever()

    results = retriever.retrieve(
        "astronomy",
        [{"text": "Python programming"}],
    )

    assert results == []


@pytest.fixture
def saved_collections(tmp_path):
    pipeline = Mock()

    collections = [
        {
            "collection_id": "A",
            "name": "Machine learning",
        },
        {
            "collection_id": "B",
            "name": "Systems programming",
        },
    ]

    pipeline.collection_manager.collections_dir = tmp_path

    pipeline.collection_manager.list_collections.return_value = (
        collections
    )

    for collection, text in zip(
        collections,
        [
            "Python machine learning",
            "Rust systems programming",
        ],
    ):
        directory = (
            tmp_path
            / collection["collection_id"]
            / "vector_store"
        )

        directory.mkdir(parents=True)

        (directory / "chunks.json").write_text(
            json.dumps({
                "dimension": 384,
                "chunks": [{
                    "text": text,
                    "filename": "paper.pdf",
                    "page_number": 1,
                }],
            }),
            encoding="utf-8",
        )

    return pipeline


def test_global_lexical_retrieval(saved_collections):
    pytest.importorskip("research_engine")

    retriever = MultiCollectionRetriever(
        saved_collections
    )

    results = retriever.retrieve(
        "Rust programming",
        retrieval_mode="lexical",
    )

    assert results[0]["collection_id"] == "B"
    assert results[0]["chunk_position"] == 0

    saved_collections.open_collection.assert_not_called()

    saved_collections.embedding_model.embed_query.assert_not_called()


def test_global_hybrid_retrieval(saved_collections):
    pytest.importorskip("research_engine")

    def open_collection(collection_id):
        session = Mock()

        text = (
            "Python machine learning"
            if collection_id == "A"
            else "Rust systems programming"
        )

        session.vector_store.search.return_value = [{
            "text": text,
            "filename": "paper.pdf",
            "page_number": 1,
            "chunk_position": 0,
            "similarity_score": (
                0.9 if collection_id == "B" else 0.7
            ),
        }]

        return session

    saved_collections.open_collection.side_effect = (
        open_collection
    )

    retriever = MultiCollectionRetriever(
        saved_collections
    )

    results = retriever.retrieve(
        "Rust programming",
        retrieval_mode="hybrid",
    )

    assert results[0]["collection_id"] == "B"
    assert results[0]["retrieval_method"] == "hybrid"
    assert "rrf_score" in results[0]
    assert "bm25_score" in results[0]
    assert "similarity_score" in results[0]

    saved_collections.embedding_model.embed_query.assert_called_once()


def test_invalid_retrieval_mode(saved_collections):
    retriever = MultiCollectionRetriever(
        saved_collections
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            "Python",
            retrieval_mode="unknown",
        )


@pytest.mark.parametrize("mode", ["lexical", "hybrid"])
def test_cosine_threshold_not_used_in_other_modes(
    saved_collections,
    mode,
):
    retriever = MultiCollectionRetriever(
        saved_collections
    )

    with pytest.raises(ValueError):
        retriever.retrieve(
            "Python",
            min_score=0.5,
            retrieval_mode=mode,
        )
