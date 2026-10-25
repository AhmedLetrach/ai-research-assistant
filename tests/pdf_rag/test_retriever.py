
import numpy as np
import pytest

from src.pdf_rag.retriever import PDFRetriever
from src.pdf_rag.vector_store import FaissVectorStore


class FakeEmbeddingModel:
    """Deterministic embeddings for tests; no model download required."""

    def embed_query(self, query):
        mapping = {
            "neural networks": [1.0, 0.0],
            "database systems": [0.0, 1.0],
            "general question": [0.7, 0.7],
        }
        return np.array(mapping.get(query, [1.0, 0.0]), dtype=np.float32)

    def embed_texts(self, texts):
        mapping = {
            "Neural network methods": [1.0, 0.0],
            "Database indexing": [0.0, 1.0],
            "Neural network evaluation": [0.9, 0.1],
        }
        return np.array(
            [mapping[text] for text in texts],
            dtype=np.float32,
        )


def make_chunks():
    return [
        {
            "chunk_id": "paper-a-page-1-chunk-0",
            "document_id": "paper-a",
            "filename": "paper_a.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": "Neural network methods",
        },
        {
            "chunk_id": "paper-b-page-2-chunk-1",
            "document_id": "paper-b",
            "filename": "paper_b.pdf",
            "page_number": 2,
            "chunk_index": 1,
            "text": "Database indexing",
        },
        {
            "chunk_id": "paper-a-page-3-chunk-2",
            "document_id": "paper-a",
            "filename": "paper_a.pdf",
            "page_number": 3,
            "chunk_index": 2,
            "text": "Neural network evaluation",
        },
    ]


def make_retriever():
    chunks = make_chunks()
    embedding_model = FakeEmbeddingModel()
    embeddings = embedding_model.embed_texts(
        [chunk["text"] for chunk in chunks]
    )

    store = FaissVectorStore(dimension=embeddings.shape[1])
    store.add_chunks(chunks, embeddings)

    return PDFRetriever(store, embedding_model)


def test_retrieve_returns_relevant_chunks_in_rank_order():
    retriever = make_retriever()

    results = retriever.retrieve("neural networks", top_k=3)

    assert len(results) == 3
    assert results[0]["filename"] == "paper_a.pdf"
    assert results[0]["page_number"] == 1
    assert results[0]["similarity_score"] >= results[1]["similarity_score"]


def test_retrieve_preserves_page_and_document_metadata():
    results = make_retriever().retrieve("database systems")

    assert results[0]["document_id"] == "paper-b"
    assert results[0]["filename"] == "paper_b.pdf"
    assert results[0]["page_number"] == 2
    assert "similarity_score" in results[0]


def test_retrieve_respects_top_k():
    results = make_retriever().retrieve("neural networks", top_k=1)

    assert len(results) == 1



def test_retrieve_filters_by_min_score():
    results = make_retriever().retrieve(
        "neural networks",
        top_k=3,
        min_score=0.999,
    )

    assert len(results) == 1
    assert all(
        result["similarity_score"] >= 0.999
        for result in results
    )



@pytest.mark.parametrize("query", ["", "   ", None])
def test_retrieve_rejects_empty_query(query):
    with pytest.raises(ValueError, match="query"):
        make_retriever().retrieve(query)


@pytest.mark.parametrize("top_k", [0, -1, True])
def test_retrieve_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="top_k"):
        make_retriever().retrieve("neural networks", top_k=top_k)


@pytest.mark.parametrize("min_score", [-1.1, 1.1, float("nan"), True])
def test_retrieve_rejects_invalid_min_score(min_score):
    with pytest.raises(ValueError, match="min_score"):
        make_retriever().retrieve(
            "neural networks",
            min_score=min_score,
        )


def test_retrieve_from_temporary_chunks():
    retriever = PDFRetriever(
        vector_store=FaissVectorStore(dimension=2),
        embedding_model=FakeEmbeddingModel(),
    )

    results = retriever.retrieve_from_chunks(
        query="neural networks",
        chunks=make_chunks(),
        top_k=2,
    )

    assert len(results) == 2
    assert results[0]["filename"] == "paper_a.pdf"


def test_retrieve_from_temporary_chunks_does_not_modify_original_store():
    retriever = PDFRetriever(
        vector_store=FaissVectorStore(dimension=2),
        embedding_model=FakeEmbeddingModel(),
    )

    retriever.retrieve_from_chunks(
        query="neural networks",
        chunks=make_chunks(),
    )

    assert retriever.vector_store.size == 0


def test_retrieve_from_temporary_chunks_rejects_empty_chunks():
    retriever = make_retriever()

    with pytest.raises(ValueError, match="chunks"):
        retriever.retrieve_from_chunks("neural networks", [])


def test_retrieve_from_temporary_chunks_rejects_invalid_chunk():
    retriever = make_retriever()

    with pytest.raises(ValueError, match="chunk"):
        retriever.retrieve_from_chunks(
            "neural networks",
            [{"text": ""}],
        )
