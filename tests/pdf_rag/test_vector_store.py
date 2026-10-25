
import numpy as np
import pytest

from src.pdf_rag.vector_store import FaissVectorStore


def make_chunk(text, page_number=1):
    return {
        "chunk_id": f"chunk-{page_number}-{text[:4]}",
        "document_id": "paper-001",
        "filename": "paper.pdf",
        "page_number": page_number,
        "text": text,
    }


def test_add_chunks_and_check_size():
    store = FaissVectorStore(dimension=3)

    chunks = [make_chunk("first"), make_chunk("second")]
    embeddings = np.array(
        [[1, 0, 0], [0, 1, 0]],
        dtype=np.float32,
    )

    store.add_chunks(chunks, embeddings)

    assert store.size == 2


def test_search_returns_most_similar_chunk_first():
    store = FaissVectorStore(dimension=3)

    chunks = [
        make_chunk("about cooking"),
        make_chunk("about machine learning"),
        make_chunk("about gardening"),
    ]

    embeddings = np.array(
        [
            [0, 1, 0],
            [1, 0, 0],
            [0, 0, 1],
        ],
        dtype=np.float32,
    )

    store.add_chunks(chunks, embeddings)
    results = store.search(np.array([0.9, 0.1, 0], dtype=np.float32), top_k=2)

    assert len(results) == 2
    assert results[0]["text"] == "about machine learning"
    assert results[0]["similarity_score"] > results[1]["similarity_score"]


def test_search_preserves_source_metadata():
    store = FaissVectorStore(dimension=2)
    chunk = make_chunk("retrieval evidence", page_number=7)

    store.add_chunks(
        [chunk],
        np.array([[1, 0]], dtype=np.float32),
    )

    result = store.search(np.array([1, 0], dtype=np.float32))[0]

    assert result["filename"] == "paper.pdf"
    assert result["page_number"] == 7
    assert result["document_id"] == "paper-001"
    assert result["similarity_score"] == pytest.approx(1.0)


def test_search_returns_empty_list_for_empty_store():
    store = FaissVectorStore(dimension=3)

    assert store.search(np.array([1, 0, 0], dtype=np.float32)) == []


def test_search_limits_results_to_available_chunks():
    store = FaissVectorStore(dimension=2)

    store.add_chunks(
        [make_chunk("only chunk")],
        np.array([[1, 0]], dtype=np.float32),
    )

    results = store.search(np.array([1, 0], dtype=np.float32), top_k=10)

    assert len(results) == 1


def test_add_chunks_rejects_mismatched_counts():
    store = FaissVectorStore(dimension=2)

    with pytest.raises(ValueError, match="number of embeddings"):
        store.add_chunks(
            [make_chunk("first"), make_chunk("second")],
            np.array([[1, 0]], dtype=np.float32),
        )


def test_add_chunks_rejects_wrong_dimensions():
    store = FaissVectorStore(dimension=3)

    with pytest.raises(ValueError, match="dimension"):
        store.add_chunks(
            [make_chunk("text")],
            np.array([[1, 0]], dtype=np.float32),
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        np.array([[0, 0]], dtype=np.float32),
        np.array([[np.nan, 1]], dtype=np.float32),
        np.array([[np.inf, 1]], dtype=np.float32),
    ],
)
def test_add_chunks_rejects_invalid_vectors(embeddings):
    store = FaissVectorStore(dimension=2)

    with pytest.raises(ValueError):
        store.add_chunks([make_chunk("text")], embeddings)


def test_add_chunks_rejects_empty_text():
    store = FaissVectorStore(dimension=2)

    with pytest.raises(ValueError, match="non-empty text"):
        store.add_chunks(
            [make_chunk("   ")],
            np.array([[1, 0]], dtype=np.float32),
        )


@pytest.mark.parametrize("top_k", [0, -1])
def test_search_rejects_invalid_top_k(top_k):
    store = FaissVectorStore(dimension=2)

    with pytest.raises(ValueError, match="top_k"):
        store.search(np.array([1, 0], dtype=np.float32), top_k=top_k)


def test_search_rejects_wrong_query_dimension():
    store = FaissVectorStore(dimension=3)

    with pytest.raises(ValueError, match="dimension"):
        store.search(np.array([1, 0], dtype=np.float32))


def test_save_and_load_preserve_search_results(tmp_path):
    store = FaissVectorStore(dimension=3)

    chunks = [
        make_chunk("machine learning"),
        make_chunk("cooking recipes", page_number=2),
    ]

    embeddings = np.array(
        [[1, 0, 0], [0, 1, 0]],
        dtype=np.float32,
    )

    store.add_chunks(chunks, embeddings)
    store.save(tmp_path)

    loaded_store = FaissVectorStore.load(tmp_path)
    results = loaded_store.search(np.array([1, 0, 0], dtype=np.float32))

    assert loaded_store.size == 2
    assert results[0]["text"] == "machine learning"
    assert results[0]["page_number"] == 1
    assert results[0]["similarity_score"] == pytest.approx(1.0)


def test_load_rejects_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        FaissVectorStore.load(tmp_path)


def test_save_rejects_empty_store(tmp_path):
    store = FaissVectorStore(dimension=3)

    with pytest.raises(ValueError, match="empty"):
        store.save(tmp_path)
