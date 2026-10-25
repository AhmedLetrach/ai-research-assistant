
import numpy as np
import pytest

from src.pdf_rag.embeddings import LocalEmbeddingModel


class FakeSentenceTransformer:
    """Small deterministic model for unit testing."""

    def __init__(self, model_name):
        self.model_name = model_name

    def encode(
        self,
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ):
        vectors = []

        for text in texts:
            # Deterministic, non-zero test vector.
            value = float(len(text))
            vector = np.array([value, 1.0, 2.0], dtype=np.float32)

            if normalize_embeddings:
                vector = vector / np.linalg.norm(vector)

            vectors.append(vector)

        return np.vstack(vectors)


def test_embed_texts_returns_float32_vectors(monkeypatch):
    monkeypatch.setattr(
        "src.pdf_rag.embeddings.SentenceTransformer",
        FakeSentenceTransformer,
    )

    embedder = LocalEmbeddingModel()
    vectors = embedder.embed_texts(["first passage", "second passage"])

    assert isinstance(vectors, np.ndarray)
    assert vectors.shape == (2, 3)
    assert vectors.dtype == np.float32


def test_embed_texts_normalizes_vectors(monkeypatch):
    monkeypatch.setattr(
        "src.pdf_rag.embeddings.SentenceTransformer",
        FakeSentenceTransformer,
    )

    embedder = LocalEmbeddingModel()
    vectors = embedder.embed_texts(["test passage"])

    assert np.linalg.norm(vectors[0]) == pytest.approx(1.0)


def test_embed_query_returns_one_vector(monkeypatch):
    monkeypatch.setattr(
        "src.pdf_rag.embeddings.SentenceTransformer",
        FakeSentenceTransformer,
    )

    embedder = LocalEmbeddingModel()
    vector = embedder.embed_query("What is retrieval augmented generation?")

    assert vector.shape == (3,)
    assert vector.dtype == np.float32


@pytest.mark.parametrize("texts", [[], ["valid", ""], ["   "], [None]])
def test_embed_texts_rejects_invalid_input(texts):
    embedder = LocalEmbeddingModel()

    with pytest.raises(ValueError):
        embedder.embed_texts(texts)


@pytest.mark.parametrize("query", ["", "   ", None])
def test_embed_query_rejects_invalid_input(query):
    embedder = LocalEmbeddingModel()

    with pytest.raises(ValueError):
        embedder.embed_query(query)


def test_model_is_loaded_only_once(monkeypatch):
    monkeypatch.setattr(
        "src.pdf_rag.embeddings.SentenceTransformer",
        FakeSentenceTransformer,
    )

    embedder = LocalEmbeddingModel()

    embedder.embed_texts(["first"])
    first_model = embedder._model

    embedder.embed_texts(["second"])

    assert embedder._model is first_model
