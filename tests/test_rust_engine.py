
import math

import pytest

research_engine = pytest.importorskip("research_engine")

BM25Index = research_engine.BM25Index
tokenize = research_engine.tokenize


def test_tokenize():
    assert tokenize("Large Language Models!") == [
        "large",
        "language",
        "models",
    ]


def test_tokenize_empty_text():
    assert tokenize("") == []


def test_tokenize_unicode():
    assert tokenize("Évaluation des modèles") == [
        "évaluation",
        "des",
        "modèles",
    ]


def test_index_length():
    index = BM25Index(["Python", "Rust", "SQL"])
    assert len(index) == 3


def test_relevant_document_ranked_first():
    index = BM25Index([
        "Python machine learning",
        "Rust systems programming",
        "Python data science",
    ])

    results = index.search("Rust programming")

    assert results[0][0] == 1
    assert results[0][1] > 0


def test_top_k():
    index = BM25Index([
        "Python programming",
        "Python data science",
        "Python machine learning",
    ])

    assert len(index.search("Python", top_k=2)) == 2


def test_no_matching_documents():
    index = BM25Index(["Python", "Rust"])

    assert index.search("astronomy") == []


def test_scores_are_finite():
    index = BM25Index([
        "Python Python Python",
        "Python programming",
    ])

    results = index.search("Python")

    assert all(
        math.isfinite(score)
        for _, score in results
    )


def test_deterministic_tie_breaking():
    index = BM25Index([
        "Python",
        "Python",
        "Python",
    ])

    results = index.search("Python")

    assert [doc_id for doc_id, _ in results] == [
        0, 1, 2
    ]


def test_repeated_search():
    index = BM25Index([
        "Machine learning",
        "Deep learning",
    ])

    assert index.search("learning") == index.search("learning")


@pytest.mark.parametrize("documents", [
    [],
    [""],
    ["   ", "..."],
])
def test_invalid_documents(documents):
    with pytest.raises(ValueError):
        BM25Index(documents)


@pytest.mark.parametrize("query", ["", " ", "..."])
def test_invalid_query(query):
    index = BM25Index(["Python"])

    with pytest.raises(ValueError):
        index.search(query)


def test_invalid_top_k():
    index = BM25Index(["Python"])

    with pytest.raises(ValueError):
        index.search("Python", top_k=0)


@pytest.mark.parametrize("k1", [
    0.0,
    -1.0,
    float("nan"),
    float("inf"),
])
def test_invalid_k1(k1):
    with pytest.raises(ValueError):
        BM25Index(["Python"], k1=k1)


@pytest.mark.parametrize("b", [
    -0.1,
    1.1,
    float("nan"),
    float("inf"),
])
def test_invalid_b(b):
    with pytest.raises(ValueError):
        BM25Index(["Python"], b=b)
