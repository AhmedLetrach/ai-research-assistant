
import pytest

from src.pdf_rag.chunker import chunk_document


def make_document(pages):
    return {
        "document_id": "paper-001",
        "filename": "paper.pdf",
        "pages": [
            {"page_number": number, "text": text}
            for number, text in pages
        ],
    }


def test_chunk_document_returns_single_chunk_for_short_page():
    document = make_document([(1, "Short research text.")])

    chunks = chunk_document(document, chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 1
    assert chunks[0]["text"] == "Short research text."
    assert chunks[0]["page_number"] == 1
    assert chunks[0]["filename"] == "paper.pdf"


def test_chunk_document_splits_long_text():
    document = make_document([(1, "abcdefghij")])

    chunks = chunk_document(document, chunk_size=4, chunk_overlap=1)

    assert [chunk["text"] for chunk in chunks] == [
        "abcd",
        "defg",
        "ghij",
    ]


def test_chunk_document_preserves_overlap():
    document = make_document([(1, "abcdefghij")])

    chunks = chunk_document(document, chunk_size=4, chunk_overlap=1)

    assert chunks[0]["text"][-1] == chunks[1]["text"][0]


def test_chunk_document_preserves_page_boundaries():
    document = make_document([
        (1, "First page text."),
        (2, "Second page text."),
    ])

    chunks = chunk_document(document, chunk_size=100, chunk_overlap=10)

    assert len(chunks) == 2
    assert chunks[0]["page_number"] == 1
    assert chunks[1]["page_number"] == 2


def test_chunk_document_skips_empty_pages():
    document = make_document([
        (1, "   "),
        (2, "Useful text."),
    ])

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 2


@pytest.mark.parametrize(
    ("chunk_size", "chunk_overlap"),
    [
        (0, 0),
        (-1, 0),
        (100, -1),
        (100, 100),
        (100, 120),
    ],
)
def test_chunk_document_rejects_invalid_parameters(
    chunk_size, chunk_overlap
):
    document = make_document([(1, "Some text.")])

    with pytest.raises(ValueError):
        chunk_document(document, chunk_size, chunk_overlap)


def test_chunk_document_rejects_missing_metadata():
    with pytest.raises(ValueError, match="Document must contain"):
        chunk_document({"pages": []})


def test_chunk_document_rejects_non_string_page_text():
    document = make_document([(1, "Valid text.")])
    document["pages"][0]["text"] = None

    with pytest.raises(ValueError, match="text must be a string"):
        chunk_document(document)
