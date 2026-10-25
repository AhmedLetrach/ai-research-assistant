
from typing import Any


def chunk_document(
    document: dict[str, Any],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> list[dict[str, Any]]:
    """
    Split an extracted PDF document into overlapping text chunks.

    Each chunk retains its document ID, filename, and source page number.

    Args:
        document: Output from pdf_loader.load_pdf().
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of characters shared between adjacent chunks.

    Returns:
        A list of chunk dictionaries.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size.")

    required_fields = {"document_id", "filename", "pages"}

    if not required_fields.issubset(document):
        raise ValueError(
            f"Document must contain these fields: {sorted(required_fields)}"
        )

    chunks = []
    step = chunk_size - chunk_overlap

    for page in document["pages"]:
        page_number = page.get("page_number")
        text = page.get("text", "")

        if not isinstance(text, str):
            raise ValueError("Each page's text must be a string.")

        text = text.strip()

        if not text:
            continue

        start = 0

        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": f"{document['document_id']}::p{page_number}::c{len(chunks) + 1}",
                        "document_id": document["document_id"],
                        "filename": document["filename"],
                        "page_number": page_number,
                        "chunk_index": len(chunks),
                        "text": chunk_text,
                    }
                )

            if end == len(text):
                break

            start += step

    return chunks
