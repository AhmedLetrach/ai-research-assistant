
import pytest
from reportlab.pdfgen import canvas

from src.pdf_rag.pdf_loader import load_pdf, load_pdfs


def create_test_pdf(path, page_texts):
    """Create a small PDF with the requested text on each page."""
    document = canvas.Canvas(str(path))

    for text in page_texts:
        document.drawString(72, 750, text)
        document.showPage()

    document.save()


def test_load_pdf_extracts_text_and_metadata(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    create_test_pdf(pdf_path, ["Introduction to RAG"])

    result = load_pdf(pdf_path)

    assert result["filename"] == "paper.pdf"
    assert result["page_count"] == 1
    assert result["pages"][0]["page_number"] == 1
    assert "Introduction to RAG" in result["pages"][0]["text"]


def test_load_pdf_preserves_page_numbers(tmp_path):
    pdf_path = tmp_path / "paper.pdf"
    create_test_pdf(
        pdf_path,
        ["First page content", "Second page content", "Third page content"],
    )

    result = load_pdf(pdf_path)

    assert result["page_count"] == 3
    assert [page["page_number"] for page in result["pages"]] == [1, 2, 3]
    assert "Second page content" in result["pages"][1]["text"]


def test_load_pdf_missing_file(tmp_path):
    missing_path = tmp_path / "missing.pdf"

    with pytest.raises(FileNotFoundError):
        load_pdf(missing_path)


def test_load_pdf_rejects_non_pdf_file(tmp_path):
    text_path = tmp_path / "document.txt"
    text_path.write_text("Not a PDF", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a PDF"):
        load_pdf(text_path)


def test_load_pdf_rejects_invalid_pdf(tmp_path):
    invalid_path = tmp_path / "invalid.pdf"
    invalid_path.write_bytes(b"This is not a valid PDF")

    with pytest.raises(ValueError, match="Could not read PDF"):
        load_pdf(invalid_path)


def test_load_pdf_rejects_pdf_without_extractable_text(tmp_path):
    pdf_path = tmp_path / "empty.pdf"
    create_test_pdf(pdf_path, ["   "])

    with pytest.raises(ValueError, match="No extractable text"):
        load_pdf(pdf_path)


def test_load_pdfs_loads_multiple_documents(tmp_path):
    first_pdf = tmp_path / "first.pdf"
    second_pdf = tmp_path / "second.pdf"

    create_test_pdf(first_pdf, ["First paper"])
    create_test_pdf(second_pdf, ["Second paper"])

    results = load_pdfs([first_pdf, second_pdf])

    assert len(results) == 2
    assert results[0]["filename"] == "first.pdf"
    assert results[1]["filename"] == "second.pdf"


def test_load_pdfs_rejects_empty_list():
    with pytest.raises(ValueError, match="At least one PDF"):
        load_pdfs([])
