from pathlib import Path
from typing import Any

from pypdf import PdfReader


def load_pdf(pdf_path: str | Path) -> dict[str, Any]:
    """
    Extract text from a single PDF, preserving its original page numbers.

    Page numbers are 1-based.

    Returns:
        A dictionary containing document metadata and extracted pages.

    Raises:
        FileNotFoundError: If the PDF does not exist.
        ValueError: If the file is invalid, encrypted, or contains no
                    extractable text.
    """
    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"The supplied path is not a file: {path}"
        )

    if path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a PDF file, received: {path.name}"
        )

    try:
        with path.open("rb") as pdf_file:
            document = PdfReader(pdf_file)

            if document.is_encrypted:
                raise ValueError(
                    f"The PDF is password-protected: {path.name}"
                )

            pages = []

            for page_number, page in enumerate(
                document.pages,
                start=1,
            ):
                text = (page.extract_text() or "").strip()

                pages.append(
                    {
                        "page_number": page_number,
                        "text": text,
                    }
                )

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(
            f"Could not read PDF '{path.name}': {exc}"
        ) from exc

    extracted_text = "\n".join(
        page["text"]
        for page in pages
        if page["text"]
    )

    if not extracted_text.strip():
        raise ValueError(
            f"No extractable text found in '{path.name}'. "
            "The PDF may be scanned and require OCR."
        )

    return {
        "document_id": path.resolve().as_uri(),
        "filename": path.name,
        "file_path": str(path.resolve()),
        "page_count": len(pages),
        "pages": pages,
    }


def load_pdfs(
    pdf_paths: list[str | Path],
) -> list[dict[str, Any]]:
    """
    Extract text from multiple PDFs.

    Each successfully loaded PDF produces one document dictionary.
    An invalid PDF raises an exception rather than being silently skipped.
    """
    if not pdf_paths:
        raise ValueError(
            "At least one PDF path must be provided."
        )

    return [load_pdf(path) for path in pdf_paths]