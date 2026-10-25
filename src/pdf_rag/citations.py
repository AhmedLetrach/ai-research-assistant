
import re
from typing import Any


CITATION_PATTERN = re.compile(
    r"\[([^\[\]]+?),\s*p\.\s*(\d+)\]"
)


def extract_citations(answer: str) -> list[dict[str, Any]]:
    """Extract PDF filename and page number citations from an answer."""
    if not isinstance(answer, str):
        raise ValueError("Answer must be a string.")

    citations = []

    for match in CITATION_PATTERN.finditer(answer):
        citations.append(
            {
                "filename": match.group(1).strip(),
                "page_number": int(match.group(2)),
                "text": match.group(0),
            }
        )

    return citations


def validate_citations(
    answer: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Check whether answer citations match the supplied evidence."""
    citations = extract_citations(answer)

    available_sources = {
        (
            item.get("filename"),
            item.get("page_number"),
        )
        for item in evidence
    }

    invalid_citations = [
        citation
        for citation in citations
        if (
            citation["filename"],
            citation["page_number"],
        )
        not in available_sources
    ]

    return {
        "citation_count": len(citations),
        "citations": citations,
        "invalid_citations": invalid_citations,
        "all_citations_valid": (
            len(citations) > 0
            and len(invalid_citations) == 0
        ),
    }
