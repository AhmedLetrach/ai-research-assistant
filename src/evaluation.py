
import re
from typing import Any


CITATION_PATTERN = re.compile(
    r"\[([A-Za-z0-9_-]+)\]"
)


def extract_evidence_ids(answer: str) -> list[str]:
    """Extract unique citation IDs in order of appearance."""

    return list(
        dict.fromkeys(CITATION_PATTERN.findall(answer))
    )


def validate_evidence_ids(
    answer: str,
    retrieved_records: list[dict],
) -> list[str]:
    """Return cited IDs that were not retrieved."""

    retrieved_ids = {
        str(record["id"])
        for record in retrieved_records
        if "id" in record
    }

    cited_ids = set(extract_evidence_ids(answer))

    return sorted(cited_ids - retrieved_ids)


def validate_research_answer(
    answer: str,
    evidence: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate citation membership against supplied evidence."""

    available_ids = {
        str(record["id"])
        for record in evidence
        if record.get("id")
    }

    cited_ids = extract_evidence_ids(answer)

    valid_ids = [
        item for item in cited_ids
        if item in available_ids
    ]

    invalid_ids = [
        item for item in cited_ids
        if item not in available_ids
    ]

    warnings = []

    if invalid_ids:
        warnings.append(
            "Unverified citation IDs: "
            + ", ".join(invalid_ids)
        )

    if evidence and not valid_ids:
        warnings.append(
            "The answer contains no verified evidence citations."
        )

    if not evidence:
        warnings.append(
            "No research evidence was available."
        )

    return {
        "valid_ids": valid_ids,
        "invalid_ids": invalid_ids,
        "citation_count": len(cited_ids),
        "valid_citation_count": len(valid_ids),
        "evidence_count": len(available_ids),
        "is_valid": bool(valid_ids) and not invalid_ids,
        "warnings": warnings,
    }


def sanitize_citations(
    answer: str,
    evidence: list[dict[str, Any]],
) -> str:
    """Replace unknown citation IDs with explicit warnings."""

    available_ids = {
        str(record["id"])
        for record in evidence
        if record.get("id")
    }

    def replace(match: re.Match) -> str:
        citation_id = match.group(1)

        if citation_id in available_ids:
            return match.group(0)

        return "(unverified citation)"

    return CITATION_PATTERN.sub(replace, answer)
