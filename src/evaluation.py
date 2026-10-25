
import re


def validate_evidence_ids(
    answer: str,
    retrieved_records: list[dict],
) -> list[str]:
    """Return evidence IDs cited by the answer but not retrieved."""

    retrieved_ids = {
        str(record["id"])
        for record in retrieved_records
        if "id" in record
    }

    cited_ids = set(
        re.findall(r"\[([A-Za-z0-9_-]+)\]", answer)
    )

    return sorted(cited_ids - retrieved_ids)
