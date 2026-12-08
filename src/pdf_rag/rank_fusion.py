
from typing import Any


def reciprocal_rank_fusion(
    rankings: list[list[dict[str, Any]]],
    top_k: int = 5,
    rank_constant: int = 60,
) -> list[dict[str, Any]]:
    """Combine retrieval rankings without comparing raw scores."""

    if (
        not isinstance(top_k, int)
        or isinstance(top_k, bool)
        or top_k <= 0
    ):
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(rank_constant, int)
        or isinstance(rank_constant, bool)
        or rank_constant <= 0
    ):
        raise ValueError("rank_constant must be a positive integer.")

    scores = {}
    records = {}

    for ranking in rankings:
        seen = set()

        for rank, item in enumerate(ranking, start=1):
            identity = (
                item.get("collection_id"),
                item["chunk_position"],
            )

            if identity in seen:
                continue

            seen.add(identity)

            scores[identity] = (
                scores.get(identity, 0.0)
                + 1.0 / (rank_constant + rank)
            )

            records[identity] = {
                **records.get(identity, {}),
                **item,
            }

    ordered = sorted(
        scores,
        key=lambda identity: (
            -scores[identity],
            str(identity[0]),
            identity[1],
        ),
    )

    return [
        {
            **records[identity],
            "rrf_score": scores[identity],
            "retrieval_method": "hybrid",
        }
        for identity in ordered[:top_k]
    ]
