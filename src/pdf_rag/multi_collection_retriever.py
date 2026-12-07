
import math
from typing import Any, TYPE_CHECKING

if TYPE_CHECKING:
    from src.pdf_rag.pipeline import PDFRAGPipeline


class MultiCollectionRetriever:
    """Search across persistent PDF collections using local embeddings."""

    def __init__(self, pipeline: "PDFRAGPipeline"):
        self.pipeline = pipeline

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Return globally ranked passages from all saved collections."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if min_score is not None:
            if (
                not isinstance(min_score, (int, float))
                or isinstance(min_score, bool)
                or not math.isfinite(min_score)
                or not -1.0 <= min_score <= 1.0
            ):
                raise ValueError(
                    "min_score must be between -1.0 and 1.0."
                )

        collections = (
            self.pipeline.collection_manager.list_collections()
        )

        if not collections:
            return []

        # Compute the query embedding only once.
        query_embedding = self.pipeline.embedding_model.embed_query(
            query.strip()
        )

        candidates = []

        for collection in collections:
            collection_id = collection["collection_id"]

            session = self.pipeline.open_collection(collection_id)

            results = session.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
            )

            for result in results:
                score = result["similarity_score"]

                if min_score is not None and score < min_score:
                    continue

                candidates.append(
                    {
                        **result,
                        "collection_id": collection_id,
                        "collection_name": collection["name"],
                    }
                )

        candidates.sort(
            key=lambda item: item["similarity_score"],
            reverse=True,
        )

        return candidates[:top_k]
