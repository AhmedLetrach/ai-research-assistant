
from typing import Any, Sequence

import numpy as np

from src.pdf_rag.embeddings import LocalEmbeddingModel
from src.pdf_rag.vector_store import FaissVectorStore


class PDFRetriever:
    """Retrieve relevant PDF passages using local embeddings and FAISS."""

    def __init__(
        self,
        vector_store: FaissVectorStore,
        embedding_model: LocalEmbeddingModel,
    ):
        self.vector_store = vector_store
        self.embedding_model = embedding_model

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return the most relevant passages for a query.

        Args:
            query: The user's question or search query.
            top_k: Maximum number of passages to return.
            min_score: Optional minimum cosine-similarity threshold.
                This assumes the vector store uses normalized embeddings.

        Returns:
            Ranked chunks containing their original metadata and a
            similarity_score field.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if min_score is not None:
            if (
                not isinstance(min_score, (int, float))
                or isinstance(min_score, bool)
                or not np.isfinite(min_score)
                or min_score < -1.0
                or min_score > 1.0
            ):
                raise ValueError("min_score must be between -1.0 and 1.0.")

        query_embedding = self.embedding_model.embed_query(query)

        results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        if min_score is not None:
            results = [
                result
                for result in results
                if result["similarity_score"] >= min_score
            ]

        return results

    
    def retrieve_from_chunks(
        self,
        query: str,
        chunks: Sequence[dict[str, Any]],
        top_k: int = 5,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve passages from supplied chunks without saving an index."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if not chunks:
            raise ValueError("chunks must contain at least one chunk.")

        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
            raise ValueError("top_k must be a positive integer.")

        if min_score is not None:
            if (
                not isinstance(min_score, (int, float))
                or isinstance(min_score, bool)
                or not np.isfinite(min_score)
                or min_score < -1.0
                or min_score > 1.0
            ):
                raise ValueError("min_score must be between -1.0 and 1.0.")

        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError("Every chunk must be a dictionary.")
            if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
                raise ValueError("Every chunk must contain non-empty text.")

        embeddings = self.embedding_model.embed_texts(
            [chunk["text"] for chunk in chunks]
        )
        temporary_store = FaissVectorStore(dimension=embeddings.shape[1])
        temporary_store.add_chunks(chunks, embeddings)

        results = temporary_store.search(
            self.embedding_model.embed_query(query),
            top_k=top_k,
        )

        if min_score is not None:
            results = [
                result for result in results
                if result["similarity_score"] >= min_score
            ]

        return results
