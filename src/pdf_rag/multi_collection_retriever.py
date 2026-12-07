
from __future__ import annotations

import json
import math
from typing import Any, TYPE_CHECKING

from src.pdf_rag.lexical_retriever import LexicalRetriever
from src.pdf_rag.rank_fusion import reciprocal_rank_fusion

if TYPE_CHECKING:
    from src.pdf_rag.pipeline import PDFRAGPipeline


class MultiCollectionRetriever:
    """Search saved collections using semantic, lexical or hybrid retrieval."""

    def __init__(self, pipeline: PDFRAGPipeline):
        self.pipeline = pipeline
        self.lexical_retriever = LexicalRetriever()

    @staticmethod
    def _validate_inputs(
        query,
        top_k,
        min_score,
        retrieval_mode,
    ):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if retrieval_mode not in {
            "semantic",
            "lexical",
            "hybrid",
        }:
            raise ValueError("Invalid retrieval mode.")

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

            if retrieval_mode != "semantic":
                raise ValueError(
                    "min_score is only supported for "
                    "semantic retrieval."
                )

    def _retrieve_semantic(
        self,
        query: str,
        collections: list[dict[str, Any]],
        top_k: int,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve globally ranked semantic candidates."""

        query_embedding = (
            self.pipeline.embedding_model.embed_query(query)
        )

        candidates = []

        for collection in collections:
            collection_id = collection["collection_id"]

            session = self.pipeline.open_collection(
                collection_id
            )

            results = session.vector_store.search(
                query_embedding=query_embedding,
                top_k=top_k,
            )

            for result in results:
                score = result["similarity_score"]

                if (
                    min_score is not None
                    and score < min_score
                ):
                    continue

                candidates.append({
                    **result,
                    "collection_id": collection_id,
                    "collection_name": collection["name"],
                })

        candidates.sort(
            key=lambda item: item["similarity_score"],
            reverse=True,
        )

        return candidates[:top_k]

    def _load_lexical_chunks(
        self,
        collections: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Read persisted text chunks without loading FAISS."""

        chunks = []

        for collection in collections:
            collection_id = collection["collection_id"]

            metadata_path = (
                self.pipeline.collection_manager.collections_dir
                / collection_id
                / "vector_store"
                / "chunks.json"
            )

            with metadata_path.open(
                "r", encoding="utf-8"
            ) as file:
                metadata = json.load(file)

            collection_chunks = metadata["chunks"]

            if not isinstance(collection_chunks, list):
                raise ValueError("Invalid collection chunks.")

            for position, chunk in enumerate(
                collection_chunks
            ):
                if (
                    not isinstance(chunk, dict)
                    or not isinstance(chunk.get("text"), str)
                    or not chunk["text"].strip()
                ):
                    raise ValueError(
                        "Invalid chunk in saved collection."
                    )

                chunks.append({
                    **chunk,
                    "chunk_position": position,
                    "collection_id": collection_id,
                    "collection_name": collection["name"],
                })

        return chunks

    def _retrieve_lexical(
        self,
        query: str,
        collections: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        chunks = self._load_lexical_chunks(collections)

        return self.lexical_retriever.retrieve(
            query=query,
            chunks=chunks,
            top_k=top_k,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        min_score: float | None = None,
        retrieval_mode: str = "semantic",
    ) -> list[dict[str, Any]]:
        """Retrieve passages using the selected ranking strategy."""

        self._validate_inputs(
            query,
            top_k,
            min_score,
            retrieval_mode,
        )

        collections = (
            self.pipeline.collection_manager.list_collections()
        )

        if not collections:
            self.lexical_retriever.clear()
            return []

        query = query.strip()

        if retrieval_mode == "semantic":
            return self._retrieve_semantic(
                query=query,
                collections=collections,
                top_k=top_k,
                min_score=min_score,
            )

        if retrieval_mode == "lexical":
            return self._retrieve_lexical(
                query=query,
                collections=collections,
                top_k=top_k,
            )

        # Retrieve a larger candidate pool before fusion.
        candidate_k = max(20, top_k * 3)

        lexical_results = self._retrieve_lexical(
            query=query,
            collections=collections,
            top_k=candidate_k,
        )

        semantic_results = self._retrieve_semantic(
            query=query,
            collections=collections,
            top_k=candidate_k,
        )

        return reciprocal_rank_fusion(
            rankings=[
                semantic_results,
                lexical_results,
            ],
            top_k=top_k,
        )
