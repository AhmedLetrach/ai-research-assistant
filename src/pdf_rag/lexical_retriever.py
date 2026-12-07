
from __future__ import annotations

import hashlib
import json
from typing import Any


def rust_engine_available() -> bool:
    """Check whether the optional native extension is installed."""
    try:
        from research_engine import BM25Index, tokenize
    except ImportError:
        return False

    return callable(BM25Index) and callable(tokenize)


class LexicalRetriever:
    """Reusable native BM25 index over local text chunks."""

    def __init__(self):
        self._index = None
        self._chunks = []
        self._fingerprint = None

    @staticmethod
    def _calculate_fingerprint(
        chunks: list[dict[str, Any]],
    ) -> str:
        payload = json.dumps(
            chunks,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")

        return hashlib.sha256(payload).hexdigest()

    def prepare(
        self,
        chunks: list[dict[str, Any]],
    ) -> None:
        """Build or reuse the index for the supplied corpus."""
        if not chunks:
            self.clear()
            return

        fingerprint = self._calculate_fingerprint(chunks)

        if (
            self._index is not None
            and fingerprint == self._fingerprint
        ):
            return

        try:
            from research_engine import BM25Index, tokenize
        except ImportError as exc:
            raise RuntimeError(
                "The Rust retrieval engine is not installed. "
                "Use semantic retrieval or install research_engine."
            ) from exc

        prepared_chunks = [
            dict(chunk) for chunk in chunks
        ]

        texts = [
            chunk["text"] for chunk in prepared_chunks
        ]

        if not any(tokenize(text) for text in texts):
            self.clear()
            return

        index = BM25Index(texts)

        # Publish the new cache only after successful construction.
        self._index = index
        self._chunks = prepared_chunks
        self._fingerprint = fingerprint

    def retrieve(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return passages ranked by BM25."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k <= 0
        ):
            raise ValueError("top_k must be a positive integer.")

        if not chunks:
            return []

        self.prepare(chunks)

        if self._index is None:
            return []

        from research_engine import tokenize

        if not tokenize(query):
            return []

        results = self._index.search(
            query.strip(),
            top_k=top_k,
        )

        return [
            {
                **self._chunks[position],
                "bm25_score": float(score),
                "retrieval_method": "lexical",
            }
            for position, score in results
        ]

    def clear(self) -> None:
        """Release the cached native index."""
        self._index = None
        self._chunks = []
        self._fingerprint = None
