
import json
from pathlib import Path
from typing import Any, Sequence

import faiss
import numpy as np


class FaissVectorStore:
    """Store document embeddings and retrieve similar text chunks locally."""

    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("Embedding dimension must be greater than zero.")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[dict[str, Any]] = []

    @property
    def size(self) -> int:
        """Return the number of indexed chunks."""
        return len(self.chunks)

    def add_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
        embeddings: np.ndarray,
    ) -> None:
        """Add text chunks and their embeddings to the index."""
        if not chunks:
            raise ValueError("At least one chunk must be provided.")

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")

        if vectors.shape[0] != len(chunks):
            raise ValueError(
                "The number of embeddings must match the number of chunks."
            )

        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embedding dimension {self.dimension}, "
                f"received {vectors.shape[1]}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain only finite values.")

        if any(not isinstance(chunk, dict) for chunk in chunks):
            raise ValueError("Every chunk must be a dictionary.")

        if any(
            not isinstance(chunk.get("text"), str)
            or not chunk["text"].strip()
            for chunk in chunks
        ):
            raise ValueError("Every chunk must contain non-empty text.")

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms == 0):
            raise ValueError("Embedding vectors cannot be zero vectors.")

        # Normalize a copy so inner-product search measures cosine similarity.
        vectors = np.ascontiguousarray(vectors.copy())
        faiss.normalize_L2(vectors)

        self.index.add(vectors)
        self.chunks.extend(dict(chunk) for chunk in chunks)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Return the most similar chunks, ordered by similarity."""
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query = np.asarray(query_embedding, dtype=np.float32)

        if query.ndim == 1:
            query = query.reshape(1, -1)

        if query.ndim != 2 or query.shape[0] != 1:
            raise ValueError("Query embedding must represent one vector.")

        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Expected query dimension {self.dimension}, "
                f"received {query.shape[1]}."
            )

        if not np.isfinite(query).all():
            raise ValueError("Query embedding must contain finite values.")

        if np.linalg.norm(query[0]) == 0:
            raise ValueError("Query embedding cannot be a zero vector.")

        if self.size == 0:
            return []

        query = np.ascontiguousarray(query.copy())
        faiss.normalize_L2(query)

        scores, indices = self.index.search(
            query,
            min(top_k, self.size),
        )

        results = []

        for score, index_position in zip(scores[0], indices[0]):
            if index_position < 0:
                continue

            result = dict(self.chunks[int(index_position)])
            result["chunk_position"] = int(index_position)
            result["similarity_score"] = float(score)
            results.append(result)

        return results

    def save(self, directory: str | Path) -> None:
        """Persist the FAISS index and chunk metadata to a directory."""
        if self.size == 0:
            raise ValueError("Cannot save an empty vector store.")

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(directory / "index.faiss"))

        metadata_path = directory / "chunks.json"
        with metadata_path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "dimension": self.dimension,
                    "chunks": self.chunks,
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, directory: str | Path) -> "FaissVectorStore":
        """Load a previously saved local vector store."""
        directory = Path(directory)
        index_path = directory / "index.faiss"
        metadata_path = directory / "chunks.json"

        if not index_path.is_file() or not metadata_path.is_file():
            raise FileNotFoundError(
                f"Vector store files not found in: {directory}"
            )

        try:
            with metadata_path.open("r", encoding="utf-8") as file:
                metadata = json.load(file)

            dimension = metadata["dimension"]
            chunks = metadata["chunks"]

            if not isinstance(dimension, int) or dimension <= 0:
                raise ValueError("Invalid embedding dimension in metadata.")

            if not isinstance(chunks, list):
                raise ValueError("Invalid chunks metadata.")

            index = faiss.read_index(str(index_path))

            if index.d != dimension or index.ntotal != len(chunks):
                raise ValueError(
                    "Vector index and chunk metadata are inconsistent."
                )

            store = cls(dimension)
            store.index = index
            store.chunks = chunks

            return store

        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Could not load vector store from '{directory}': {exc}"
            ) from exc
