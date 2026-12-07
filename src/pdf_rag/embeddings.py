
from typing import Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class LocalEmbeddingModel:
    """Generate text embeddings using a locally running model."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME):
        self.model_name = model_name
        self._model = None

    def _load_model(self) -> None:
        """Import and initialize the model only when required."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)

    def embed_texts(
        self,
        texts: Sequence[str],
        normalize: bool = True,
    ) -> "np.ndarray":
        """
        Convert texts into a 2D array of embedding vectors.

        Returns:
            An array with shape (number of texts, embedding dimensions).
        """
        if not texts:
            raise ValueError("At least one text must be provided.")

        if any(
            not isinstance(text, str) or not text.strip()
            for text in texts
        ):
            raise ValueError("Every text must be a non-empty string.")

        import numpy as np

        self._load_model()

        embeddings = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=normalize,
            show_progress_bar=False,
        )

        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> "np.ndarray":
        """Convert a single query into one embedding vector."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("The query must be a non-empty string.")

        return self.embed_texts([query])[0]
