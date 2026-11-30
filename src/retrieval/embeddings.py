"""Embedding service using Sentence Transformers with lazy model initialization."""

from __future__ import annotations

from typing import Protocol

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for embedding providers (real SentenceTransformer or test doubles)."""

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of texts into float vectors."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Encode a single query string into a float vector."""
        ...


class SentenceTransformerEmbeddings:
    """Local Sentence-Transformers embedding generator."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer embedding model: %s", self.model_name)
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Encode a list of passage strings into normalized float vectors."""
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode a single search query into a normalized float vector."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query string cannot be empty.")
        return self.embed_texts([cleaned])[0]
