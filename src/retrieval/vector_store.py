"""ChromaDB persistent vector store wrapper preserving document metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import chromadb
from pydantic import BaseModel, Field

from src.ingestion.chunker import DocumentChunk


class VectorMatch(BaseModel):
    """A single semantic match returned by ChromaDB."""

    chunk_id: str
    doc_id: str
    text: str
    score: float = Field(ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ChromaVectorStore:
    """Manages storage and similarity search over document chunks in ChromaDB."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "truthguard_chunks",
    ) -> None:
        self.persist_directory = persist_directory
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self._client = chromadb.PersistentClient(path=str(self.persist_directory))
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _sanitize_metadata(chunk: DocumentChunk) -> dict[str, str | int | float | bool]:
        """Convert chunk metadata into Chroma-compatible scalar values."""
        clean: dict[str, str | int | float | bool] = {
            "doc_id": chunk.doc_id,
            "chunk_index": chunk.chunk_index,
        }
        for key, value in chunk.metadata.items():
            if value is None:
                clean[key] = ""
            elif isinstance(value, (str, int, float, bool)):
                clean[key] = value
            elif isinstance(value, list):
                clean[key] = ", ".join(str(v) for v in value)
            else:
                clean[key] = str(value)
        return clean

    def upsert_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Insert or update document chunks and their embeddings in ChromaDB."""
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        self._collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings,
            documents=[c.text for c in chunks],
            metadatas=[self._sanitize_metadata(c) for c in chunks],
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 6,
        doc_ids: list[str] | None = None,
    ) -> list[VectorMatch]:
        """Search ChromaDB for the top-k semantically closest chunks, optionally scoped to `doc_ids`."""
        if doc_ids is not None and len(doc_ids) == 0:
            return []

        total = self._collection.count()
        if total == 0:
            return []

        where_filter = None
        if doc_ids is not None:
            unique_ids = list(dict.fromkeys(doc_ids))
            where_filter = (
                {"doc_id": unique_ids[0]}
                if len(unique_ids) == 1
                else {"doc_id": {"$in": unique_ids}}
            )

        effective_k = min(top_k, total)
        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_embedding],
            "n_results": effective_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if where_filter is not None:
            query_kwargs["where"] = where_filter

        result = self._collection.query(**query_kwargs)

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        matches: list[VectorMatch] = []
        for chunk_id, text, meta, dist in zip(ids, docs, metas, distances):
            # Cosine distance in Chroma is in [0, 2]; convert to similarity in [0, 1]
            similarity = max(0.0, min(1.0, 1.0 - float(dist)))
            meta_dict = dict(meta or {})
            matches.append(
                VectorMatch(
                    chunk_id=chunk_id,
                    doc_id=str(meta_dict.get("doc_id", "")),
                    text=text or "",
                    score=similarity,
                    metadata=meta_dict,
                )
            )
        return matches

    def delete_by_doc_id(self, doc_id: str) -> None:
        """Remove all indexed chunks belonging to a document."""
        if self._collection.count() == 0:
            return
        self._collection.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        """Return total number of indexed chunks in the vector collection."""
        return self._collection.count()

    def reset(self) -> None:
        """Delete and recreate the ChromaDB collection cleanly."""
        self._client.delete_collection(name=self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
