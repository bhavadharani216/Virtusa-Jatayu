"""BM25 keyword-based retrieval over document chunks."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

from src.ingestion.chunker import DocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "is",
        "it",
        "many",
        "may",
        "of",
        "on",
        "or",
        "per",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
    }
)


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words/numbers, filtering common stopwords."""
    tokens = _TOKEN_RE.findall(text.lower())
    filtered = [t for t in tokens if t not in _STOPWORDS]
    return filtered or tokens


class KeywordMatch(BaseModel):
    """A single keyword search match from BM25."""

    chunk: DocumentChunk
    score: float = Field(ge=0.0)


class BM25KeywordSearch:
    """In-memory BM25Okapi index built over stored document chunks."""

    def __init__(self, chunks: list[DocumentChunk] | None = None) -> None:
        self._chunks: list[DocumentChunk] = []
        self._bm25: BM25Okapi | None = None
        if chunks:
            self.build_index(chunks)

    def build_index(self, chunks: list[DocumentChunk]) -> None:
        """Rebuild the BM25 index from a list of DocumentChunk objects."""
        self._chunks = list(chunks)
        if not self._chunks:
            self._bm25 = None
            return

        tokenized_corpus = [
            tokenize(f"{chunk.metadata.get('doc_name', '')} {chunk.text}")
            for chunk in self._chunks
        ]
        self._bm25 = BM25Okapi(tokenized_corpus)

    def search(
        self,
        query: str,
        top_k: int = 6,
        doc_ids: list[str] | None = None,
    ) -> list[KeywordMatch]:
        """Return top-k chunks matching query keywords, optionally scoped to `doc_ids`."""
        if not self._chunks:
            return []

        if doc_ids is not None:
            allowed = set(doc_ids)
            if not allowed:
                return []
            scoped_chunks = [c for c in self._chunks if c.doc_id in allowed]
            if not scoped_chunks:
                return []
            scoped_tokens = [
                tokenize(f"{chunk.metadata.get('doc_name', '')} {chunk.text}")
                for chunk in scoped_chunks
            ]
            bm25_index = BM25Okapi(scoped_tokens)
        else:
            scoped_chunks = self._chunks
            bm25_index = self._bm25

        if not bm25_index:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        raw_scores = bm25_index.get_scores(query_tokens)
        scored_indices = sorted(
            range(len(scoped_chunks)),
            key=lambda idx: float(raw_scores[idx]),
            reverse=True,
        )

        matches: list[KeywordMatch] = []
        for idx in scored_indices[:top_k]:
            score = float(raw_scores[idx])
            if score > 0.0:
                matches.append(KeywordMatch(chunk=scoped_chunks[idx], score=score))
        return matches
