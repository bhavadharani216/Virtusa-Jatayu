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

    def search(self, query: str, top_k: int = 6) -> list[KeywordMatch]:
        """Return top-k chunks matching the query keywords with positive BM25 scores."""
        if not self._bm25 or not self._chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        raw_scores = self._bm25.get_scores(query_tokens)
        scored_indices = sorted(
            range(len(self._chunks)),
            key=lambda idx: float(raw_scores[idx]),
            reverse=True,
        )

        matches: list[KeywordMatch] = []
        for idx in scored_indices[:top_k]:
            score = float(raw_scores[idx])
            if score > 0.0:
                matches.append(KeywordMatch(chunk=self._chunks[idx], score=score))
        return matches
