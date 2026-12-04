"""Document chunking utilities preserving metadata and character offsets."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DocumentChunk(BaseModel):
    """A single chunk of cleaned text linked back to its source document."""

    chunk_id: str
    doc_id: str
    chunk_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    char_start: int = Field(ge=0)
    char_end: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Choose a clean boundary (paragraph, sentence, or word) before max_end."""
    if max_end >= len(text):
        return len(text)

    window = text[start:max_end]
    min_acceptable = max(len(window) // 2, 1)

    for delimiter in ("\n\n", "\n", ". ", "? ", "! ", "; ", " "):
        idx = window.rfind(delimiter)
        if idx >= min_acceptable:
            return start + idx + len(delimiter)

    return max_end


def chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = 500,
    chunk_overlap: int = 75,
    metadata: dict[str, Any] | None = None,
) -> list[DocumentChunk]:
    """Split text into overlapping chunks while preserving source metadata."""
    cleaned = text.strip()
    if not cleaned:
        return []

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    base_meta = dict(metadata or {})
    chunks: list[DocumentChunk] = []
    start = 0
    index = 0
    text_len = len(cleaned)

    while start < text_len:
        max_end = min(start + chunk_size, text_len)
        end = _find_split_point(cleaned, start, max_end)
        if end <= start:
            end = max_end

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_chunk_{index:04d}",
                    doc_id=doc_id,
                    chunk_index=index,
                    text=piece,
                    char_start=start,
                    char_end=end,
                    metadata=dict(base_meta),
                )
            )
            index += 1

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Snap overlap start to a whole-word boundary so chunks never begin mid-word (e.g. "orward")
        if next_start < text_len and not cleaned[next_start].isspace() and not cleaned[next_start - 1].isspace():
            word_start = next_start
            while word_start > start and not cleaned[word_start - 1].isspace():
                word_start -= 1
            if word_start > start and (end - word_start) <= chunk_overlap + 40:
                next_start = word_start
            else:
                while next_start < end and not cleaned[next_start].isspace():
                    next_start += 1
        # Advance past leading whitespace for the next chunk
        while next_start < text_len and cleaned[next_start].isspace():
            next_start += 1
        start = next_start

    return chunks
