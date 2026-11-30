"""Text extraction utilities for PDF and TXT documents using PyMuPDF."""

from __future__ import annotations

from pathlib import Path

import pymupdf
from pydantic import BaseModel, Field


class ExtractionError(Exception):
    """Raised when text cannot be extracted from a document."""


class ExtractionResult(BaseModel):
    """Result of extracting raw text from a document."""

    text: str
    page_count: int = Field(ge=1)
    char_count: int = Field(ge=0)
    pages: list[str] = Field(default_factory=list)


def extract_text_from_pdf_bytes(content_bytes: bytes, filename: str = "document.pdf") -> ExtractionResult:
    """Extract text page-by-page from PDF bytes via PyMuPDF."""
    try:
        doc = pymupdf.open(stream=content_bytes, filetype="pdf")
    except Exception as exc:
        raise ExtractionError(f"Failed to open PDF '{filename}': {exc}") from exc

    try:
        if doc.is_encrypted:
            raise ExtractionError(f"PDF '{filename}' is password-protected/encrypted.")
        if doc.page_count == 0:
            raise ExtractionError(f"PDF '{filename}' contains 0 pages.")

        pages: list[str] = []
        for page in doc:
            page_text = page.get_text("text") or ""
            pages.append(page_text)

        combined = "\n\n".join(p.strip() for p in pages if p.strip())
        if not combined.strip():
            raise ExtractionError(
                f"PDF '{filename}' contains no extractable text (it may be a scanned image)."
            )

        return ExtractionResult(
            text=combined,
            page_count=doc.page_count,
            char_count=len(combined),
            pages=pages,
        )
    finally:
        doc.close()


def extract_text_from_txt_bytes(content_bytes: bytes, filename: str = "document.txt") -> ExtractionResult:
    """Decode plain-text bytes safely using common text encodings."""
    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = content_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise ExtractionError(f"Unable to decode text file '{filename}' with supported encodings.")

    if not decoded.strip():
        raise ExtractionError(f"Text file '{filename}' contains no readable text.")

    return ExtractionResult(
        text=decoded,
        page_count=1,
        char_count=len(decoded),
        pages=[decoded],
    )


def extract_text_from_file(file_path: Path) -> ExtractionResult:
    """Extract text from a PDF or TXT file on disk."""
    if not file_path.exists():
        raise ExtractionError(f"File not found: {file_path.name}")

    ext = file_path.suffix.lower()
    raw_bytes = file_path.read_bytes()
    if ext == ".pdf":
        return extract_text_from_pdf_bytes(raw_bytes, filename=file_path.name)
    if ext == ".txt":
        return extract_text_from_txt_bytes(raw_bytes, filename=file_path.name)
    raise ExtractionError(f"Unsupported extension '{ext}' for text extraction.")
