"""Document metadata models, heuristic extraction, and SQLite persistence."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from src.ingestion.chunker import DocumentChunk

DocType = Literal["policy", "policy_revision", "faq", "memo", "guideline", "other"]
AuthorityLevel = Literal[
    "authoritative_policy",
    "informational_faq",
    "memo_guidance",
    "draft",
    "unknown",
]
ProcessingStatus = Literal["UPLOADED", "PROCESSED", "FAILED"]

_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_DAY_MONTH_YEAR_RE = re.compile(
    r"\b(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})\b"
)
_MONTH_DAY_YEAR_RE = re.compile(
    r"\b([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})\b"
)
_MONTH_YEAR_RE = re.compile(r"\b([A-Za-z]+)\s+(\d{4})\b")
_VERSION_RE = re.compile(
    r"(?:version|rev(?:ision)?|policy)\s*[:#-]?\s*(?:(?:version|rev(?:ision)?)\s+)?(v?\d+(?:\.\d+)*)|(?:^|[_\-\s])(v\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
_SUPERSEDES_RE = re.compile(
    r"(?:explicitly\s+)?(?:supersedes|replaces|overrides)\s*[:\-]?\s*([^\n.;]+)",
    re.IGNORECASE,
)
_APPLICABILITY_RE = re.compile(
    r"(?:applies\s+to|applicability|scope)\s*[:\-]\s*([^\n]+)",
    re.IGNORECASE,
)
_SOURCE_RE = re.compile(
    r"(?:source|issuer|issued\s+by|department)\s*[:\-]\s*([^\n]+)",
    re.IGNORECASE,
)


class DocumentMetadata(BaseModel):
    """Structured metadata describing an ingested document."""

    doc_id: str
    doc_name: str
    doc_type: DocType = "other"
    version: str | None = None
    publication_date: str | None = None
    effective_date: str | None = None
    source_info: str | None = None
    authority_level: AuthorityLevel = "unknown"
    applicability: str | None = None
    supersedes: list[str] = Field(default_factory=list)
    file_path: str | None = None
    file_hash: str | None = None
    processing_status: ProcessingStatus = "UPLOADED"
    error_message: str | None = None
    page_count: int = 0
    chunk_count: int = 0
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


def compute_file_hash(content_bytes: bytes) -> str:
    """Return SHA-256 hex digest of document bytes."""
    return hashlib.sha256(content_bytes).hexdigest()


def generate_doc_id(doc_name: str, file_hash: str) -> str:
    """Build a readable deterministic document ID from name and content hash."""
    slug = re.sub(r"[^a-z0-9]+", "_", Path(doc_name).stem.lower()).strip("_")
    slug = slug[:32] or "doc"
    return f"{slug}_{file_hash[:8]}"


def _parse_date_from_text(snippet: str) -> str | None:
    """Parse ISO, Month DD YYYY, or Month YYYY date into YYYY-MM-DD."""
    iso_match = _ISO_DATE_RE.search(snippet)
    if iso_match:
        return f"{iso_match.group(1)}-{iso_match.group(2)}-{iso_match.group(3)}"

    mdy_match = _MONTH_DAY_YEAR_RE.search(snippet)
    if mdy_match:
        month_num = _MONTHS.get(mdy_match.group(1).lower())
        if month_num:
            day = int(mdy_match.group(2))
            year = int(mdy_match.group(3))
            if 1 <= day <= 31:
                return f"{year:04d}-{month_num:02d}-{day:02d}"

    dmy_match = _DAY_MONTH_YEAR_RE.search(snippet)
    if dmy_match:
        month_num = _MONTHS.get(dmy_match.group(2).lower())
        if month_num:
            day = int(dmy_match.group(1))
            year = int(dmy_match.group(3))
            if 1 <= day <= 31:
                return f"{year:04d}-{month_num:02d}-{day:02d}"

    my_match = _MONTH_YEAR_RE.search(snippet)
    if my_match:
        month_num = _MONTHS.get(my_match.group(1).lower())
        if month_num:
            year = int(my_match.group(2))
            return f"{year:04d}-{month_num:02d}-01"

    return None


def _extract_labeled_date(text: str, labels: tuple[str, ...]) -> str | None:
    """Find a date near explicit labels such as 'Publication Date:' or 'Effective Date:'."""
    for label in labels:
        pattern = re.compile(rf"{label}\s*[:\-]\s*([^\n]+)", re.IGNORECASE)
        match = pattern.search(text)
        if match:
            parsed = _parse_date_from_text(match.group(1))
            if parsed:
                return parsed
    return None


def extract_metadata_heuristics(
    doc_name: str,
    text: str,
    file_path: str | None = None,
    file_hash: str | None = None,
) -> DocumentMetadata:
    """Infer document metadata from filename and text without inventing missing fields."""
    combined_header = f"{doc_name}\n{text[:1500]}".lower()

    # Determine document type & authority
    if "revision" in combined_header or "amendment" in combined_header or "supersedes" in text.lower():
        doc_type: DocType = "policy_revision"
        authority_level: AuthorityLevel = "authoritative_policy"
    elif "faq" in combined_header or "frequently asked" in combined_header:
        doc_type = "faq"
        authority_level = "informational_faq"
    elif "policy" in combined_header or "handbook" in combined_header:
        doc_type = "policy"
        authority_level = "authoritative_policy"
    elif "memo" in combined_header:
        doc_type = "memo"
        authority_level = "memo_guidance"
    elif "guideline" in combined_header:
        doc_type = "guideline"
        authority_level = "memo_guidance"
    else:
        doc_type = "other"
        authority_level = "unknown"

    # Extract version
    version: str | None = None
    ver_match = _VERSION_RE.search(f"{doc_name}\n{text[:800]}")
    if ver_match:
        raw_ver = (ver_match.group(1) or ver_match.group(2) or "").strip()
        if raw_ver:
            version = raw_ver if raw_ver.lower().startswith("v") else f"v{raw_ver}"

    # Extract publication & effective dates
    pub_date = _extract_labeled_date(text, ("publication date", "published", "date"))
    if pub_date is None:
        # Fallback: inspect the top header lines only to avoid random dates in body text
        pub_date = _parse_date_from_text(text[:500])

    eff_date = _extract_labeled_date(text, ("effective date", "effective from", "effective"))

    # Extract applicability and source info if explicitly labeled
    applicability: str | None = None
    app_match = _APPLICABILITY_RE.search(text)
    if app_match:
        applicability = app_match.group(1).strip()

    source_info: str | None = None
    src_match = _SOURCE_RE.search(text)
    if src_match:
        source_info = src_match.group(1).strip()

    # Extract explicit supersession targets
    supersedes: list[str] = []
    for sup_match in _SUPERSEDES_RE.finditer(text):
        target = sup_match.group(1).strip().rstrip(".,;")
        if target and target not in supersedes:
            supersedes.append(target)

    effective_hash = file_hash or compute_file_hash(text.encode("utf-8"))
    doc_id = generate_doc_id(doc_name, effective_hash)

    return DocumentMetadata(
        doc_id=doc_id,
        doc_name=doc_name,
        doc_type=doc_type,
        version=version,
        publication_date=pub_date,
        effective_date=eff_date,
        source_info=source_info,
        authority_level=authority_level,
        applicability=applicability,
        supersedes=supersedes,
        file_path=file_path,
        file_hash=effective_hash,
    )


class MetadataRepository:
    """SQLite persistence layer for document metadata, extracted text, and chunks."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    doc_name TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    version TEXT,
                    publication_date TEXT,
                    effective_date TEXT,
                    source_info TEXT,
                    authority_level TEXT NOT NULL,
                    applicability TEXT,
                    supersedes_json TEXT NOT NULL DEFAULT '[]',
                    file_path TEXT,
                    file_hash TEXT,
                    processing_status TEXT NOT NULL,
                    error_message TEXT,
                    page_count INTEGER NOT NULL DEFAULT 0,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    extracted_text TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    char_start INTEGER NOT NULL,
                    char_end INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents (doc_id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _row_to_metadata(row: sqlite3.Row) -> DocumentMetadata:
        return DocumentMetadata(
            doc_id=row["doc_id"],
            doc_name=row["doc_name"],
            doc_type=row["doc_type"],
            version=row["version"],
            publication_date=row["publication_date"],
            effective_date=row["effective_date"],
            source_info=row["source_info"],
            authority_level=row["authority_level"],
            applicability=row["applicability"],
            supersedes=json.loads(row["supersedes_json"] or "[]"),
            file_path=row["file_path"],
            file_hash=row["file_hash"],
            processing_status=row["processing_status"],
            error_message=row["error_message"],
            page_count=row["page_count"],
            chunk_count=row["chunk_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def upsert_document(
        self,
        metadata: DocumentMetadata,
        extracted_text: str | None = None,
    ) -> DocumentMetadata:
        """Insert or update a document metadata record and optional extracted text."""
        now = datetime.now(timezone.utc).isoformat()
        metadata = metadata.model_copy(update={"updated_at": now})

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    doc_id, doc_name, doc_type, version, publication_date,
                    effective_date, source_info, authority_level, applicability,
                    supersedes_json, file_path, file_hash, processing_status,
                    error_message, page_count, chunk_count, extracted_text,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    doc_name = excluded.doc_name,
                    doc_type = excluded.doc_type,
                    version = excluded.version,
                    publication_date = excluded.publication_date,
                    effective_date = excluded.effective_date,
                    source_info = excluded.source_info,
                    authority_level = excluded.authority_level,
                    applicability = excluded.applicability,
                    supersedes_json = excluded.supersedes_json,
                    file_path = excluded.file_path,
                    file_hash = excluded.file_hash,
                    processing_status = excluded.processing_status,
                    error_message = excluded.error_message,
                    page_count = excluded.page_count,
                    chunk_count = excluded.chunk_count,
                    extracted_text = COALESCE(excluded.extracted_text, documents.extracted_text),
                    updated_at = excluded.updated_at
                """,
                (
                    metadata.doc_id,
                    metadata.doc_name,
                    metadata.doc_type,
                    metadata.version,
                    metadata.publication_date,
                    metadata.effective_date,
                    metadata.source_info,
                    metadata.authority_level,
                    metadata.applicability,
                    json.dumps(metadata.supersedes),
                    metadata.file_path,
                    metadata.file_hash,
                    metadata.processing_status,
                    metadata.error_message,
                    metadata.page_count,
                    metadata.chunk_count,
                    extracted_text,
                    metadata.created_at,
                    metadata.updated_at,
                ),
            )
        return metadata

    def save_chunks(self, doc_id: str, chunks: list[DocumentChunk]) -> None:
        """Replace all stored chunks for a document."""
        with self._connect() as conn:
            conn.execute("DELETE FROM document_chunks WHERE doc_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO document_chunks (
                    chunk_id, doc_id, chunk_index, text, char_start, char_end, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.chunk_index,
                        c.text,
                        c.char_start,
                        c.char_end,
                        json.dumps(c.metadata),
                    )
                    for c in chunks
                ],
            )

    def get_document(self, doc_id: str) -> DocumentMetadata | None:
        """Fetch metadata for a single document by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return self._row_to_metadata(row) if row else None

    def get_extracted_text(self, doc_id: str) -> str | None:
        """Fetch stored extracted text for a document."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT extracted_text FROM documents WHERE doc_id = ?", (doc_id,)
            ).fetchone()
        return row["extracted_text"] if row else None

    def list_documents(self) -> list[DocumentMetadata]:
        """List all documents ordered by newest updated timestamp first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC"
            ).fetchall()
        return [self._row_to_metadata(row) for row in rows]

    def get_chunks(self, doc_id: str | None = None) -> list[DocumentChunk]:
        """Fetch chunks for a specific document or for the entire corpus."""
        with self._connect() as conn:
            if doc_id is not None:
                rows = conn.execute(
                    "SELECT * FROM document_chunks WHERE doc_id = ? ORDER BY chunk_index ASC",
                    (doc_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM document_chunks ORDER BY doc_id ASC, chunk_index ASC"
                ).fetchall()
        return [
            DocumentChunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                chunk_index=row["chunk_index"],
                text=row["text"],
                char_start=row["char_start"],
                char_end=row["char_end"],
                metadata=json.loads(row["metadata_json"] or "{}"),
            )
            for row in rows
        ]

    def update_document_metadata(
        self, doc_id: str, updates: dict[str, Any]
    ) -> DocumentMetadata | None:
        """Update editable metadata fields (version, dates, applicability, supersedes, etc.)
        and propagate updated metadata to stored chunks."""
        existing = self.get_document(doc_id)
        if existing is None:
            return None

        allowed_fields = {
            "doc_name",
            "doc_type",
            "version",
            "publication_date",
            "effective_date",
            "source_info",
            "authority_level",
            "applicability",
            "supersedes",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed_fields}
        updated_doc = existing.model_copy(update=filtered)
        saved_doc = self.upsert_document(updated_doc)

        # Keep chunk metadata synchronized with document metadata
        chunks = self.get_chunks(doc_id=doc_id)
        if chunks:
            chunk_meta = _metadata_for_chunk(saved_doc)
            updated_chunks = [
                c.model_copy(update={"metadata": dict(chunk_meta)}) for c in chunks
            ]
            self.save_chunks(doc_id, updated_chunks)

        return saved_doc

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document and cascade-delete its chunks."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cursor.rowcount > 0

    def clear_documents(self) -> int:
        """Delete all documents and chunks from SQLite while preserving ledger audit history."""
        with self._connect() as conn:
            cursor = conn.execute("DELETE FROM documents")
            return cursor.rowcount


def _metadata_for_chunk(doc: DocumentMetadata) -> dict[str, Any]:
    """Build flat, retrieval-friendly metadata dictionary for each chunk."""
    return {
        "doc_id": doc.doc_id,
        "doc_name": doc.doc_name,
        "doc_type": doc.doc_type,
        "version": doc.version or "",
        "publication_date": doc.publication_date or "",
        "effective_date": doc.effective_date or "",
        "source_info": doc.source_info or "",
        "authority_level": doc.authority_level,
        "applicability": doc.applicability or "",
        "supersedes": ", ".join(doc.supersedes),
    }
