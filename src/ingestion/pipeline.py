"""End-to-end document ingestion pipeline (validate, extract, clean, chunk, store)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from config.settings import AppSettings, get_settings
from src.ingestion.chunker import DocumentChunk, chunk_text
from src.ingestion.metadata_manager import (
    DocumentMetadata,
    MetadataRepository,
    _metadata_for_chunk,
    compute_file_hash,
    extract_metadata_heuristics,
)
from src.ingestion.pdf_extractor import (
    ExtractionError,
    extract_text_from_pdf_bytes,
    extract_text_from_txt_bytes,
)
from src.ingestion.text_cleaner import clean_text
from src.utils.file_validation import validate_upload
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class IngestionResult(BaseModel):
    """Output summary produced after ingesting a document."""

    metadata: DocumentMetadata
    cleaned_text: str
    chunks: list[DocumentChunk]


class IngestionPipeline:
    """Coordinates validation, extraction, cleaning, chunking, and metadata persistence."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        repository: MetadataRepository | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.repository = repository or MetadataRepository(self.settings.db_path)

    def ingest_bytes(
        self,
        filename: str,
        content_bytes: bytes,
        metadata_overrides: dict[str, Any] | None = None,
        save_upload: bool = True,
    ) -> IngestionResult:
        """Validate, extract, clean, chunk, and store an uploaded PDF or TXT document."""
        safe_name, ext = validate_upload(
            filename=filename,
            content_bytes=content_bytes,
            allowed_extensions=self.settings.allowed_extensions,
            max_upload_mb=self.settings.max_upload_mb,
        )
        file_hash = compute_file_hash(content_bytes)

        stored_path: str | None = None
        if save_upload:
            target_path = self.settings.uploads_dir / f"{file_hash[:8]}_{safe_name}"
            target_path.write_bytes(content_bytes)
            stored_path = str(target_path)

        try:
            if ext == ".pdf":
                extraction = extract_text_from_pdf_bytes(content_bytes, filename=safe_name)
            else:
                extraction = extract_text_from_txt_bytes(content_bytes, filename=safe_name)
        except ExtractionError as exc:
            logger.warning("Extraction failed for '%s': %s", safe_name, exc)
            raise

        cleaned = clean_text(extraction.text)
        if not cleaned:
            raise ExtractionError(f"Document '{safe_name}' produced empty text after cleaning.")

        doc_meta = extract_metadata_heuristics(
            doc_name=safe_name,
            text=cleaned,
            file_path=stored_path,
            file_hash=file_hash,
        )

        if metadata_overrides:
            allowed_overrides = {
                k: v
                for k, v in metadata_overrides.items()
                if k
                in {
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
                and v is not None
            }
            if allowed_overrides:
                doc_meta = doc_meta.model_copy(update=allowed_overrides)

        chunks = chunk_text(
            text=cleaned,
            doc_id=doc_meta.doc_id,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            metadata=_metadata_for_chunk(doc_meta),
        )

        doc_meta = doc_meta.model_copy(
            update={
                "processing_status": "PROCESSED",
                "page_count": extraction.page_count,
                "chunk_count": len(chunks),
                "error_message": None,
            }
        )

        saved_meta = self.repository.upsert_document(doc_meta, extracted_text=cleaned)
        self.repository.save_chunks(saved_meta.doc_id, chunks)

        logger.info(
            "Ingested document doc_id=%s name='%s' pages=%d chunks=%d status=%s",
            saved_meta.doc_id,
            saved_meta.doc_name,
            saved_meta.page_count,
            saved_meta.chunk_count,
            saved_meta.processing_status,
        )

        return IngestionResult(
            metadata=saved_meta,
            cleaned_text=cleaned,
            chunks=chunks,
        )

    def ingest_file(
        self,
        file_path: Path,
        metadata_overrides: dict[str, Any] | None = None,
        save_upload: bool = False,
    ) -> IngestionResult:
        """Ingest an existing PDF or TXT file from disk."""
        if not file_path.exists():
            raise FileNotFoundError(f"Input file does not exist: {file_path}")
        content_bytes = file_path.read_bytes()
        return self.ingest_bytes(
            filename=file_path.name,
            content_bytes=content_bytes,
            metadata_overrides=metadata_overrides,
            save_upload=save_upload,
        )
