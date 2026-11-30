"""Document ingestion package for TruthGuard."""

from src.ingestion.chunker import DocumentChunk, chunk_text
from src.ingestion.metadata_manager import (
    DocumentMetadata,
    MetadataRepository,
    extract_metadata_heuristics,
)
from src.ingestion.pdf_extractor import (
    ExtractionError,
    ExtractionResult,
    extract_text_from_file,
    extract_text_from_pdf_bytes,
    extract_text_from_txt_bytes,
)
from src.ingestion.pipeline import IngestionPipeline, IngestionResult
from src.ingestion.text_cleaner import clean_text

__all__ = [
    "DocumentChunk",
    "chunk_text",
    "DocumentMetadata",
    "MetadataRepository",
    "extract_metadata_heuristics",
    "ExtractionError",
    "ExtractionResult",
    "extract_text_from_file",
    "extract_text_from_pdf_bytes",
    "extract_text_from_txt_bytes",
    "IngestionPipeline",
    "IngestionResult",
    "clean_text",
]
