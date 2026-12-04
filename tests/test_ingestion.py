"""Unit tests for Phase 2 document ingestion, validation, extraction, and metadata."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from config.settings import AppSettings
from scripts.create_sample_data import create_sample_documents
from src.ingestion import (
    ExtractionError,
    IngestionPipeline,
    MetadataRepository,
    chunk_text,
    clean_text,
    extract_metadata_heuristics,
)
from src.utils import FileValidationError, sanitize_filename, validate_upload


def _build_pdf_bytes(text: str) -> bytes:
    """Create a valid in-memory PDF containing the provided text using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_test_settings(tmp_path: Path) -> AppSettings:
    return AppSettings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        sample_docs_dir=tmp_path / "data" / "sample_documents",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        chroma_dir=tmp_path / "data" / "chroma_db",
        db_path=tmp_path / "data" / "truthguard.db",
        logs_dir=tmp_path / "logs",
        chunk_size=180,
        chunk_overlap=30,
    )


def test_sanitize_filename_prevents_path_traversal() -> None:
    assert sanitize_filename("../../etc/passwd.txt") == "passwd.txt"
    assert sanitize_filename(r"C:\secret\folder\HR Policy (v2).pdf") == "HR_Policy_v2_.pdf"


def test_validate_upload_rejects_bad_type_oversize_and_fake_pdf() -> None:
    with pytest.raises(FileValidationError):
        validate_upload("script.exe", b"hello", max_upload_mb=5)

    with pytest.raises(FileValidationError):
        validate_upload("empty.txt", b"", max_upload_mb=5)

    with pytest.raises(FileValidationError):
        validate_upload("big.txt", b"a" * (2 * 1024 * 1024), max_upload_mb=1)

    with pytest.raises(FileValidationError):
        validate_upload("fake.pdf", b"Not actually a PDF", max_upload_mb=5)


def test_clean_text_and_chunk_text_preserve_numbers_and_overlap() -> None:
    raw = "Employ-\nees can carry\x00 forward   12 leave days.\r\n\r\n\r\nSee Section 4.2."
    cleaned = clean_text(raw)
    assert "Employees can carry forward 12 leave days." in cleaned
    assert "\x00" not in cleaned

    long_text = " ".join(f"Sentence {i} states a clear rule." for i in range(25))
    chunks = chunk_text(long_text, doc_id="doc_1", chunk_size=150, chunk_overlap=30, metadata={"doc_name": "test.txt"})
    assert len(chunks) > 1
    assert all(c.doc_id == "doc_1" for c in chunks)
    assert all(c.metadata["doc_name"] == "test.txt" for c in chunks)


def test_ingest_valid_pdf_and_retrieve_from_sqlite(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)

    pdf_bytes = _build_pdf_bytes(
        "HR Policy Revision v2\nPublication Date: March 2025\n"
        "Applies To: All full-time employees\n"
        "Employees can carry forward 12 leave days.\n"
        "This revision explicitly supersedes HR Policy v1."
    )
    result = pipeline.ingest_bytes("HR_Policy_Revision_v2.pdf", pdf_bytes)

    assert result.metadata.processing_status == "PROCESSED"
    assert result.metadata.doc_type == "policy_revision"
    assert result.metadata.version == "v2"
    assert result.metadata.publication_date == "2025-03-01"
    assert result.metadata.authority_level == "authoritative_policy"
    assert any("HR Policy v1" in s for s in result.metadata.supersedes)
    assert result.metadata.chunk_count >= 1

    stored_doc = pipeline.repository.get_document(result.metadata.doc_id)
    assert stored_doc is not None
    assert "12 leave days" in (pipeline.repository.get_extracted_text(stored_doc.doc_id) or "")


def test_ingest_malformed_pdf_raises_extraction_error(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)

    corrupt_pdf = b"%PDF-1.4\n%%% corrupted binary stream without valid xref or objects"
    with pytest.raises(ExtractionError):
        pipeline.ingest_bytes("broken.pdf", corrupt_pdf)


def test_missing_metadata_is_not_fabricated() -> None:
    meta = extract_metadata_heuristics(
        doc_name="notes.txt",
        text="Employees receive a yearly wellness stipend.",
    )
    assert meta.doc_type == "other"
    assert meta.authority_level == "unknown"
    assert meta.version is None
    assert meta.publication_date is None
    assert meta.effective_date is None
    assert meta.applicability is None
    assert meta.supersedes == []


def test_update_document_metadata_syncs_chunks(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    pipeline = IngestionPipeline(settings=settings)

    result = pipeline.ingest_bytes(
        "notes.txt",
        b"Employees receive a yearly wellness stipend.",
    )
    updated = pipeline.repository.update_document_metadata(
        result.metadata.doc_id,
        {"version": "v3", "effective_date": "2025-04-01", "doc_type": "policy"},
    )
    assert updated is not None
    assert updated.version == "v3"
    assert updated.effective_date == "2025-04-01"

    chunks = pipeline.repository.get_chunks(result.metadata.doc_id)
    assert chunks[0].metadata["version"] == "v3"
    assert chunks[0].metadata["effective_date"] == "2025-04-01"


def test_create_sample_documents_and_ingest_all(tmp_path: Path) -> None:
    settings = _make_test_settings(tmp_path)
    sample_paths = create_sample_documents(output_dir=settings.sample_docs_dir)
    assert len(sample_paths) == 5

    pipeline = IngestionPipeline(settings=settings)
    docs = [pipeline.ingest_file(path) for path in sample_paths]
    by_name = {d.metadata.doc_name: d.metadata for d in docs}

    assert by_name["HR_Policy_v1.txt"].publication_date == "2025-01-01"
    assert by_name["HR_Policy_v1.txt"].version == "v1"
    assert by_name["HR_FAQ.txt"].doc_type == "faq"
    assert by_name["HR_FAQ.txt"].authority_level == "informational_faq"
    assert by_name["HR_Policy_Revision_v2.txt"].version == "v2"
    assert by_name["HR_Policy_Revision_v2.txt"].publication_date == "2025-03-01"
    assert any("HR Policy v1" in s for s in by_name["HR_Policy_Revision_v2.txt"].supersedes)


def test_chunk_text_snaps_overlap_to_word_boundary_and_parses_verbose_version_date() -> None:
    v2_text = (
        "Title: Employee Leave Carry Forward Policy – Revision 2\n"
        "Document ID: HR-POL-002\n"
        "Document Type: Official Policy Revision\n"
        "Version: Version 2\n"
        "Publication Date: 01 March 2025\n"
        "Effective Date: 15 April 2025\n"
        "Issued By: Human Resources Department\n"
        "Applies To: All employees\n"
        "Supersedes: HR-POL-001 – Version 1\n"
        "Policy Details:\n"
        "Employees are permitted to carry forward a maximum of 12 unused annual leave days to the next calendar year.\n"
        "Any unused leave exceeding 12 days will expire at the end of the calendar year.\n"
        "This revision explicitly supersedes Version 1 of the Employee Leave Carry Forward Policy.\n"
        "All other provisions of the previous policy remain unchanged."
    )
    meta = extract_metadata_heuristics(doc_name="Leave_Revision.pdf", text=v2_text)
    assert meta.version == "v2"
    assert meta.publication_date == "2025-03-01"
    assert meta.effective_date == "2025-04-15"
    assert "HR-POL-001 – Version 1" in meta.supersedes

    chunks = chunk_text(v2_text, doc_id=meta.doc_id, chunk_size=500, chunk_overlap=75)
    assert len(chunks) == 2
    # Second chunk must begin on a whole word (never mid-word like "orward")
    assert not chunks[1].text.startswith("orward")
    assert chunks[1].char_start == 0 or v2_text[chunks[1].char_start - 1].isspace()
