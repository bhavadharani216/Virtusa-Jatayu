"""End-to-end TruthGuard multi-agent QA orchestration service."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from config.settings import AppSettings, get_settings
from scripts.create_sample_data import create_sample_documents
from src.agents import CriticAgent, SynthesizerAgent
from src.ingestion import DocumentMetadata, IngestionPipeline, IngestionResult, MetadataRepository
from src.ledger import LedgerEntry, LedgerService
from src.llm import LlamaCppClient
from src.retrieval import EmbeddingProvider, RetrievedEvidence, RetrieverAgent
from src.utils.logging_config import get_logger
from src.verification import ResolutionEngine, ResolutionResult, SynthesizerOutput, VerificationReport

logger = get_logger(__name__)


class TruthGuardResponse(BaseModel):
    """Complete multi-agent response returned for a user question."""

    question: str
    evidence: list[RetrievedEvidence]
    synthesizer_output: SynthesizerOutput
    verification_report: VerificationReport
    resolution: ResolutionResult
    ledger_entry: LedgerEntry
    latency_ms: float


class TruthGuardService:
    """Coordinates ingestion, hybrid retrieval, synthesis, critique, resolution, and ledger."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        llm_client: LlamaCppClient | None = None,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()

        self.repository = MetadataRepository(self.settings.db_path)
        self.ingestion = IngestionPipeline(
            settings=self.settings,
            repository=self.repository,
        )
        self.retriever = RetrieverAgent(
            settings=self.settings,
            repository=self.repository,
            embedder=embedder,
        )
        self.llm_client = llm_client or LlamaCppClient(config=self.settings.llm)
        self.synthesizer = SynthesizerAgent(llm_client=self.llm_client)
        self.critic = CriticAgent(llm_client=self.llm_client)
        self.resolver = ResolutionEngine()
        self.ledger = LedgerService(self.settings.db_path)

    def ingest_and_index_bytes(
        self,
        filename: str,
        content_bytes: bytes,
        metadata_overrides: dict[str, Any] | None = None,
        save_upload: bool = True,
    ) -> IngestionResult:
        """Ingest uploaded document bytes and index chunks for hybrid retrieval."""
        result = self.ingestion.ingest_bytes(
            filename=filename,
            content_bytes=content_bytes,
            metadata_overrides=metadata_overrides,
            save_upload=save_upload,
        )
        self.retriever.index_chunks(result.chunks)
        return result

    def ingest_and_index_file(
        self,
        file_path: Path,
        metadata_overrides: dict[str, Any] | None = None,
        save_upload: bool = False,
    ) -> IngestionResult:
        """Ingest a file from disk and index chunks for hybrid retrieval."""
        result = self.ingestion.ingest_file(
            file_path=file_path,
            metadata_overrides=metadata_overrides,
            save_upload=save_upload,
        )
        self.retriever.index_chunks(result.chunks)
        return result

    def load_sample_dataset(self) -> list[DocumentMetadata]:
        """Ensure synthetic HR sample documents exist, are ingested, and are indexed."""
        sample_paths = create_sample_documents(output_dir=self.settings.sample_docs_dir)
        ingested: list[DocumentMetadata] = []
        for path in sample_paths:
            res = self.ingest_and_index_file(path, save_upload=False)
            ingested.append(res.metadata)
        return ingested

    def update_document_metadata(
        self,
        doc_id: str,
        updates: dict[str, Any],
    ) -> DocumentMetadata | None:
        """Update document metadata in SQLite and refresh retrieval indexes."""
        updated = self.repository.update_document_metadata(doc_id, updates)
        if updated is not None:
            chunks = self.repository.get_chunks(doc_id=doc_id)
            self.retriever.index_chunks(chunks)
        return updated

    def delete_document(self, doc_id: str) -> bool:
        """Delete a document from SQLite, ChromaDB, and BM25."""
        self.retriever.remove_document(doc_id)
        return self.repository.delete_document(doc_id)

    def clear_all_documents(self) -> int:
        """Clear all indexed documents from SQLite, ChromaDB, and BM25 (preserves ledger)."""
        deleted_count = self.repository.clear_documents()
        self.retriever.rebuild_index_from_repository()
        logger.info("Cleared %d document(s) from corpus and retrieval indexes.", deleted_count)
        return deleted_count

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        user_applicability: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> TruthGuardResponse:
        """Execute the full TruthGuard pipeline and record the decision in the ledger."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        start = time.perf_counter()

        # Agent 1: Retriever (optionally scoped to selected doc_ids)
        evidence = self.retriever.retrieve(cleaned_question, top_k=top_k, doc_ids=doc_ids)

        # Agent 2: Synthesizer
        synthesizer_output = self.synthesizer.synthesize(cleaned_question, evidence)

        # Agent 3: Critic / Adversary
        verification_report = self.critic.verify(
            cleaned_question,
            synthesizer_output,
            evidence,
        )

        # Agent 4: Deterministic Resolution Engine
        resolution = self.resolver.resolve(
            cleaned_question,
            evidence,
            synthesizer_output,
            verification_report,
            user_applicability=user_applicability,
        )

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        # Conflict-Aware Evidence Ledger
        ledger_entry = self.ledger.record_verification(
            question=cleaned_question,
            evidence=evidence,
            synthesizer_output=synthesizer_output,
            verification_report=verification_report,
            resolution=resolution,
            latency_ms=elapsed_ms,
        )

        logger.info(
            "TruthGuard QA complete: status=%s ledger_id=%s latency_ms=%.1f",
            resolution.status,
            ledger_entry.ledger_id,
            elapsed_ms,
        )

        return TruthGuardResponse(
            question=cleaned_question,
            evidence=evidence,
            synthesizer_output=synthesizer_output,
            verification_report=verification_report,
            resolution=resolution,
            ledger_entry=ledger_entry,
            latency_ms=round(elapsed_ms, 2),
        )
