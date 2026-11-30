"""Pydantic models for the Conflict-Aware Evidence Ledger."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field

from src.verification.contradiction_detector import DetectedConflict
from src.verification.models import ClaimVerification
from src.verification.resolution_engine import ReasonCode


class LedgerEvidenceItem(BaseModel):
    """Audit record for a single document source evaluated during verification."""

    doc_id: str
    doc_name: str
    doc_type: str = "other"
    version: str | None = None
    publication_date: str | None = None
    effective_date: str | None = None
    authority_level: str = "unknown"
    applicability: str | None = None
    decision: Literal["ACCEPTED", "REJECTED", "CONFLICTING", "UNRESOLVED"]
    reason_code: ReasonCode
    reason: str
    excerpt: str = ""


class LedgerEntry(BaseModel):
    """Complete traceable verification record stored in the Evidence Ledger."""

    ledger_id: str
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    user_question: str
    candidate_answer: str
    final_answer: str
    resolution_status: Literal["RESOLVED", "UNRESOLVED"]
    primary_source_doc_name: str | None = None
    primary_source_version: str | None = None
    primary_source_date: str | None = None
    explanation: str
    recommended_action: str = ""
    claims: list[ClaimVerification] = Field(default_factory=list)
    supporting_evidence: list[LedgerEvidenceItem] = Field(default_factory=list)
    contradicting_or_rejected_evidence: list[LedgerEvidenceItem] = Field(
        default_factory=list
    )
    conflicts: list[DetectedConflict] = Field(default_factory=list)
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    conflicts_detected: bool = False
    staleness_detected: bool = False
    unsupported_claims_detected: bool = False
    adversarial_critique: str = ""
    latency_ms: float = 0.0


class LedgerStats(BaseModel):
    """Aggregated statistics over the Evidence Ledger for dashboard reporting."""

    total_queries: int = 0
    resolved_count: int = 0
    unresolved_count: int = 0
    conflicts_detected_count: int = 0
    staleness_detected_count: int = 0
    unsupported_claims_count: int = 0
    reason_code_counts: dict[str, int] = Field(default_factory=dict)
