"""Shared Pydantic schemas for multi-agent synthesis and verification."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.verification.contradiction_detector import DetectedConflict
from src.verification.supersession_checker import SupersessionLink

ClaimStatus = Literal["SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "UNCERTAIN"]


class SynthesizedClaim(BaseModel):
    """A single factual claim extracted by the Synthesizer Agent."""

    claim_id: str
    claim: str = Field(min_length=1)
    source_doc_names: list[str] = Field(default_factory=list)
    evidence_chunk_ids: list[str] = Field(default_factory=list)
    evidence_quote: str = ""


class SynthesizerOutput(BaseModel):
    """Validated output from the Synthesizer Agent passed to the Critic Agent."""

    question: str
    candidate_answer: str
    claims: list[SynthesizedClaim] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    notes: str = ""


class ClaimVerification(BaseModel):
    """Verification verdict for a single claim produced by the Synthesizer."""

    claim_id: str
    claim: str
    status: ClaimStatus
    supporting_doc_names: list[str] = Field(default_factory=list)
    contradicting_doc_names: list[str] = Field(default_factory=list)
    supporting_chunk_ids: list[str] = Field(default_factory=list)
    contradicting_chunk_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""


class StalenessFinding(BaseModel):
    """Assessment of whether a retrieved document is outdated or superseded."""

    doc_id: str = ""
    doc_name: str
    is_stale: bool = False
    reason: str = ""
    superseded_by_doc_name: str | None = None


class VerificationReport(BaseModel):
    """Complete structured verification report produced by the Critic Agent."""

    question: str
    candidate_answer: str
    claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    conflicts: list[DetectedConflict] = Field(default_factory=list)
    staleness_findings: list[StalenessFinding] = Field(default_factory=list)
    supersession_links: list[SupersessionLink] = Field(default_factory=list)
    unsupported_claims_detected: bool = False
    conflicts_detected: bool = False
    staleness_detected: bool = False
    recommended_unresolved: bool = False
    missing_evidence: list[str] = Field(default_factory=list)
    adversarial_critique: str = ""
