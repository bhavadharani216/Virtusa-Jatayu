"""Agent 4: Deterministic Resolution Engine for final evidence-based decisions."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.retrieval.retriever import RetrievedEvidence
from src.utils.logging_config import get_logger
from src.verification.contradiction_detector import DetectedConflict
from src.verification.models import (
    ClaimVerification,
    SynthesizerOutput,
    VerificationReport,
)
from src.verification.temporal_checker import get_primary_date

logger = get_logger(__name__)

ReasonCode = Literal[
    "SUPPORTED",
    "SUPERSEDED",
    "CONTRADICTED",
    "UNSUPPORTED",
    "UNRESOLVED",
]

# Higher score means higher formal authority.
# Note: Publication date is NOT part of this ranking; newer informal docs
# cannot override older authoritative policies without explicit authority/supersession.
_AUTHORITY_RANK: dict[str, int] = {
    "authoritative_policy": 4,
    "memo_guidance": 3,
    "informational_faq": 2,
    "unknown": 1,
    "draft": 0,
}


class DocumentDecision(BaseModel):
    """Audit decision explaining why a retrieved document was accepted or rejected."""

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


class ResolutionResult(BaseModel):
    """Final deterministic verdict returned by the Resolution Engine."""

    question: str
    status: Literal["RESOLVED", "UNRESOLVED"]
    final_answer: str
    primary_source_doc_name: str | None = None
    primary_source_version: str | None = None
    primary_source_date: str | None = None
    accepted_sources: list[DocumentDecision] = Field(default_factory=list)
    rejected_or_conflicting_sources: list[DocumentDecision] = Field(default_factory=list)
    claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    conflicts: list[DetectedConflict] = Field(default_factory=list)
    explanation: str
    recommended_action: str = ""
    reason_codes_summary: list[ReasonCode] = Field(default_factory=list)


def _authority_rank(authority_level: str) -> int:
    return _AUTHORITY_RANK.get(authority_level, 1)


def _is_universal_applicability(applicability: str | None) -> bool:
    if not applicability:
        return True
    norm = applicability.strip().lower()
    return norm in {"all", "all employees", "all staff", "everyone", "company-wide", "general", "unspecified"}


def _matches_user_applicability(doc_applicability: str | None, user_applicability: str | None) -> bool:
    """Check whether a document's applicability matches the user's situation."""
    if not user_applicability or not user_applicability.strip():
        return True
    if _is_universal_applicability(doc_applicability):
        return True
    doc_norm = (doc_applicability or "").lower()
    user_norm = user_applicability.strip().lower()
    return user_norm in doc_norm or doc_norm in user_norm


def _doc_snippet(evidence: RetrievedEvidence) -> str:
    """Return a concise quote from a document passage."""
    text = " ".join(evidence.text.split())
    return text if len(text) <= 220 else text[:217] + "..."


class ResolutionEngine:
    """Agent 4: Applies deterministic rules to resolve conflicts or report UNRESOLVED."""

    def resolve(
        self,
        question: str,
        evidence: list[RetrievedEvidence],
        synthesizer_output: SynthesizerOutput,
        verification_report: VerificationReport,
        user_applicability: str | None = None,
    ) -> ResolutionResult:
        """Determine final RESOLVED or UNRESOLVED outcome from verified evidence."""
        cleaned_question = question.strip()

        # 1. Handle empty or insufficient retrieved evidence
        if not evidence or synthesizer_output.insufficient_evidence:
            missing_note = "; ".join(verification_report.missing_evidence) or "No relevant documents retrieved."
            return ResolutionResult(
                question=cleaned_question,
                status="UNRESOLVED",
                final_answer=(
                    "UNRESOLVED: Insufficient evidence in the document corpus to answer this question reliably."
                ),
                claim_verifications=verification_report.claim_verifications,
                conflicts=verification_report.conflicts,
                explanation=f"Verification could not find sufficient supporting evidence. {missing_note}",
                recommended_action="Upload authoritative policy documents covering this topic or escalate for human review.",
                reason_codes_summary=["UNRESOLVED"],
            )

        # Deduplicate retrieved documents while preserving highest retrieval order
        docs_by_id: dict[str, RetrievedEvidence] = {}
        for item in evidence:
            if item.doc_id not in docs_by_id:
                docs_by_id[item.doc_id] = item

        rejected_or_conflicting: list[DocumentDecision] = []
        superseded_ids: set[str] = set()

        # 2. Apply explicit supersession disqualifications first
        for link in verification_report.supersession_links:
            if link.superseded_doc_id in docs_by_id and link.superseded_doc_id not in superseded_ids:
                superseded_ids.add(link.superseded_doc_id)
                old_doc = docs_by_id[link.superseded_doc_id]
                rejected_or_conflicting.append(
                    DocumentDecision(
                        doc_id=old_doc.doc_id,
                        doc_name=old_doc.doc_name,
                        doc_type=old_doc.doc_type,
                        version=old_doc.version,
                        publication_date=old_doc.publication_date,
                        effective_date=old_doc.effective_date,
                        authority_level=old_doc.authority_level,
                        applicability=old_doc.applicability,
                        decision="REJECTED",
                        reason_code="SUPERSEDED",
                        reason=(
                            f"Explicitly superseded by {link.superseding_doc_name} "
                            f"('{link.matched_phrase}')."
                        ),
                    )
                )

        # 3. Filter remaining active documents by applicability if user_applicability is given
        active_docs: list[RetrievedEvidence] = []
        for doc_id, doc in docs_by_id.items():
            if doc_id in superseded_ids:
                continue
            if not _matches_user_applicability(doc.applicability, user_applicability):
                rejected_or_conflicting.append(
                    DocumentDecision(
                        doc_id=doc.doc_id,
                        doc_name=doc.doc_name,
                        doc_type=doc.doc_type,
                        version=doc.version,
                        publication_date=doc.publication_date,
                        effective_date=doc.effective_date,
                        authority_level=doc.authority_level,
                        applicability=doc.applicability,
                        decision="REJECTED",
                        reason_code="UNSUPPORTED",
                        reason=(
                            f"Document applicability ('{doc.applicability}') does not match "
                            f"user context ('{user_applicability}')."
                        ),
                    )
                )
                continue
            active_docs.append(doc)

        if not active_docs:
            return ResolutionResult(
                question=cleaned_question,
                status="UNRESOLVED",
                final_answer=(
                    "UNRESOLVED: No non-superseded document matches the specified applicability criteria."
                ),
                rejected_or_conflicting_sources=rejected_or_conflicting,
                claim_verifications=verification_report.claim_verifications,
                conflicts=verification_report.conflicts,
                explanation=(
                    "All retrieved documents were either explicitly superseded or did not apply "
                    f"to '{user_applicability}'."
                ),
                recommended_action="Provide an applicable policy document or clarify employee category.",
                reason_codes_summary=["UNRESOLVED"],
            )

        active_ids = {d.doc_id for d in active_docs}
        active_conflicts = [
            c
            for c in verification_report.conflicts
            if c.doc_a_id in active_ids and c.doc_b_id in active_ids
        ]

        # 4. Check for distinct applicability conditions among active conflicting docs when user didn't specify
        if active_conflicts and not user_applicability:
            specific_scopes = {
                (d.applicability or "").strip().lower()
                for d in active_docs
                if not _is_universal_applicability(d.applicability)
            }
            if len(specific_scopes) >= 2:
                unresolved_decisions = [
                    DocumentDecision(
                        doc_id=d.doc_id,
                        doc_name=d.doc_name,
                        doc_type=d.doc_type,
                        version=d.version,
                        publication_date=d.publication_date,
                        effective_date=d.effective_date,
                        authority_level=d.authority_level,
                        applicability=d.applicability,
                        decision="UNRESOLVED",
                        reason_code="UNRESOLVED",
                        reason=(
                            f"Applies conditionally to '{d.applicability}': {_doc_snippet(d)}"
                        ),
                    )
                    for d in active_docs
                ]
                positions = "; ".join(
                    f"{d.doc_name} (applies to {d.applicability}): {_doc_snippet(d)}"
                    for d in active_docs
                )
                return ResolutionResult(
                    question=cleaned_question,
                    status="UNRESOLVED",
                    final_answer=(
                        "UNRESOLVED (Conditional Applicability): Retrieved policies apply to different "
                        f"groups without user clarification. {positions}"
                    ),
                    rejected_or_conflicting_sources=rejected_or_conflicting + unresolved_decisions,
                    claim_verifications=verification_report.claim_verifications,
                    conflicts=verification_report.conflicts,
                    explanation=(
                        "Documents specify different rules for different applicability groups "
                        f"({', '.join(sorted(specific_scopes))}), and the question did not specify which group applies."
                    ),
                    recommended_action="Clarify which applicability group applies or consult HR.",
                    reason_codes_summary=["UNRESOLVED"],
                )

        # 5. Evaluate source authority hierarchy among active documents
        max_rank = max(_authority_rank(d.authority_level) for d in active_docs)
        top_authority_docs = [
            d for d in active_docs if _authority_rank(d.authority_level) == max_rank
        ]
        lower_authority_docs = [
            d for d in active_docs if _authority_rank(d.authority_level) < max_rank
        ]

        # Focus conflict checks on top-authority documents that participate in verified/claimed
        # evidence (or all top-authority docs if no specific doc was cited in claims),
        # so incidental off-topic chunks in top-k do not falsely block an unrelated answer.
        cited_in_claims: set[str] = set()
        for cv in verification_report.claim_verifications:
            cited_in_claims.update(cv.supporting_doc_names)
            cited_in_claims.update(cv.contradicting_doc_names)

        # Fallback to Synthesizer claims if Critic omitted claim_verifications so unrelated chunks
        # in top-k cannot falsely create an equal-authority conflict.
        if not cited_in_claims:
            for sc in synthesizer_output.claims:
                cited_in_claims.update(sc.source_doc_names)

        if cited_in_claims:
            relevant_top_docs = [
                d for d in top_authority_docs if d.doc_name in cited_in_claims
            ] or top_authority_docs
        else:
            relevant_top_docs = top_authority_docs

        relevant_top_ids = {d.doc_id for d in relevant_top_docs}
        # Include any top-authority doc that directly conflicts with a relevant top doc
        for conflict in active_conflicts:
            if conflict.doc_a_id in relevant_top_ids:
                relevant_top_ids.add(conflict.doc_b_id)
            if conflict.doc_b_id in relevant_top_ids:
                relevant_top_ids.add(conflict.doc_a_id)

        top_authority_docs = [
            d for d in top_authority_docs if d.doc_id in relevant_top_ids
        ]
        top_ids = {d.doc_id for d in top_authority_docs}
        conflicts_among_top = [
            c for c in active_conflicts if c.doc_a_id in top_ids and c.doc_b_id in top_ids
        ]

        # 6. If two or more top-authority documents disagree without supersession -> UNRESOLVED
        if len(top_authority_docs) >= 2 and conflicts_among_top:
            unresolved_docs: list[DocumentDecision] = []
            for doc in top_authority_docs:
                unresolved_docs.append(
                    DocumentDecision(
                        doc_id=doc.doc_id,
                        doc_name=doc.doc_name,
                        doc_type=doc.doc_type,
                        version=doc.version,
                        publication_date=doc.publication_date,
                        effective_date=doc.effective_date,
                        authority_level=doc.authority_level,
                        applicability=doc.applicability,
                        decision="UNRESOLVED",
                        reason_code="UNRESOLVED",
                        reason=(
                            f"Equal authority ({doc.authority_level}) with no explicit supersession; "
                            f"conflicts with peer source: {_doc_snippet(doc)}"
                        ),
                    )
                )
            for doc in lower_authority_docs:
                rejected_or_conflicting.append(
                    DocumentDecision(
                        doc_id=doc.doc_id,
                        doc_name=doc.doc_name,
                        doc_type=doc.doc_type,
                        version=doc.version,
                        publication_date=doc.publication_date,
                        effective_date=doc.effective_date,
                        authority_level=doc.authority_level,
                        applicability=doc.applicability,
                        decision="CONFLICTING",
                        reason_code="CONTRADICTED",
                        reason=f"Lower authority ({doc.authority_level}) than primary policies.",
                    )
                )

            conflict_summary = "; ".join(
                f"{d.doc_name} ({d.version or 'n/a'}, {get_primary_date(d) or 'date n/a'}): {_doc_snippet(d)}"
                for d in top_authority_docs
            )
            return ResolutionResult(
                question=cleaned_question,
                status="UNRESOLVED",
                final_answer=(
                    "UNRESOLVED: Multiple authoritative documents disagree and neither explicitly "
                    f"supersedes the other. Conflicting positions: {conflict_summary}"
                ),
                rejected_or_conflicting_sources=rejected_or_conflicting + unresolved_docs,
                claim_verifications=verification_report.claim_verifications,
                conflicts=verification_report.conflicts,
                explanation=(
                    "Two or more applicable documents share the highest authority level "
                    f"({top_authority_docs[0].authority_level}) and contain direct contradictions "
                    "without an explicit supersession clause. TruthGuard refuses to guess."
                ),
                recommended_action=(
                    "Obtain an official policy clarification or authorized human review to determine precedence."
                ),
                reason_codes_summary=["UNRESOLVED", "CONTRADICTED"],
            )

        # 7. Check whether any claims are actually SUPPORTED by the winning authority tier
        top_doc_names = {d.doc_name for d in top_authority_docs}
        supported_claims = [
            c
            for c in verification_report.claim_verifications
            if c.status == "SUPPORTED"
            and (
                not c.supporting_doc_names
                or any(name in top_doc_names for name in c.supporting_doc_names)
            )
        ]

        # Flag lower-authority documents that conflicted or disagreed
        conflicting_doc_ids = {c.doc_a_id for c in active_conflicts} | {
            c.doc_b_id for c in active_conflicts
        }
        for doc in lower_authority_docs:
            is_conflicting = doc.doc_id in conflicting_doc_ids
            rejected_or_conflicting.append(
                DocumentDecision(
                    doc_id=doc.doc_id,
                    doc_name=doc.doc_name,
                    doc_type=doc.doc_type,
                    version=doc.version,
                    publication_date=doc.publication_date,
                    effective_date=doc.effective_date,
                    authority_level=doc.authority_level,
                    applicability=doc.applicability,
                    decision="CONFLICTING" if is_conflicting else "REJECTED",
                    reason_code="CONTRADICTED" if is_conflicting else "UNSUPPORTED",
                    reason=(
                        f"Lower authority ({doc.authority_level}) cannot override authoritative "
                        f"source(s) ({', '.join(sorted(top_doc_names))})."
                    ),
                )
            )

        # If Critic flagged unresolved AND no supported claims back the top document(s), remain UNRESOLVED
        # unless explicit supersession or authority rules already eliminated all active conflicts
        # and the Synthesizer directly grounded its claims in the sole winning authoritative source.
        grounded_top_claims = [
            sc
            for sc in synthesizer_output.claims
            if any(name in top_doc_names for name in sc.source_doc_names)
        ]
        resolved_by_precedence = (
            not active_conflicts
            and len(top_authority_docs) == 1
            and bool(superseded_ids or lower_authority_docs)
            and bool(grounded_top_claims)
        )
        if (
            not supported_claims
            and not resolved_by_precedence
            and (
                verification_report.unsupported_claims_detected
                or verification_report.recommended_unresolved
            )
        ):
            return ResolutionResult(
                question=cleaned_question,
                status="UNRESOLVED",
                final_answer=(
                    "UNRESOLVED: Available evidence does not support a verified answer without assumptions."
                ),
                rejected_or_conflicting_sources=rejected_or_conflicting,
                claim_verifications=verification_report.claim_verifications,
                conflicts=verification_report.conflicts,
                explanation=(
                    "No claim in the candidate answer passed verification against an authoritative source."
                ),
                recommended_action="Provide additional documentation or request authorized human review.",
                reason_codes_summary=["UNSUPPORTED", "UNRESOLVED"],
            )

        # 8. RESOLVED outcome: choose the primary authoritative document
        # Prefer a top-authority document cited by a SUPPORTED claim; otherwise the highest-ranked retrieval match
        cited_top_names = {
            name for claim in supported_claims for name in claim.supporting_doc_names
        }
        primary_doc = next(
            (d for d in top_authority_docs if d.doc_name in cited_top_names),
            top_authority_docs[0],
        )

        accepted_decisions = [
            DocumentDecision(
                doc_id=doc.doc_id,
                doc_name=doc.doc_name,
                doc_type=doc.doc_type,
                version=doc.version,
                publication_date=doc.publication_date,
                effective_date=doc.effective_date,
                authority_level=doc.authority_level,
                applicability=doc.applicability,
                decision="ACCEPTED",
                reason_code="SUPPORTED",
                reason=(
                    f"Authoritative source ({doc.authority_level}, version {doc.version or 'n/a'}, "
                    f"date {get_primary_date(doc) or 'n/a'}) verified with supporting evidence."
                ),
            )
            for doc in top_authority_docs
        ]

        # Build verified final answer from supported claims backed by top-authority docs
        if supported_claims:
            verified_answer = " ".join(c.claim for c in supported_claims)
        else:
            verified_answer = synthesizer_output.candidate_answer

        explanation_parts = [
            f"Resolved using {primary_doc.doc_name} "
            f"(authority: {primary_doc.authority_level}, "
            f"version: {primary_doc.version or 'Unspecified'}, "
            f"date: {get_primary_date(primary_doc) or 'Unspecified'})."
        ]
        superseded_names = [
            d.doc_name for d in rejected_or_conflicting if d.reason_code == "SUPERSEDED"
        ]
        if superseded_names:
            explanation_parts.append(
                f"Superseded source(s) excluded: {', '.join(superseded_names)}."
            )
        conflicting_names = [
            d.doc_name for d in rejected_or_conflicting if d.reason_code == "CONTRADICTED"
        ]
        if conflicting_names:
            explanation_parts.append(
                f"Conflicting lower-authority source(s) flagged: {', '.join(conflicting_names)}."
            )

        codes: list[ReasonCode] = ["SUPPORTED"]
        for d in rejected_or_conflicting:
            if d.reason_code not in codes:
                codes.append(d.reason_code)
        if verification_report.unsupported_claims_detected and "UNSUPPORTED" not in codes:
            codes.append("UNSUPPORTED")

        logger.info(
            "ResolutionEngine verdict: status=RESOLVED primary=%s",
            primary_doc.doc_name,
        )

        return ResolutionResult(
            question=cleaned_question,
            status="RESOLVED",
            final_answer=verified_answer,
            primary_source_doc_name=primary_doc.doc_name,
            primary_source_version=primary_doc.version,
            primary_source_date=get_primary_date(primary_doc),
            accepted_sources=accepted_decisions,
            rejected_or_conflicting_sources=rejected_or_conflicting,
            claim_verifications=verification_report.claim_verifications,
            conflicts=verification_report.conflicts,
            explanation=" ".join(explanation_parts),
            recommended_action="Cite the verified primary source and retain flagged conflicts in the ledger.",
            reason_codes_summary=codes,
        )
