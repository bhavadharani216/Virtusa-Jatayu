"""Agent 3: Adversarial Critic Agent for verifying claims, conflicts, and staleness."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from src.agents.prompts import CRITIC_SYSTEM_PROMPT, build_critic_user_prompt
from src.llm.llama_client import LlamaCppClient
from src.retrieval.retriever import RetrievedEvidence
from src.utils.logging_config import get_logger
from src.verification.contradiction_detector import (
    ConflictType,
    DetectedConflict,
    detect_numerical_contradictions,
)
from src.verification.models import (
    ClaimStatus,
    ClaimVerification,
    StalenessFinding,
    SynthesizerOutput,
    VerificationReport,
)
from src.verification.supersession_checker import (
    SupersessionLink,
    find_supersession_links,
)
from src.verification.temporal_checker import analyze_temporal_signals

logger = get_logger(__name__)


class _LLMConflictItem(BaseModel):
    """Schema for an LLM-reported contradiction."""

    conflict_type: ConflictType = "semantic"
    description: str
    doc_a_name: str
    statement_a: str = ""
    doc_b_name: str
    statement_b: str = ""
    severity: Literal["high", "medium", "low"] = "high"


class _LLMCriticSchema(BaseModel):
    """Internal schema sent to llama.cpp for adversarial verification."""

    claim_verifications: list[ClaimVerification] = Field(default_factory=list)
    conflicts: list[_LLMConflictItem] = Field(default_factory=list)
    staleness_findings: list[StalenessFinding] = Field(default_factory=list)
    recommended_unresolved: bool = False
    missing_evidence: list[str] = Field(default_factory=list)
    adversarial_critique: str = Field(default="", max_length=400)


class CriticAgent:
    """Agent 3: Challenges candidate answers and flags conflicts, staleness, and gaps."""

    def __init__(self, llm_client: LlamaCppClient | None = None) -> None:
        self.llm_client = llm_client or LlamaCppClient()

    @staticmethod
    def _sanitize_claim_verifications(
        verifications: list[ClaimVerification],
        synthesizer_output: SynthesizerOutput,
        evidence: list[RetrievedEvidence],
    ) -> list[ClaimVerification]:
        """Strip invalid citations and prevent unbacked claims from being marked SUPPORTED."""
        valid_docs = {item.doc_name for item in evidence}
        valid_chunks = {item.chunk_id for item in evidence}
        chunk_to_doc = {item.chunk_id: item.doc_name for item in evidence}
        synth_by_id = {c.claim_id: c for c in synthesizer_output.claims}

        cleaned: list[ClaimVerification] = []
        for idx, item in enumerate(verifications, start=1):
            sup_chunks = [c for c in item.supporting_chunk_ids if c in valid_chunks]
            sup_docs = [d for d in item.supporting_doc_names if d in valid_docs]
            for cid in sup_chunks:
                if chunk_to_doc[cid] not in sup_docs:
                    sup_docs.append(chunk_to_doc[cid])

            con_chunks = [c for c in item.contradicting_chunk_ids if c in valid_chunks]
            con_docs = [d for d in item.contradicting_doc_names if d in valid_docs]
            for cid in con_chunks:
                if chunk_to_doc[cid] not in con_docs:
                    con_docs.append(chunk_to_doc[cid])

            status = item.status
            reasoning = item.reasoning.strip()

            # Guardrail: a claim cannot be marked SUPPORTED without verified retrieved evidence
            if status == "SUPPORTED" and not sup_docs and not sup_chunks:
                synth_claim = synth_by_id.get(item.claim_id)
                if synth_claim and (synth_claim.evidence_chunk_ids or synth_claim.source_doc_names):
                    sup_chunks = [c for c in synth_claim.evidence_chunk_ids if c in valid_chunks]
                    sup_docs = [d for d in synth_claim.source_doc_names if d in valid_docs]

                if not sup_docs and not sup_chunks:
                    status = "UNSUPPORTED"
                    reasoning = (
                        f"{reasoning} [Downgraded to UNSUPPORTED: no verified retrieved evidence cited.]"
                    ).strip()

            cleaned.append(
                ClaimVerification(
                    claim_id=item.claim_id or f"claim_{idx}",
                    claim=item.claim.strip(),
                    status=status,
                    supporting_doc_names=sup_docs,
                    contradicting_doc_names=con_docs,
                    supporting_chunk_ids=sup_chunks,
                    contradicting_chunk_ids=con_chunks,
                    reasoning=reasoning,
                )
            )
        return cleaned

    @staticmethod
    def _backfill_missing_claim_verifications(
        verified_claims: list[ClaimVerification],
        synthesizer_output: SynthesizerOutput,
        evidence: list[RetrievedEvidence],
        conflicts: list[DetectedConflict],
        supersession_links: list[SupersessionLink],
    ) -> list[ClaimVerification]:
        """Ensure claims from Synthesizer are audited even if a small LLM returns an empty list."""
        existing_ids = {c.claim_id for c in verified_claims}
        if len(existing_ids) >= len(synthesizer_output.claims):
            return verified_claims

        authority_rank = {
            "authoritative_policy": 4,
            "memo_guidance": 3,
            "informational_faq": 2,
            "unknown": 1,
            "draft": 0,
        }
        valid_chunks = {item.chunk_id for item in evidence}
        chunk_to_doc = {item.chunk_id: item.doc_name for item in evidence}
        doc_by_name = {item.doc_name: item for item in evidence}
        doc_by_id = {item.doc_id: item for item in evidence}
        superseded_ids = {link.superseded_doc_id for link in supersession_links}

        result = list(verified_claims)
        for synth_claim in synthesizer_output.claims:
            if synth_claim.claim_id in existing_ids:
                continue

            sup_chunks = [cid for cid in synth_claim.evidence_chunk_ids if cid in valid_chunks]
            sup_docs = [name for name in synth_claim.source_doc_names if name in doc_by_name]
            for cid in sup_chunks:
                doc_name = chunk_to_doc[cid]
                if doc_name not in sup_docs:
                    sup_docs.append(doc_name)

            active_sup_docs = [
                name for name in sup_docs if doc_by_name[name].doc_id not in superseded_ids
            ]
            active_sup_ids = {doc_by_name[name].doc_id for name in active_sup_docs}

            active_peer_conflicts: list[str] = []
            resolved_conflicts: list[str] = []
            for cf in conflicts:
                peer_id = None
                if cf.doc_a_id in active_sup_ids:
                    peer_id = cf.doc_b_id
                    sup_rank = authority_rank.get(doc_by_id[cf.doc_a_id].authority_level, 1)
                elif cf.doc_b_id in active_sup_ids:
                    peer_id = cf.doc_a_id
                    sup_rank = authority_rank.get(doc_by_id[cf.doc_b_id].authority_level, 1)
                else:
                    continue

                peer_doc = doc_by_id.get(peer_id)
                if not peer_doc:
                    continue
                peer_rank = authority_rank.get(peer_doc.authority_level, 1)
                if peer_id in superseded_ids or peer_rank < sup_rank:
                    if peer_doc.doc_name not in resolved_conflicts:
                        resolved_conflicts.append(peer_doc.doc_name)
                else:
                    if peer_doc.doc_name not in active_peer_conflicts:
                        active_peer_conflicts.append(peer_doc.doc_name)

            if not active_sup_docs:
                status: ClaimStatus = "UNSUPPORTED"
                reasoning = "No active, non-superseded retrieved document supports this claim."
                con_docs = []
            elif active_peer_conflicts:
                status = "CONTRADICTED"
                reasoning = (
                    "Claim conflicts with active equal/higher-authority source(s): "
                    f"{', '.join(active_peer_conflicts)}."
                )
                con_docs = active_peer_conflicts + resolved_conflicts
            else:
                status = "SUPPORTED"
                reasoning = (
                    f"Verified against active retrieved source(s): {', '.join(active_sup_docs)}."
                    + (
                        f" Conflicting superseded/lower-authority source(s): {', '.join(resolved_conflicts)}."
                        if resolved_conflicts
                        else ""
                    )
                )
                con_docs = resolved_conflicts

            result.append(
                ClaimVerification(
                    claim_id=synth_claim.claim_id,
                    claim=synth_claim.claim,
                    status=status,
                    supporting_doc_names=active_sup_docs,
                    contradicting_doc_names=con_docs,
                    supporting_chunk_ids=sup_chunks if active_sup_docs else [],
                    contradicting_chunk_ids=[],
                    reasoning=reasoning,
                )
            )

        return result

    @staticmethod
    def _merge_conflicts(
        deterministic_conflicts: list[DetectedConflict],
        llm_conflicts: list[_LLMConflictItem],
        evidence: list[RetrievedEvidence],
    ) -> list[DetectedConflict]:
        """Combine deterministic numerical conflicts and LLM-detected semantic conflicts."""
        doc_name_to_id = {item.doc_name: item.doc_id for item in evidence}
        merged = list(deterministic_conflicts)
        seen_pairs = {
            (tuple(sorted([c.doc_a_name, c.doc_b_name])), c.conflict_type)
            for c in merged
        }

        counter = 1
        for item in llm_conflicts:
            if item.doc_a_name not in doc_name_to_id or item.doc_b_name not in doc_name_to_id:
                continue
            if item.doc_a_name == item.doc_b_name:
                continue
            key = (tuple(sorted([item.doc_a_name, item.doc_b_name])), item.conflict_type)
            if key in seen_pairs:
                continue
            seen_pairs.add(key)

            merged.append(
                DetectedConflict(
                    conflict_id=f"llm_conflict_{counter}",
                    conflict_type=item.conflict_type,
                    description=item.description.strip(),
                    doc_a_id=doc_name_to_id[item.doc_a_name],
                    doc_a_name=item.doc_a_name,
                    statement_a=item.statement_a.strip(),
                    doc_b_id=doc_name_to_id[item.doc_b_name],
                    doc_b_name=item.doc_b_name,
                    statement_b=item.statement_b.strip(),
                    severity=item.severity,
                )
            )
            counter += 1

        return merged

    @staticmethod
    def _merge_staleness(
        llm_staleness: list[StalenessFinding],
        supersession_links: list[SupersessionLink],
        evidence: list[RetrievedEvidence],
    ) -> list[StalenessFinding]:
        """Merge LLM staleness assessments with deterministic explicit supersession links."""
        doc_name_to_id = {item.doc_name: item.doc_id for item in evidence}
        findings_by_doc: dict[str, StalenessFinding] = {}

        for finding in llm_staleness:
            if finding.doc_name not in doc_name_to_id:
                continue
            findings_by_doc[finding.doc_name] = finding.model_copy(
                update={"doc_id": doc_name_to_id[finding.doc_name]}
            )

        for link in supersession_links:
            findings_by_doc[link.superseded_doc_name] = StalenessFinding(
                doc_id=link.superseded_doc_id,
                doc_name=link.superseded_doc_name,
                is_stale=True,
                reason=(
                    f"Explicitly superseded by {link.superseding_doc_name} "
                    f"('{link.matched_phrase}')."
                ),
                superseded_by_doc_name=link.superseding_doc_name,
            )

        return list(findings_by_doc.values())

    def verify(
        self,
        question: str,
        synthesizer_output: SynthesizerOutput,
        evidence: list[RetrievedEvidence],
    ) -> VerificationReport:
        """Audit the candidate answer and retrieved passages for conflicts and gaps."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        if synthesizer_output.insufficient_evidence or not evidence:
            unverified_claims = [
                ClaimVerification(
                    claim_id=c.claim_id,
                    claim=c.claim,
                    status="UNSUPPORTED",
                    reasoning="No retrieved evidence was available to verify this claim.",
                )
                for c in synthesizer_output.claims
            ]
            return VerificationReport(
                question=cleaned_question,
                candidate_answer=synthesizer_output.candidate_answer,
                claim_verifications=unverified_claims,
                conflicts=[],
                staleness_findings=[],
                supersession_links=[],
                unsupported_claims_detected=bool(unverified_claims),
                conflicts_detected=False,
                staleness_detected=False,
                recommended_unresolved=True,
                missing_evidence=list(synthesizer_output.missing_information)
                or ["Insufficient evidence retrieved from corpus."],
                adversarial_critique="Insufficient retrieved evidence to support a verified answer.",
            )

        # Deterministic pre-checks fed into both Critic prompt and final report
        num_conflicts = detect_numerical_contradictions(evidence)
        supersession_links = find_supersession_links(evidence)
        temporal_signals = analyze_temporal_signals(evidence)

        deterministic_signals = {
            "numerical_contradictions": [c.model_dump() for c in num_conflicts],
            "explicit_supersessions": [s.model_dump() for s in supersession_links],
            "temporal_signals": [t.model_dump() for t in temporal_signals],
        }

        user_prompt = build_critic_user_prompt(
            question=cleaned_question,
            synthesizer_output=synthesizer_output,
            evidence=evidence,
            deterministic_signals=deterministic_signals,
        )

        llm_report = self.llm_client.generate_structured(
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=_LLMCriticSchema,
        )

        verified_claims = self._sanitize_claim_verifications(
            llm_report.claim_verifications,
            synthesizer_output=synthesizer_output,
            evidence=evidence,
        )
        all_conflicts = self._merge_conflicts(num_conflicts, llm_report.conflicts, evidence)
        all_staleness = self._merge_staleness(
            llm_report.staleness_findings, supersession_links, evidence
        )
        verified_claims = self._backfill_missing_claim_verifications(
            verified_claims=verified_claims,
            synthesizer_output=synthesizer_output,
            evidence=evidence,
            conflicts=all_conflicts,
            supersession_links=supersession_links,
        )

        unsupported_detected = any(
            c.status in {"UNSUPPORTED", "UNCERTAIN"} for c in verified_claims
        )
        conflicts_detected = bool(all_conflicts) or any(
            c.status == "CONTRADICTED" for c in verified_claims
        )
        staleness_detected = any(s.is_stale for s in all_staleness)

        logger.info(
            "Critic verification complete: claims=%d conflicts=%d stale=%s",
            len(verified_claims),
            len(all_conflicts),
            staleness_detected,
        )

        return VerificationReport(
            question=cleaned_question,
            candidate_answer=synthesizer_output.candidate_answer,
            claim_verifications=verified_claims,
            conflicts=all_conflicts,
            staleness_findings=all_staleness,
            supersession_links=supersession_links,
            unsupported_claims_detected=unsupported_detected,
            conflicts_detected=conflicts_detected,
            staleness_detected=staleness_detected,
            recommended_unresolved=llm_report.recommended_unresolved,
            missing_evidence=[m.strip() for m in llm_report.missing_evidence if m.strip()],
            adversarial_critique=llm_report.adversarial_critique.strip(),
        )
