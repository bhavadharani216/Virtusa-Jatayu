"""Unit tests for Phase 6 deterministic Resolution Engine."""

from __future__ import annotations

from src.agents import (
    ClaimVerification,
    SynthesizedClaim,
    SynthesizerOutput,
    VerificationReport,
)
from src.retrieval import RetrievedEvidence
from src.verification import (
    ResolutionEngine,
    detect_numerical_contradictions,
    find_supersession_links,
)


def _leave_evidence() -> list[RetrievedEvidence]:
    return [
        RetrievedEvidence(
            chunk_id="hr_v1_chunk_0000",
            doc_id="hr_v1",
            doc_name="HR_Policy_v1.txt",
            doc_type="policy",
            version="v1",
            publication_date="2025-01-01",
            effective_date="2025-01-01",
            authority_level="authoritative_policy",
            applicability="All full-time employees",
            text="Employees can carry forward 10 leave days.",
        ),
        RetrievedEvidence(
            chunk_id="hr_faq_chunk_0000",
            doc_id="hr_faq",
            doc_name="HR_FAQ.txt",
            doc_type="faq",
            version="v1",
            publication_date="2025-02-01",
            effective_date="2025-02-01",
            authority_level="informational_faq",
            applicability="All employees",
            text="Employees can carry forward 15 leave days.",
        ),
        RetrievedEvidence(
            chunk_id="hr_v2_chunk_0000",
            doc_id="hr_v2",
            doc_name="HR_Policy_Revision_v2.txt",
            doc_type="policy_revision",
            version="v2",
            publication_date="2025-03-01",
            effective_date="2025-03-01",
            authority_level="authoritative_policy",
            applicability="All full-time employees",
            supersedes=["HR Policy v1"],
            text="Employees can carry forward 12 leave days. This revision explicitly supersedes HR Policy v1.",
        ),
    ]


def test_resolution_resolves_hr_leave_demo_to_12_days() -> None:
    evidence = _leave_evidence()
    synth = SynthesizerOutput(
        question="How many leave days can I carry forward?",
        candidate_answer="Employees can carry forward 12 leave days under Revision v2.",
        claims=[
            SynthesizedClaim(
                claim_id="c1",
                claim="Employees can carry forward 12 leave days.",
                source_doc_names=["HR_Policy_Revision_v2.txt"],
                evidence_chunk_ids=["hr_v2_chunk_0000"],
            )
        ],
    )
    report = VerificationReport(
        question=synth.question,
        candidate_answer=synth.candidate_answer,
        claim_verifications=[
            ClaimVerification(
                claim_id="c1",
                claim="Employees can carry forward 12 leave days.",
                status="SUPPORTED",
                supporting_doc_names=["HR_Policy_Revision_v2.txt"],
                contradicting_doc_names=["HR_Policy_v1.txt", "HR_FAQ.txt"],
            )
        ],
        conflicts=detect_numerical_contradictions(evidence),
        supersession_links=find_supersession_links(evidence),
        conflicts_detected=True,
        staleness_detected=True,
    )

    result = ResolutionEngine().resolve(synth.question, evidence, synth, report)

    assert result.status == "RESOLVED"
    assert result.primary_source_doc_name == "HR_Policy_Revision_v2.txt"
    assert result.primary_source_version == "v2"
    assert "12 leave days" in result.final_answer

    rejected_by_name = {d.doc_name: d for d in result.rejected_or_conflicting_sources}
    assert rejected_by_name["HR_Policy_v1.txt"].reason_code == "SUPERSEDED"
    assert rejected_by_name["HR_FAQ.txt"].reason_code == "CONTRADICTED"


def test_resolution_returns_unresolved_for_equal_authority_travel_conflict() -> None:
    evidence = [
        RetrievedEvidence(
            chunk_id="t1_chunk_0000",
            doc_id="t1",
            doc_name="Travel_Expense_Policy_Global.txt",
            doc_type="policy",
            version="v1",
            publication_date="2025-02-01",
            effective_date="2025-02-01",
            authority_level="authoritative_policy",
            applicability="All employees",
            text="Employees on domestic business travel may claim a daily meal allowance of up to $60 per day.",
        ),
        RetrievedEvidence(
            chunk_id="t2_chunk_0000",
            doc_id="t2",
            doc_name="Travel_Reimbursement_Policy_Corp.txt",
            doc_type="policy",
            version="v1",
            publication_date="2025-02-01",
            effective_date="2025-02-01",
            authority_level="authoritative_policy",
            applicability="All employees",
            text="Employees on domestic business travel are reimbursed up to $45 per day for meals.",
        ),
    ]
    synth = SynthesizerOutput(
        question="What is the domestic meal allowance?",
        candidate_answer="Policies state $60 per day and $45 per day.",
    )
    report = VerificationReport(
        question=synth.question,
        candidate_answer=synth.candidate_answer,
        conflicts=detect_numerical_contradictions(evidence),
        conflicts_detected=True,
        recommended_unresolved=True,
    )

    result = ResolutionEngine().resolve(synth.question, evidence, synth, report)

    assert result.status == "UNRESOLVED"
    assert "UNRESOLVED" in result.final_answer
    assert "Travel_Expense_Policy_Global.txt" in result.final_answer
    assert "Travel_Reimbursement_Policy_Corp.txt" in result.final_answer
    assert "UNRESOLVED" in result.reason_codes_summary


def test_newer_faq_does_not_override_older_authoritative_policy() -> None:
    evidence = [
        RetrievedEvidence(
            chunk_id="p1_c0",
            doc_id="p1",
            doc_name="HR_Policy_v1.txt",
            doc_type="policy",
            version="v1",
            publication_date="2025-01-01",
            effective_date="2025-01-01",
            authority_level="authoritative_policy",
            applicability="All employees",
            text="Employees can carry forward 10 leave days.",
        ),
        RetrievedEvidence(
            chunk_id="faq_c0",
            doc_id="faq",
            doc_name="HR_FAQ_May2025.txt",
            doc_type="faq",
            version="v1",
            publication_date="2025-05-01",
            effective_date="2025-05-01",
            authority_level="informational_faq",
            applicability="All employees",
            text="Employees can carry forward 15 leave days.",
        ),
    ]
    synth = SynthesizerOutput(
        question="How many leave days can I carry forward?",
        candidate_answer="Employees can carry forward 10 leave days.",
        claims=[
            SynthesizedClaim(
                claim_id="c1",
                claim="Employees can carry forward 10 leave days.",
                source_doc_names=["HR_Policy_v1.txt"],
                evidence_chunk_ids=["p1_c0"],
            )
        ],
    )
    report = VerificationReport(
        question=synth.question,
        candidate_answer=synth.candidate_answer,
        claim_verifications=[
            ClaimVerification(
                claim_id="c1",
                claim="Employees can carry forward 10 leave days.",
                status="SUPPORTED",
                supporting_doc_names=["HR_Policy_v1.txt"],
            )
        ],
        conflicts=detect_numerical_contradictions(evidence),
        conflicts_detected=True,
    )

    result = ResolutionEngine().resolve(synth.question, evidence, synth, report)
    assert result.status == "RESOLVED"
    assert result.primary_source_doc_name == "HR_Policy_v1.txt"
    assert "10 leave days" in result.final_answer


def test_different_applicability_conditions_resolved_only_with_context() -> None:
    evidence = [
        RetrievedEvidence(
            chunk_id="ft_c0",
            doc_id="ft",
            doc_name="Leave_FullTime_Policy.txt",
            doc_type="policy",
            authority_level="authoritative_policy",
            applicability="Full-time employees",
            text="Full-time employees receive 20 leave days per year.",
        ),
        RetrievedEvidence(
            chunk_id="pt_c0",
            doc_id="pt",
            doc_name="Leave_PartTime_Policy.txt",
            doc_type="policy",
            authority_level="authoritative_policy",
            applicability="Part-time employees",
            text="Part-time employees receive 10 leave days per year.",
        ),
    ]
    synth = SynthesizerOutput(
        question="How many leave days do employees receive?",
        candidate_answer="Full-time receive 20 leave days and part-time receive 10 leave days.",
        claims=[
            SynthesizedClaim(
                claim_id="c1",
                claim="Full-time employees receive 20 leave days per year.",
                source_doc_names=["Leave_FullTime_Policy.txt"],
            )
        ],
    )
    report = VerificationReport(
        question=synth.question,
        candidate_answer=synth.candidate_answer,
        claim_verifications=[
            ClaimVerification(
                claim_id="c1",
                claim="Full-time employees receive 20 leave days per year.",
                status="SUPPORTED",
                supporting_doc_names=["Leave_FullTime_Policy.txt"],
            )
        ],
        conflicts=detect_numerical_contradictions(evidence),
        conflicts_detected=True,
    )

    # Without user applicability -> UNRESOLVED (conditional)
    unresolved = ResolutionEngine().resolve(synth.question, evidence, synth, report)
    assert unresolved.status == "UNRESOLVED"
    assert "Conditional Applicability" in unresolved.final_answer

    # With user applicability -> RESOLVED for Full-time
    resolved = ResolutionEngine().resolve(
        synth.question, evidence, synth, report, user_applicability="Full-time employees"
    )
    assert resolved.status == "RESOLVED"
    assert resolved.primary_source_doc_name == "Leave_FullTime_Policy.txt"


def test_unsupported_claims_force_unresolved_outcome() -> None:
    evidence = [
        RetrievedEvidence(
            chunk_id="doc_c0",
            doc_id="doc1",
            doc_name="General_HR.txt",
            doc_type="policy",
            authority_level="authoritative_policy",
            text="Standard work hours are 9 AM to 5 PM.",
        )
    ]
    synth = SynthesizerOutput(
        question="What is the bonus percentage?",
        candidate_answer="Employees get a 20% bonus.",
    )
    report = VerificationReport(
        question=synth.question,
        candidate_answer=synth.candidate_answer,
        claim_verifications=[
            ClaimVerification(
                claim_id="c1",
                claim="Employees get a 20% bonus.",
                status="UNSUPPORTED",
                reasoning="Not mentioned in General_HR.txt.",
            )
        ],
        unsupported_claims_detected=True,
        recommended_unresolved=True,
    )

    result = ResolutionEngine().resolve(synth.question, evidence, synth, report)
    assert result.status == "UNRESOLVED"
    assert "UNSUPPORTED" in result.reason_codes_summary


def test_unrelated_top_authority_conflict_ignored_when_synthesizer_cites_topic() -> None:
    """Off-topic conflicting passages must not block resolution when Critic omits claims."""
    evidence = _leave_evidence() + [
        RetrievedEvidence(
            chunk_id="tr1_c0",
            doc_id="tr1",
            doc_name="Travel_Expense_Policy_Global.txt",
            doc_type="policy",
            version="v1",
            authority_level="authoritative_policy",
            applicability="All employees",
            text="Daily meal allowance of up to $60 per day.",
        ),
        RetrievedEvidence(
            chunk_id="tr2_c0",
            doc_id="tr2",
            doc_name="Travel_Reimbursement_Policy_Corp.txt",
            doc_type="policy",
            version="v1",
            authority_level="authoritative_policy",
            applicability="All employees",
            text="Reimbursed up to $45 per day for meals.",
        ),
    ]
    synth = SynthesizerOutput(
        question="How many days of leave can employees carry forward?",
        candidate_answer="Employees can carry forward 12 leave days into the next calendar year.",
        claims=[
            SynthesizedClaim(
                claim_id="c1",
                claim="Employees can carry forward 12 leave days.",
                source_doc_names=["HR_Policy_Revision_v2.txt"],
                evidence_chunk_ids=["hr_v2_chunk_0000"],
            )
        ],
    )
    report = VerificationReport(
        question=synth.question,
        candidate_answer=synth.candidate_answer,
        claim_verifications=[],  # Simulates small local Critic returning empty claim_verifications
        conflicts=detect_numerical_contradictions(evidence),
        supersession_links=find_supersession_links(evidence),
        conflicts_detected=True,
        staleness_detected=True,
    )

    result = ResolutionEngine().resolve(synth.question, evidence, synth, report)
    assert result.status == "RESOLVED"
    assert result.primary_source_doc_name == "HR_Policy_Revision_v2.txt"
    assert "12 leave days" in result.final_answer
