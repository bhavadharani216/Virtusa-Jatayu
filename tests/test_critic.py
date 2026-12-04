"""Unit tests for Phase 5 Critic Agent and deterministic verification helpers."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx

from src.agents import CriticAgent, SynthesizedClaim, SynthesizerOutput
from src.llm import LLMConfig, LlamaCppClient
from src.retrieval import RetrievedEvidence
from src.verification import (
    analyze_temporal_signals,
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
            text="Employees can carry forward 10 leave days into the next calendar year.",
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
            text="Employees can carry forward 15 leave days at the end of the year.",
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
            text=(
                "Employees can carry forward 12 leave days into the next calendar year. "
                "This revision explicitly supersedes HR Policy v1 dated January 2025."
            ),
        ),
    ]


def test_detect_numerical_contradictions_flags_leave_and_currency_conflicts() -> None:
    leave_conflicts = detect_numerical_contradictions(_leave_evidence())
    assert len(leave_conflicts) == 3  # (10 vs 15), (10 vs 12), (15 vs 12)
    assert all(c.conflict_type == "numerical" for c in leave_conflicts)

    travel_evidence = [
        RetrievedEvidence(
            chunk_id="t1_chunk_0000",
            doc_id="t1",
            doc_name="Travel_Expense_Policy_Global.txt",
            text="Employees may claim a daily meal allowance of up to $60 per day.",
        ),
        RetrievedEvidence(
            chunk_id="t2_chunk_0000",
            doc_id="t2",
            doc_name="Travel_Reimbursement_Policy_Corp.txt",
            text="Employees are reimbursed up to $45 per day for meals.",
        ),
    ]
    travel_conflicts = detect_numerical_contradictions(travel_evidence)
    assert len(travel_conflicts) == 1
    assert "60" in travel_conflicts[0].description and "45" in travel_conflicts[0].description


def test_find_supersession_links_matches_revision_v2_to_policy_v1() -> None:
    links = find_supersession_links(_leave_evidence())
    assert len(links) == 1
    assert links[0].superseding_doc_name == "HR_Policy_Revision_v2.txt"
    assert links[0].superseded_doc_name == "HR_Policy_v1.txt"


def test_temporal_signals_identifies_older_versions_without_forcing_winner() -> None:
    assessments = analyze_temporal_signals(_leave_evidence())
    by_name = {a.doc_name: a for a in assessments}
    assert by_name["HR_Policy_v1.txt"].is_older_version_present is True
    assert by_name["HR_Policy_Revision_v2.txt"].is_older_version_present is False


def test_critic_downgrades_unbacked_supported_claim_and_strips_fake_citations() -> None:
    cfg = LLMConfig(model_name="openai/gpt-oss-20b")
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = httpx.Response(
        status_code=200,
        json={
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "claim_verifications": [
                                    {
                                        "claim_id": "c1",
                                        "claim": "Employees can carry forward 12 leave days.",
                                        "status": "SUPPORTED",
                                        "supporting_doc_names": [
                                            "HR_Policy_Revision_v2.txt",
                                            "Fake_Doc.pdf",
                                        ],
                                        "contradicting_doc_names": ["HR_FAQ.txt"],
                                        "supporting_chunk_ids": ["hr_v2_chunk_0000"],
                                        "contradicting_chunk_ids": ["hr_faq_chunk_0000"],
                                        "reasoning": "Supported by Revision v2.",
                                    },
                                    {
                                        "claim_id": "c2",
                                        "claim": "Contractors also receive 12 leave days.",
                                        "status": "SUPPORTED",
                                        "supporting_doc_names": ["NonExistent.pdf"],
                                        "contradicting_doc_names": [],
                                        "supporting_chunk_ids": [],
                                        "contradicting_chunk_ids": [],
                                        "reasoning": "Assumed.",
                                    },
                                ],
                                "conflicts": [
                                    {
                                        "conflict_type": "instruction",
                                        "description": "FAQ and Policy v2 state different limits.",
                                        "doc_a_name": "HR_FAQ.txt",
                                        "statement_a": "15 leave days",
                                        "doc_b_name": "HR_Policy_Revision_v2.txt",
                                        "statement_b": "12 leave days",
                                        "severity": "high",
                                    }
                                ],
                                "staleness_findings": [],
                                "recommended_unresolved": False,
                                "missing_evidence": [],
                                "adversarial_critique": "Revision v2 supersedes v1; FAQ conflicts but is informational.",
                            }
                        )
                    }
                }
            ]
        },
        request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
    )
    llm_client = LlamaCppClient(config=cfg, http_client=mock_http)

    synth = SynthesizerOutput(
        question="How many leave days can I carry forward?",
        candidate_answer="Employees can carry forward 12 leave days.",
        claims=[
            SynthesizedClaim(
                claim_id="c1",
                claim="Employees can carry forward 12 leave days.",
                source_doc_names=["HR_Policy_Revision_v2.txt"],
                evidence_chunk_ids=["hr_v2_chunk_0000"],
            ),
            SynthesizedClaim(
                claim_id="c2",
                claim="Contractors also receive 12 leave days.",
                source_doc_names=[],
                evidence_chunk_ids=[],
            ),
        ],
    )

    critic = CriticAgent(llm_client=llm_client)
    report = critic.verify(
        "How many leave days can I carry forward?",
        synth,
        _leave_evidence(),
    )

    assert report.conflicts_detected is True
    assert report.staleness_detected is True
    assert report.unsupported_claims_detected is True

    by_id = {c.claim_id: c for c in report.claim_verifications}
    assert by_id["c1"].status == "SUPPORTED"
    assert by_id["c1"].supporting_doc_names == ["HR_Policy_Revision_v2.txt"]
    # c2 had no valid retrieved evidence, so Critic must downgrade SUPPORTED -> UNSUPPORTED
    assert by_id["c2"].status == "UNSUPPORTED"


def test_critic_handles_insufficient_evidence_without_llm_call() -> None:
    mock_client = MagicMock(spec=LlamaCppClient)
    critic = CriticAgent(llm_client=mock_client)
    synth = SynthesizerOutput(
        question="What is the sabbatical policy?",
        candidate_answer="Insufficient evidence.",
        claims=[],
        missing_information=["No documents cover sabbatical leave."],
        insufficient_evidence=True,
    )

    report = critic.verify("What is the sabbatical policy?", synth, evidence=[])
    assert report.recommended_unresolved is True
    assert report.missing_evidence == ["No documents cover sabbatical leave."]
    mock_client.generate_structured.assert_not_called()


def test_find_supersession_links_matches_doc_id_and_verbose_version() -> None:
    evidence = [
        RetrievedEvidence(
            chunk_id="pol1_c0",
            doc_id="pol1",
            doc_name="Policy_Base.pdf",
            doc_type="policy",
            version="V1",
            authority_level="authoritative_policy",
            text=(
                "Title: Employee Leave Carry Forward Policy\n"
                "Document ID: HR-POL-001\n"
                "Version: Version 1\n"
                "Employees are permitted to carry forward a maximum of 10 unused annual leave days."
            ),
        ),
        RetrievedEvidence(
            chunk_id="pol2_c0",
            doc_id="pol2",
            doc_name="Policy_Rev.pdf",
            doc_type="policy_revision",
            version="V2",
            authority_level="authoritative_policy",
            supersedes=[
                "HR-POL-001 – Version 1",
                "Version 1 of the Employee Leave Carry Forward Policy",
            ],
            text=(
                "Title: Employee Leave Carry Forward Policy – Revision 2\n"
                "Document ID: HR-POL-002\n"
                "Version: Version 2\n"
                "Employees are permitted to carry forward a maximum of 12 unused annual leave days."
            ),
        ),
    ]

    links = find_supersession_links(evidence)
    assert len(links) == 1
    assert links[0].superseding_doc_name == "Policy_Rev.pdf"
    assert links[0].superseded_doc_name == "Policy_Base.pdf"


def test_critic_backfills_omitted_claims_for_supersession_and_active_conflict() -> None:
    cfg = LLMConfig(model_name="openai/gpt-oss-20b")
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = httpx.Response(
        status_code=200,
        json={
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "claim_verifications": [],
                                "conflicts": [],
                                "staleness_findings": [],
                                "recommended_unresolved": False,
                                "missing_evidence": [],
                                "adversarial_critique": "Revision v2 supersedes Policy v1.",
                            }
                        )
                    }
                }
            ]
        },
        request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
    )
    critic = CriticAgent(llm_client=LlamaCppClient(config=cfg, http_client=mock_http))
    synth = SynthesizerOutput(
        question="How many leave days can I carry forward?",
        candidate_answer="Employees can carry forward 12 leave days.",
        claims=[
            SynthesizedClaim(
                claim_id="c1",
                claim="Employees can carry forward 12 leave days.",
                source_doc_names=["HR_Policy_Revision_v2.txt"],
                evidence_chunk_ids=["hr_v2_chunk_0000"],
            )
        ],
    )

    report = critic.verify(synth.question, synth, _leave_evidence())
    assert len(report.claim_verifications) == 1
    assert report.claim_verifications[0].status == "SUPPORTED"
    assert report.claim_verifications[0].supporting_doc_names == ["HR_Policy_Revision_v2.txt"]
    assert "HR_Policy_v1.txt" in report.claim_verifications[0].contradicting_doc_names
