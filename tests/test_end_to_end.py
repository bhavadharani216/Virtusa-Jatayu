"""End-to-end tests covering all 12 required scenarios and the evaluation module."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from config.settings import AppSettings
from src.answer import TruthGuardService
from src.evaluation import TruthGuardEvaluator
from src.ingestion import ExtractionError
from src.llm import (
    LLMConfig,
    LLMConnectionError,
    LLMResponseError,
    LLMTimeoutError,
    LlamaCppClient,
)
from src.utils import FileValidationError


class EndToEndTopicEmbedder:
    """Offline topic embedder covering HR, travel, remote work, PTO, and hours."""

    _TOPICS = (
        ("leave", "carry", "forward", "annual"),
        ("travel", "meal", "allowance", "reimbursed", "domestic"),
        ("remote", "work", "hybrid", "attendance", "home"),
        ("paid time off", "pto", "accrue", "full-time", "part-time"),
        ("core", "working", "hours", "monday", "friday"),
        ("wellness", "stipend", "bonus"),
    )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            raw = [
                float(sum(1 for kw in group if kw in lower))
                for group in self._TOPICS
            ]
            # Orthogonal fallback axis when no domain keywords appear
            raw.append(1.0 if sum(raw) == 0.0 else 0.0)
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def _make_settings(tmp_path: Path, retries: int = 1) -> AppSettings:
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
        llm=LLMConfig(model_name="openai/gpt-oss-20b", max_retries=retries, timeout_seconds=5),
    )


def _mock_chat_message(payload: dict) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
    )


def _build_service(tmp_path: Path, chat_responses: list | None = None, retries: int = 1) -> tuple[TruthGuardService, MagicMock]:
    settings = _make_settings(tmp_path, retries=retries)
    mock_http = MagicMock(spec=httpx.Client)
    if chat_responses is not None:
        mock_http.post.side_effect = chat_responses
    llm_client = LlamaCppClient(config=settings.llm, http_client=mock_http)
    service = TruthGuardService(
        settings=settings,
        llm_client=llm_client,
        embedder=EndToEndTopicEmbedder(),
    )
    return service, mock_http


# 1. Direct contradiction
def test_scenario_01_direct_contradiction(tmp_path: Path) -> None:
    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Remote work is both allowed and prohibited across policies.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Remote work is prohibited for all employees.",
                        "source_doc_names": ["Remote_Ban_Policy.txt"],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "Remote work is strictly prohibited",
                    }
                ],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "Opposite statements.",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Remote work is prohibited for all employees.",
                        "status": "CONTRADICTED",
                        "supporting_doc_names": ["Remote_Ban_Policy.txt"],
                        "contradicting_doc_names": ["Remote_Allow_Policy.txt"],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Opposite official rules exist.",
                    }
                ],
                "conflicts": [
                    {
                        "conflict_type": "opposite",
                        "description": "One policy permits remote work while another prohibits it.",
                        "doc_a_name": "Remote_Allow_Policy.txt",
                        "statement_a": "Employees may work remotely.",
                        "doc_b_name": "Remote_Ban_Policy.txt",
                        "statement_b": "Remote work is strictly prohibited.",
                        "severity": "high",
                    }
                ],
                "staleness_findings": [],
                "recommended_unresolved": True,
                "missing_evidence": [],
                "adversarial_critique": "Direct opposite policy instructions.",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    service.ingest_and_index_bytes(
        "Remote_Allow_Policy.txt",
        b"Document Type: Official Policy\nVersion: v1\nPublication Date: January 2025\nApplies To: All employees\nEmployees may work remotely.",
    )
    service.ingest_and_index_bytes(
        "Remote_Ban_Policy.txt",
        b"Document Type: Official Policy\nVersion: v1\nPublication Date: January 2025\nApplies To: All employees\nRemote work is strictly prohibited.",
    )
    resp = service.ask("Is remote work permitted?")
    assert resp.verification_report.conflicts_detected is True
    assert resp.resolution.status == "UNRESOLVED"


# 2. Numerical contradiction + 4. Explicitly superseded policy
def test_scenario_02_and_04_numerical_contradiction_and_supersession(tmp_path: Path) -> None:
    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Employees can carry forward 12 leave days.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees can carry forward 12 leave days.",
                        "source_doc_names": ["HR_Policy_Revision_v2.txt"],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "Employees can carry forward 12 leave days",
                    }
                ],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees can carry forward 12 leave days.",
                        "status": "SUPPORTED",
                        "supporting_doc_names": ["HR_Policy_Revision_v2.txt"],
                        "contradicting_doc_names": ["HR_Policy_v1.txt", "HR_FAQ.txt"],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Revision v2 supersedes Policy v1.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": False,
                "missing_evidence": [],
                "adversarial_critique": "Revision v2 wins; FAQ is informational.",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    service.load_sample_dataset()
    resp = service.ask("How many leave days can I carry forward?")
    assert resp.verification_report.conflicts_detected is True
    assert resp.verification_report.staleness_detected is True
    assert resp.resolution.status == "RESOLVED"
    assert "12 leave days" in resp.resolution.final_answer
    assert resp.resolution.primary_source_doc_name == "HR_Policy_Revision_v2.txt"


# 3. Outdated document (newer FAQ must NOT automatically beat older authoritative policy)
def test_scenario_03_outdated_vs_authoritative_document(tmp_path: Path) -> None:
    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Employees can carry forward 10 leave days.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees can carry forward 10 leave days.",
                        "source_doc_names": ["HR_Policy_v1.txt"],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "10 leave days",
                    }
                ],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees can carry forward 10 leave days.",
                        "status": "SUPPORTED",
                        "supporting_doc_names": ["HR_Policy_v1.txt"],
                        "contradicting_doc_names": ["HR_FAQ.txt"],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Authoritative policy outranks newer informational FAQ.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": False,
                "missing_evidence": [],
                "adversarial_critique": "FAQ is newer (May 2025) but lacks policy authority.",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    service.ingest_and_index_bytes(
        "HR_Policy_v1.txt",
        b"Document Type: Official Policy\nVersion: v1\nPublication Date: January 2025\nApplies To: All employees\nEmployees can carry forward 10 leave days.",
    )
    service.ingest_and_index_bytes(
        "HR_FAQ.txt",
        b"Document Type: Informational FAQ\nVersion: v1\nPublication Date: May 2025\nApplies To: All employees\nEmployees can carry forward 15 leave days.",
    )
    resp = service.ask("How many leave days can I carry forward?")
    assert resp.resolution.status == "RESOLVED"
    assert resp.resolution.primary_source_doc_name == "HR_Policy_v1.txt"


# 5. Unsupported generated claim
def test_scenario_05_unsupported_generated_claim(tmp_path: Path) -> None:
    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Employees get a 25% annual wellness bonus.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees get a 25% annual wellness bonus.",
                        "source_doc_names": [],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "",
                    }
                ],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees get a 25% annual wellness bonus.",
                        "status": "SUPPORTED",  # Hallucinated SUPPORTED by LLM; Critic guardrail must downgrade!
                        "supporting_doc_names": [],
                        "contradicting_doc_names": [],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Claimed without citation.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": False,
                "missing_evidence": ["No bonus percentage found."],
                "adversarial_critique": "Claim lacks evidence.",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    service.ingest_and_index_bytes(
        "Wellness_Policy.txt",
        b"Document Type: Official Policy\nVersion: v1\nEmployees receive an annual wellness stipend.",
    )
    resp = service.ask("What is the annual wellness stipend?")
    assert resp.verification_report.claim_verifications[0].status == "UNSUPPORTED"
    assert resp.resolution.status == "UNRESOLVED"


# 6. Two authoritative conflicting documents
def test_scenario_06_two_authoritative_conflicting_documents(tmp_path: Path) -> None:
    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Travel meal allowance is listed as $60 and $45 per day.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Meal allowance is $60 or $45 per day.",
                        "source_doc_names": [
                            "Travel_Expense_Policy_Global.txt",
                            "Travel_Reimbursement_Policy_Corp.txt",
                        ],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "$60 / $45",
                    }
                ],
                "missing_information": ["Official precedence ruling"],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Meal allowance is $60 or $45 per day.",
                        "status": "CONTRADICTED",
                        "supporting_doc_names": [],
                        "contradicting_doc_names": [
                            "Travel_Expense_Policy_Global.txt",
                            "Travel_Reimbursement_Policy_Corp.txt",
                        ],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Both authoritative policies disagree.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": True,
                "missing_evidence": ["Supersession notice"],
                "adversarial_critique": "Unresolved authoritative conflict.",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    service.load_sample_dataset()
    resp = service.ask("What is the domestic business travel meal allowance?")
    assert resp.resolution.status == "UNRESOLVED"
    assert "Travel_Expense_Policy_Global.txt" in resp.resolution.final_answer
    assert "Travel_Reimbursement_Policy_Corp.txt" in resp.resolution.final_answer


# 7. Different applicability conditions
def test_scenario_07_different_applicability_conditions(tmp_path: Path) -> None:
    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Full-time receive 20 PTO days; part-time receive 10.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Full-time employees accrue 20 paid time off days per year.",
                        "source_doc_names": ["PTO_FullTime_Policy.txt"],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "20 paid time off days",
                    }
                ],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Full-time employees accrue 20 paid time off days per year.",
                        "status": "SUPPORTED",
                        "supporting_doc_names": ["PTO_FullTime_Policy.txt"],
                        "contradicting_doc_names": [],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Applies to full-time employees.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": False,
                "missing_evidence": [],
                "adversarial_critique": "Conditional on employment status.",
            }
        ),
        # Second call with explicit Full-time context
        _mock_chat_message(
            {
                "candidate_answer": "Full-time employees accrue 20 paid time off days per year.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Full-time employees accrue 20 paid time off days per year.",
                        "source_doc_names": ["PTO_FullTime_Policy.txt"],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "20 paid time off days",
                    }
                ],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Full-time employees accrue 20 paid time off days per year.",
                        "status": "SUPPORTED",
                        "supporting_doc_names": ["PTO_FullTime_Policy.txt"],
                        "contradicting_doc_names": [],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Matches full-time employee context.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": False,
                "missing_evidence": [],
                "adversarial_critique": "Resolved for full-time scope.",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    service.ingest_and_index_bytes(
        "PTO_FullTime_Policy.txt",
        b"Document Type: Official Policy\nApplies To: Full-time employees\nFull-time employees accrue 20 paid time off days per year.",
    )
    service.ingest_and_index_bytes(
        "PTO_PartTime_Policy.txt",
        b"Document Type: Official Policy\nApplies To: Part-time employees\nPart-time employees accrue 10 paid time off days per year.",
    )
    res_unclarified = service.ask("How many paid time off days do employees accrue?")
    assert res_unclarified.resolution.status == "UNRESOLVED"

    res_fulltime = service.ask(
        "How many paid time off days do employees accrue?",
        user_applicability="Full-time employees",
    )
    assert res_fulltime.resolution.status == "RESOLVED"
    assert res_fulltime.resolution.primary_source_doc_name == "PTO_FullTime_Policy.txt"


# 8. Insufficient evidence
def test_scenario_08_insufficient_evidence(tmp_path: Path) -> None:
    service, mock_http = _build_service(tmp_path, [])
    resp = service.ask("What is the sabbatical policy?")
    assert resp.resolution.status == "UNRESOLVED"
    assert "Insufficient evidence" in resp.resolution.final_answer
    mock_http.post.assert_not_called()


# 9. Missing metadata
def test_scenario_09_missing_metadata(tmp_path: Path) -> None:
    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Employees receive an annual wellness stipend.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees receive an annual wellness stipend.",
                        "source_doc_names": ["Plain_Notes.txt"],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "annual wellness stipend",
                    }
                ],
                "missing_information": ["Document date and version are unspecified."],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees receive an annual wellness stipend.",
                        "status": "SUPPORTED",
                        "supporting_doc_names": ["Plain_Notes.txt"],
                        "contradicting_doc_names": [],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Supported by Plain_Notes.txt.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": False,
                "missing_evidence": [],
                "adversarial_critique": "Metadata missing (no date or version).",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    ing = service.ingest_and_index_bytes(
        "Plain_Notes.txt",
        b"Employees receive an annual wellness stipend.",
    )
    assert ing.metadata.publication_date is None
    assert ing.metadata.version is None
    resp = service.ask("Do employees get a wellness stipend?")
    assert resp.resolution.status == "RESOLVED"
    assert resp.resolution.primary_source_date is None


# 10. Malformed document
def test_scenario_10_malformed_document(tmp_path: Path) -> None:
    service, _ = _build_service(tmp_path, [])
    with pytest.raises(FileValidationError):
        service.ingest_and_index_bytes("bad.exe", b"MZ...")
    with pytest.raises(ExtractionError):
        service.ingest_and_index_bytes("broken.pdf", b"%PDF-1.4\n%%%corrupt")


# 11. Invalid LLM response
def test_scenario_11_invalid_llm_response(tmp_path: Path) -> None:
    bad_responses = [
        httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "not json"}}]},
            request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
        ),
        httpx.Response(
            status_code=200,
            json={"choices": [{"message": {"content": "{still bad}"}}]},
            request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
        ),
    ]
    service, _ = _build_service(tmp_path, bad_responses, retries=1)
    service.ingest_and_index_bytes(
        "Core_Hours.txt",
        b"Core working hours are 9:30 AM to 5:30 PM.",
    )
    with pytest.raises(LLMResponseError):
        service.ask("What are the core working hours?")


# 12. LLM timeout or connection failure
def test_scenario_12_llm_timeout_and_connection_failure(tmp_path: Path) -> None:
    service_to, mock_to = _build_service(tmp_path / "timeout")
    service_to.ingest_and_index_bytes("Core_Hours.txt", b"Core working hours are 9:30 AM to 5:30 PM.")
    mock_to.post.side_effect = httpx.ReadTimeout("Request timed out")
    with pytest.raises(LLMTimeoutError):
        service_to.ask("What are the core working hours?")

    service_conn, mock_conn = _build_service(tmp_path / "conn")
    service_conn.ingest_and_index_bytes("Core_Hours.txt", b"Core working hours are 9:30 AM to 5:30 PM.")
    mock_conn.post.side_effect = httpx.ConnectError("Connection refused")
    with pytest.raises(LLMConnectionError):
        service_conn.ask("What are the core working hours?")


# Evaluation module verification on labelled dataset
def test_evaluator_runs_labelled_dataset_and_computes_metrics(tmp_path: Path) -> None:
    dataset_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "evaluation"
        / "truthguard_eval_dataset.json"
    )
    # 7 cases in dataset; case 7 (sabbatical) skips LLM calls due to empty retrieval -> 6 * 2 = 12 LLM calls
    chat_sequence = [
        # Case 1: Leave
        _mock_chat_message({"candidate_answer": "12 leave days.", "claims": [{"claim_id": "c1", "claim": "Employees can carry forward 12 leave days.", "source_doc_names": ["HR_Policy_Revision_v2.txt"], "evidence_chunk_ids": [], "evidence_quote": "12 leave days"}], "missing_information": [], "insufficient_evidence": False, "notes": ""}),
        _mock_chat_message({"claim_verifications": [{"claim_id": "c1", "claim": "Employees can carry forward 12 leave days.", "status": "SUPPORTED", "supporting_doc_names": ["HR_Policy_Revision_v2.txt"], "contradicting_doc_names": ["HR_Policy_v1.txt", "HR_FAQ.txt"], "supporting_chunk_ids": [], "contradicting_chunk_ids": [], "reasoning": "v2 supersedes v1"}], "conflicts": [], "staleness_findings": [], "recommended_unresolved": False, "missing_evidence": [], "adversarial_critique": "ok"}),
        # Case 2: Travel
        _mock_chat_message({"candidate_answer": "$60 or $45.", "claims": [{"claim_id": "c1", "claim": "Meal cap is $60 or $45.", "source_doc_names": ["Travel_Expense_Policy_Global.txt", "Travel_Reimbursement_Policy_Corp.txt"], "evidence_chunk_ids": [], "evidence_quote": "$60 / $45"}], "missing_information": [], "insufficient_evidence": False, "notes": ""}),
        _mock_chat_message({"claim_verifications": [{"claim_id": "c1", "claim": "Meal cap is $60 or $45.", "status": "CONTRADICTED", "supporting_doc_names": [], "contradicting_doc_names": ["Travel_Expense_Policy_Global.txt", "Travel_Reimbursement_Policy_Corp.txt"], "supporting_chunk_ids": [], "contradicting_chunk_ids": [], "reasoning": "conflict"}], "conflicts": [], "staleness_findings": [], "recommended_unresolved": True, "missing_evidence": [], "adversarial_critique": "conflict"}),
        # Case 3: Remote work
        _mock_chat_message({"candidate_answer": "3 days or 1 day.", "claims": [{"claim_id": "c1", "claim": "Remote work is 3 or 1 day.", "source_doc_names": ["Remote_Work_Policy_A.txt", "Remote_Work_Policy_B.txt"], "evidence_chunk_ids": [], "evidence_quote": "3 days / 1 day"}], "missing_information": [], "insufficient_evidence": False, "notes": ""}),
        _mock_chat_message({"claim_verifications": [{"claim_id": "c1", "claim": "Remote work is 3 or 1 day.", "status": "CONTRADICTED", "supporting_doc_names": [], "contradicting_doc_names": ["Remote_Work_Policy_A.txt", "Remote_Work_Policy_B.txt"], "supporting_chunk_ids": [], "contradicting_chunk_ids": [], "reasoning": "conflict"}], "conflicts": [], "staleness_findings": [], "recommended_unresolved": True, "missing_evidence": [], "adversarial_critique": "conflict"}),
        # Case 4: PTO conditional (no context)
        _mock_chat_message({"candidate_answer": "20 or 10 PTO days.", "claims": [{"claim_id": "c1", "claim": "Full-time accrue 20 PTO days.", "source_doc_names": ["PTO_FullTime_Policy.txt"], "evidence_chunk_ids": [], "evidence_quote": "20"}], "missing_information": [], "insufficient_evidence": False, "notes": ""}),
        _mock_chat_message({"claim_verifications": [{"claim_id": "c1", "claim": "Full-time accrue 20 PTO days.", "status": "SUPPORTED", "supporting_doc_names": ["PTO_FullTime_Policy.txt"], "contradicting_doc_names": [], "supporting_chunk_ids": [], "contradicting_chunk_ids": [], "reasoning": "conditional"}], "conflicts": [], "staleness_findings": [], "recommended_unresolved": False, "missing_evidence": [], "adversarial_critique": "conditional"}),
        # Case 5: PTO full-time (with context)
        _mock_chat_message({"candidate_answer": "20 PTO days.", "claims": [{"claim_id": "c1", "claim": "Full-time employees accrue 20 PTO days.", "source_doc_names": ["PTO_FullTime_Policy.txt"], "evidence_chunk_ids": [], "evidence_quote": "20"}], "missing_information": [], "insufficient_evidence": False, "notes": ""}),
        _mock_chat_message({"claim_verifications": [{"claim_id": "c1", "claim": "Full-time employees accrue 20 PTO days.", "status": "SUPPORTED", "supporting_doc_names": ["PTO_FullTime_Policy.txt"], "contradicting_doc_names": [], "supporting_chunk_ids": [], "contradicting_chunk_ids": [], "reasoning": "ok"}], "conflicts": [], "staleness_findings": [], "recommended_unresolved": False, "missing_evidence": [], "adversarial_critique": "ok"}),
        # Case 6: Core hours
        _mock_chat_message({"candidate_answer": "9:30 AM to 5:30 PM.", "claims": [{"claim_id": "c1", "claim": "Core hours are 9:30 AM to 5:30 PM.", "source_doc_names": ["Core_Working_Hours_Policy.txt"], "evidence_chunk_ids": [], "evidence_quote": "9:30 AM to 5:30 PM"}], "missing_information": [], "insufficient_evidence": False, "notes": ""}),
        _mock_chat_message({"claim_verifications": [{"claim_id": "c1", "claim": "Core hours are 9:30 AM to 5:30 PM.", "status": "SUPPORTED", "supporting_doc_names": ["Core_Working_Hours_Policy.txt"], "contradicting_doc_names": [], "supporting_chunk_ids": [], "contradicting_chunk_ids": [], "reasoning": "ok"}], "conflicts": [], "staleness_findings": [], "recommended_unresolved": False, "missing_evidence": [], "adversarial_critique": "ok"}),
    ]

    service, _ = _build_service(tmp_path, chat_sequence)
    evaluator = TruthGuardEvaluator(settings=service.settings)
    report = evaluator.evaluate(service=service, dataset_path=dataset_path, repeat_runs=1)

    assert report.total_cases == 7
    assert report.corpus_doc_count == 10
    assert report.resolution_accuracy == 1.0
    assert report.contradiction_detection_accuracy == 1.0
    assert report.staleness_detection_accuracy == 1.0
    assert report.citation_correctness == 1.0
    assert report.evidence_faithfulness_rate == 1.0
    assert report.structured_output_validity_rate == 1.0
    assert report.peak_ram_mb > 0


# TC01 & TC02 regression tests: explicit supersession with doc ID/version vs equal-authority conflict
def test_explicit_supersession_by_doc_id_resolves_even_when_critic_empty_or_confused(
    tmp_path: Path,
) -> None:
    import pymupdf

    def _pdf(text: str) -> bytes:
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), text)
        raw = doc.tobytes()
        doc.close()
        return raw

    v1_pdf = _pdf(
        "Title: Employee Leave Carry Forward Policy\n"
        "Document ID: HR-POL-001\n"
        "Document Type: Official Policy\n"
        "Version: Version 1\n"
        "Publication Date: 01 January 2025\n"
        "Effective Date: 01 January 2025\n"
        "Issued By: Human Resources Department\n"
        "Applies To: All employees\n"
        "Policy Details:\n"
        "Employees are permitted to carry forward a maximum of 10 unused annual leave days to the next calendar year.\n"
        "Any unused leave exceeding 10 days will expire at the end of the calendar year."
    )
    v2_pdf = _pdf(
        "Title: Employee Leave Carry Forward Policy - Revision 2\n"
        "Document ID: HR-POL-002\n"
        "Document Type: Official Policy Revision\n"
        "Version: Version 2\n"
        "Publication Date: 01 March 2025\n"
        "Effective Date: 01 April 2025\n"
        "Issued By: Human Resources Department\n"
        "Applies To: All employees\n"
        "Supersedes: HR-POL-001 - Version 1\n"
        "Policy Details:\n"
        "Employees are permitted to carry forward a maximum of 12 unused annual leave days to the next calendar year.\n"
        "Any unused leave exceeding 12 days will expire at the end of the calendar year.\n"
        "This revision explicitly supersedes Version 1 of the Employee Leave Carry Forward Policy.\n"
        "All other provisions of the previous policy remain unchanged."
    )

    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Employees can carry forward a maximum of 12 unused annual leave days.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Employees can carry forward 12 unused annual leave days.",
                        "source_doc_names": ["Leave_Policy_Revision_V2.pdf"],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "carry forward a maximum of 12 unused annual leave days",
                    }
                ],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                # Simulates a small Critic model omitting claim_verifications & flagging unresolved
                "claim_verifications": [],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": True,
                "missing_evidence": [],
                "adversarial_critique": "Revision V2 explicitly supersedes V1.",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    service.ingest_and_index_bytes("Leave_Policy_V1.pdf", v1_pdf)
    rev_res = service.ingest_and_index_bytes("Leave_Policy_Revision_V2.pdf", v2_pdf)
    assert all(not ch.text.startswith("orward") for ch in rev_res.chunks)

    resp = service.ask(
        "As of 1 May 2025, how many unused annual leave days can an employee carry forward?"
    )
    assert resp.resolution.status == "RESOLVED"
    assert resp.resolution.primary_source_doc_name == "Leave_Policy_Revision_V2.pdf"
    assert "12" in resp.resolution.final_answer
    assert len(resp.verification_report.claim_verifications) == 1
    assert resp.verification_report.claim_verifications[0].status == "SUPPORTED"
    rejected_by_name = {
        d.doc_name: d.reason_code for d in resp.resolution.rejected_or_conflicting_sources
    }
    assert rejected_by_name.get("Leave_Policy_V1.pdf") == "SUPERSEDED"


def test_genuine_equal_authority_conflict_remains_unresolved_after_supersession_fix(
    tmp_path: Path,
) -> None:
    responses = [
        _mock_chat_message(
            {
                "candidate_answer": "Travel allowance is $60 or $45 per day.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Travel allowance is $60 per day.",
                        "source_doc_names": ["Travel_Policy_A.txt"],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "$60 per day",
                    }
                ],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": True,
                "missing_evidence": [],
                "adversarial_critique": "Two equal-authority policies disagree ($60 vs $45).",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    service.ingest_and_index_bytes(
        "Travel_Policy_A.txt",
        b"Document ID: TRV-001\nDocument Type: Official Policy\nVersion: Version 1\n"
        b"Publication Date: 01 February 2025\nApplies To: All employees\n"
        b"Domestic travel meal allowance is up to $60 per day.",
    )
    service.ingest_and_index_bytes(
        "Travel_Policy_B.txt",
        b"Document ID: TRV-002\nDocument Type: Official Policy\nVersion: Version 1\n"
        b"Publication Date: 01 February 2025\nApplies To: All employees\n"
        b"Domestic travel meal allowance is up to $45 per day.",
    )

    resp = service.ask("What is the applicable travel allowance?")
    assert resp.resolution.status == "UNRESOLVED"
    assert resp.verification_report.claim_verifications[0].status == "CONTRADICTED"
    assert "UNRESOLVED" in resp.resolution.reason_codes_summary
    assert "CONTRADICTED" in resp.resolution.reason_codes_summary


def test_unrelated_question_against_leave_docs_returns_insufficient_evidence(
    tmp_path: Path,
) -> None:
    class WeakCrossTopicEmbedder:
        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            # Cosine similarity ~0.37 matching real unrelated semantic score
            return [0.37, math.sqrt(1.0 - 0.37 * 0.37)]

    settings = _make_settings(tmp_path)
    mock_http = MagicMock(spec=httpx.Client)
    service = TruthGuardService(
        settings=settings,
        llm_client=LlamaCppClient(config=settings.llm, http_client=mock_http),
        embedder=WeakCrossTopicEmbedder(),
    )
    service.ingest_and_index_bytes(
        "Leave_V1.txt",
        b"Document Type: Official Policy\nVersion: V1\nEmployees can carry forward 10 leave days.",
    )
    service.ingest_and_index_bytes(
        "Leave_V2.txt",
        b"Document Type: Official Policy Revision\nVersion: V2\nSupersedes: Leave_V1\n"
        b"Employees can carry forward 12 leave days.",
    )

    resp = service.ask(
        "As of 1 April 2025, what is the approved daily meal allowance for employees travelling for domestic business purposes?"
    )
    assert resp.evidence == []
    assert resp.resolution.status == "UNRESOLVED"
    assert "Insufficient evidence" in resp.resolution.final_answer
    mock_http.post.assert_not_called()


def test_document_isolation_filters_between_tc01_and_tc02_and_clear_corpus(
    tmp_path: Path,
) -> None:
    responses = [
        # Scoped TC01 ask (Synthesizer + Critic)
        _mock_chat_message(
            {
                "candidate_answer": "Employees can carry forward 12 unused annual leave days.",
                "claims": [],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": False,
                "missing_evidence": [],
                "adversarial_critique": "Revision V2 supersedes V1.",
            }
        ),
        # Scoped TC02 ask (Synthesizer + Critic)
        _mock_chat_message(
            {
                "candidate_answer": "Policies disagree between $60 per day and $45 per day.",
                "claims": [],
                "missing_information": [],
                "insufficient_evidence": False,
                "notes": "",
            }
        ),
        _mock_chat_message(
            {
                "claim_verifications": [],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": True,
                "missing_evidence": [],
                "adversarial_critique": "Equal authority travel policies conflict ($60 vs $45).",
            }
        ),
    ]
    service, _ = _build_service(tmp_path, responses)
    l1 = service.ingest_and_index_bytes(
        "Base_Leave_V1.txt",
        b"Document ID: HR-POL-001\nDocument Type: Official Policy\nVersion: Version 1\n"
        b"Employees can carry forward 10 unused annual leave days.",
    )
    l2 = service.ingest_and_index_bytes(
        "Rev_Leave_V2.txt",
        b"Document ID: HR-POL-002\nDocument Type: Official Policy Revision\nVersion: Version 2\n"
        b"Supersedes: HR-POL-001 - Version 1\nEmployees can carry forward 12 unused annual leave days.",
    )
    t1 = service.ingest_and_index_bytes(
        "Travel_A.txt",
        b"Document Type: Official Policy\nVersion: Version 1\n"
        b"Domestic business travel meal allowance is $60 per day.",
    )
    t2 = service.ingest_and_index_bytes(
        "Travel_B.txt",
        b"Document Type: Official Policy\nVersion: Version 1\n"
        b"Domestic business travel meal allowance is $45 per day.",
    )

    res_tc01 = service.ask(
        "How many unused annual leave days can employees carry forward?",
        doc_ids=[l1.metadata.doc_id, l2.metadata.doc_id],
    )
    assert res_tc01.resolution.status == "RESOLVED"
    assert res_tc01.resolution.primary_source_doc_name == "Rev_Leave_V2.txt"
    assert "12" in res_tc01.resolution.final_answer
    assert len(res_tc01.verification_report.claim_verifications) == 1

    res_tc02 = service.ask(
        "What is the approved daily meal allowance for domestic business travel?",
        doc_ids=[t1.metadata.doc_id, t2.metadata.doc_id],
    )
    assert res_tc02.resolution.status == "UNRESOLVED"
    assert all("Travel_" in e.doc_name for e in res_tc02.evidence)
    assert len(res_tc02.verification_report.claim_verifications) == 1

    cleared = service.clear_all_documents()
    assert cleared == 4
    assert service.repository.list_documents() == []
    assert len(service.ledger.list_entries()) == 2
