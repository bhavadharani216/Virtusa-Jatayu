"""Unit and integration tests for Phase 7 Conflict-Aware Evidence Ledger & TruthGuardService."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import httpx

from config.settings import AppSettings
from src.answer import TruthGuardService
from src.ledger import LedgerService
from src.llm import LLMConfig, LlamaCppClient


class OfflineTopicEmbedder:
    """Fast offline embedder for Phase 7 pipeline tests."""

    _TOPICS = (
        ("leave", "carry", "forward", "annual"),
        ("travel", "meal", "allowance", "reimbursed", "domestic"),
    )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            raw = [
                float(sum(1 for kw in group if kw in lower)) + 0.05
                for group in self._TOPICS
            ]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


def _make_settings(tmp_path: Path) -> AppSettings:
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
        retrieval_top_k=5,
    )


def _chat_ok(payload: dict) -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={"choices": [{"message": {"content": json.dumps(payload)}}]},
        request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
    )


def test_truthguard_service_records_resolved_and_unresolved_in_ledger(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    mock_http = MagicMock(spec=httpx.Client)

    # 1st query (HR leave): Synthesizer + Critic
    # 2nd query (Travel meal): Synthesizer + Critic
    mock_http.post.side_effect = [
        _chat_ok(
            {
                "candidate_answer": "Employees can carry forward 12 leave days under HR Policy Revision v2.",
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
                "notes": "v1 says 10, FAQ says 15, Revision v2 says 12.",
            }
        ),
        _chat_ok(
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
                        "reasoning": "Revision v2 supersedes Policy v1; FAQ is non-authoritative.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": False,
                "missing_evidence": [],
                "adversarial_critique": "HR Policy v1 is superseded; FAQ conflicts.",
            }
        ),
        _chat_ok(
            {
                "candidate_answer": "Policies mention $60 per day and $45 per day for domestic travel meals.",
                "claims": [
                    {
                        "claim_id": "c1",
                        "claim": "Domestic meal cap is either $60 or $45 per day.",
                        "source_doc_names": [
                            "Travel_Expense_Policy_Global.txt",
                            "Travel_Reimbursement_Policy_Corp.txt",
                        ],
                        "evidence_chunk_ids": [],
                        "evidence_quote": "$60 per day / $45 per day",
                    }
                ],
                "missing_information": ["Clarification on which policy supersedes the other."],
                "insufficient_evidence": False,
                "notes": "Direct contradiction.",
            }
        ),
        _chat_ok(
            {
                "claim_verifications": [
                    {
                        "claim_id": "c1",
                        "claim": "Domestic meal cap is either $60 or $45 per day.",
                        "status": "CONTRADICTED",
                        "supporting_doc_names": [],
                        "contradicting_doc_names": [
                            "Travel_Expense_Policy_Global.txt",
                            "Travel_Reimbursement_Policy_Corp.txt",
                        ],
                        "supporting_chunk_ids": [],
                        "contradicting_chunk_ids": [],
                        "reasoning": "Two authoritative policies directly disagree.",
                    }
                ],
                "conflicts": [],
                "staleness_findings": [],
                "recommended_unresolved": True,
                "missing_evidence": [
                    "Official precedence ruling between Finance and Corporate Accounting policies."
                ],
                "adversarial_critique": "Must remain UNRESOLVED.",
            }
        ),
    ]
    llm_client = LlamaCppClient(
        config=LLMConfig(model_name="openai/gpt-oss-20b"),
        http_client=mock_http,
    )

    service = TruthGuardService(
        settings=settings,
        llm_client=llm_client,
        embedder=OfflineTopicEmbedder(),
    )
    docs = service.load_sample_dataset()
    assert len(docs) == 5

    # Run Q1: Leave Carry-Forward (RESOLVED)
    res1 = service.ask("How many leave days can I carry forward?")
    assert res1.resolution.status == "RESOLVED"
    assert "12 leave days" in res1.resolution.final_answer
    assert res1.resolution.primary_source_doc_name == "HR_Policy_Revision_v2.txt"

    # Run Q2: Domestic Travel Meals (UNRESOLVED)
    res2 = service.ask("What is the domestic business travel meal allowance?")
    assert res2.resolution.status == "UNRESOLVED"
    assert "UNRESOLVED" in res2.resolution.final_answer

    # Inspect SQLite Ledger persistence via fresh LedgerService instance
    ledger = LedgerService(settings.db_path)
    all_entries = ledger.list_entries()
    assert len(all_entries) == 2

    fetched_q1 = ledger.get_entry(res1.ledger_entry.ledger_id)
    assert fetched_q1 is not None
    assert fetched_q1.resolution_status == "RESOLVED"
    assert fetched_q1.primary_source_version == "v2"
    assert fetched_q1.primary_source_date == "2025-03-01"
    rejected_codes = {
        item.doc_name: item.reason_code
        for item in fetched_q1.contradicting_or_rejected_evidence
    }
    assert rejected_codes["HR_Policy_v1.txt"] == "SUPERSEDED"
    assert rejected_codes["HR_FAQ.txt"] == "CONTRADICTED"

    resolved_only = ledger.list_entries(status_filter="RESOLVED")
    unresolved_only = ledger.list_entries(status_filter="UNRESOLVED")
    assert len(resolved_only) == 1
    assert len(unresolved_only) == 1

    stats = ledger.get_statistics()
    assert stats.total_queries == 2
    assert stats.resolved_count == 1
    assert stats.unresolved_count == 1
    assert stats.conflicts_detected_count == 2
    assert stats.staleness_detected_count == 1
    assert stats.reason_code_counts["SUPPORTED"] >= 1
    assert stats.reason_code_counts["SUPERSEDED"] == 1
    assert stats.reason_code_counts["CONTRADICTED"] >= 1
    assert stats.reason_code_counts["UNRESOLVED"] >= 2

    # Delete entry check
    assert ledger.delete_entry(res2.ledger_entry.ledger_id) is True
    assert len(ledger.list_entries()) == 1
