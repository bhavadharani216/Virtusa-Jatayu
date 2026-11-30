"""SQLite persistence and query service for the Conflict-Aware Evidence Ledger."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.ledger.ledger_models import LedgerEntry, LedgerEvidenceItem, LedgerStats
from src.retrieval.retriever import RetrievedEvidence
from src.utils.logging_config import get_logger
from src.verification.models import SynthesizerOutput, VerificationReport
from src.verification.resolution_engine import DocumentDecision, ResolutionResult

logger = get_logger(__name__)


def _to_ledger_item(
    decision: DocumentDecision,
    excerpt_by_doc_id: dict[str, str],
) -> LedgerEvidenceItem:
    return LedgerEvidenceItem(
        doc_id=decision.doc_id,
        doc_name=decision.doc_name,
        doc_type=decision.doc_type,
        version=decision.version,
        publication_date=decision.publication_date,
        effective_date=decision.effective_date,
        authority_level=decision.authority_level,
        applicability=decision.applicability,
        decision=decision.decision,
        reason_code=decision.reason_code,
        reason=decision.reason,
        excerpt=excerpt_by_doc_id.get(decision.doc_id, ""),
    )


class LedgerService:
    """Manages SQLite storage and retrieval of Conflict-Aware Evidence Ledger entries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS evidence_ledger (
                    ledger_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    user_question TEXT NOT NULL,
                    candidate_answer TEXT NOT NULL,
                    final_answer TEXT NOT NULL,
                    resolution_status TEXT NOT NULL,
                    primary_source_doc_name TEXT,
                    primary_source_version TEXT,
                    primary_source_date TEXT,
                    explanation TEXT NOT NULL,
                    recommended_action TEXT NOT NULL DEFAULT '',
                    claims_json TEXT NOT NULL,
                    supporting_evidence_json TEXT NOT NULL,
                    rejected_evidence_json TEXT NOT NULL,
                    conflicts_json TEXT NOT NULL,
                    reason_codes_json TEXT NOT NULL,
                    conflicts_detected INTEGER NOT NULL DEFAULT 0,
                    staleness_detected INTEGER NOT NULL DEFAULT 0,
                    unsupported_claims_detected INTEGER NOT NULL DEFAULT 0,
                    adversarial_critique TEXT NOT NULL DEFAULT '',
                    latency_ms REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS ledger_source_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ledger_id TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    doc_name TEXT NOT NULL,
                    version TEXT,
                    publication_date TEXT,
                    effective_date TEXT,
                    decision TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    FOREIGN KEY (ledger_id) REFERENCES evidence_ledger (ledger_id) ON DELETE CASCADE
                );
                """
            )

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> LedgerEntry:
        return LedgerEntry(
            ledger_id=row["ledger_id"],
            timestamp=row["timestamp"],
            user_question=row["user_question"],
            candidate_answer=row["candidate_answer"],
            final_answer=row["final_answer"],
            resolution_status=row["resolution_status"],
            primary_source_doc_name=row["primary_source_doc_name"],
            primary_source_version=row["primary_source_version"],
            primary_source_date=row["primary_source_date"],
            explanation=row["explanation"],
            recommended_action=row["recommended_action"],
            claims=json.loads(row["claims_json"] or "[]"),
            supporting_evidence=json.loads(row["supporting_evidence_json"] or "[]"),
            contradicting_or_rejected_evidence=json.loads(
                row["rejected_evidence_json"] or "[]"
            ),
            conflicts=json.loads(row["conflicts_json"] or "[]"),
            reason_codes=json.loads(row["reason_codes_json"] or "[]"),
            conflicts_detected=bool(row["conflicts_detected"]),
            staleness_detected=bool(row["staleness_detected"]),
            unsupported_claims_detected=bool(row["unsupported_claims_detected"]),
            adversarial_critique=row["adversarial_critique"],
            latency_ms=float(row["latency_ms"] or 0.0),
        )

    def record_verification(
        self,
        question: str,
        evidence: list[RetrievedEvidence],
        synthesizer_output: SynthesizerOutput,
        verification_report: VerificationReport,
        resolution: ResolutionResult,
        latency_ms: float = 0.0,
    ) -> LedgerEntry:
        """Persist a full verification trace into the Conflict-Aware Evidence Ledger."""
        excerpt_by_doc: dict[str, str] = {}
        for item in evidence:
            if item.doc_id not in excerpt_by_doc:
                text = " ".join(item.text.split())
                excerpt_by_doc[item.doc_id] = (
                    text if len(text) <= 280 else text[:277] + "..."
                )

        supporting_items = [
            _to_ledger_item(d, excerpt_by_doc) for d in resolution.accepted_sources
        ]
        rejected_items = [
            _to_ledger_item(d, excerpt_by_doc)
            for d in resolution.rejected_or_conflicting_sources
        ]

        entry = LedgerEntry(
            ledger_id=f"led_{uuid.uuid4().hex[:12]}",
            timestamp=datetime.now(timezone.utc).isoformat(),
            user_question=question.strip(),
            candidate_answer=synthesizer_output.candidate_answer,
            final_answer=resolution.final_answer,
            resolution_status=resolution.status,
            primary_source_doc_name=resolution.primary_source_doc_name,
            primary_source_version=resolution.primary_source_version,
            primary_source_date=resolution.primary_source_date,
            explanation=resolution.explanation,
            recommended_action=resolution.recommended_action,
            claims=resolution.claim_verifications,
            supporting_evidence=supporting_items,
            contradicting_or_rejected_evidence=rejected_items,
            conflicts=resolution.conflicts,
            reason_codes=resolution.reason_codes_summary,
            conflicts_detected=verification_report.conflicts_detected,
            staleness_detected=verification_report.staleness_detected,
            unsupported_claims_detected=verification_report.unsupported_claims_detected,
            adversarial_critique=verification_report.adversarial_critique,
            latency_ms=round(latency_ms, 2),
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO evidence_ledger (
                    ledger_id, timestamp, user_question, candidate_answer, final_answer,
                    resolution_status, primary_source_doc_name, primary_source_version,
                    primary_source_date, explanation, recommended_action, claims_json,
                    supporting_evidence_json, rejected_evidence_json, conflicts_json,
                    reason_codes_json, conflicts_detected, staleness_detected,
                    unsupported_claims_detected, adversarial_critique, latency_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.ledger_id,
                    entry.timestamp,
                    entry.user_question,
                    entry.candidate_answer,
                    entry.final_answer,
                    entry.resolution_status,
                    entry.primary_source_doc_name,
                    entry.primary_source_version,
                    entry.primary_source_date,
                    entry.explanation,
                    entry.recommended_action,
                    json.dumps([c.model_dump() for c in entry.claims]),
                    json.dumps([s.model_dump() for s in entry.supporting_evidence]),
                    json.dumps(
                        [r.model_dump() for r in entry.contradicting_or_rejected_evidence]
                    ),
                    json.dumps([cf.model_dump() for cf in entry.conflicts]),
                    json.dumps(entry.reason_codes),
                    int(entry.conflicts_detected),
                    int(entry.staleness_detected),
                    int(entry.unsupported_claims_detected),
                    entry.adversarial_critique,
                    entry.latency_ms,
                ),
            )

            all_decisions = entry.supporting_evidence + entry.contradicting_or_rejected_evidence
            conn.executemany(
                """
                INSERT INTO ledger_source_decisions (
                    ledger_id, doc_id, doc_name, version, publication_date,
                    effective_date, decision, reason_code, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        entry.ledger_id,
                        d.doc_id,
                        d.doc_name,
                        d.version,
                        d.publication_date,
                        d.effective_date,
                        d.decision,
                        d.reason_code,
                        d.reason,
                    )
                    for d in all_decisions
                ],
            )

        logger.info(
            "Recorded ledger entry id=%s status=%s conflicts=%s",
            entry.ledger_id,
            entry.resolution_status,
            entry.conflicts_detected,
        )
        return entry

    def get_entry(self, ledger_id: str) -> LedgerEntry | None:
        """Fetch a single ledger entry by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM evidence_ledger WHERE ledger_id = ?", (ledger_id,)
            ).fetchone()
        return self._row_to_entry(row) if row else None

    def list_entries(
        self,
        limit: int = 50,
        status_filter: str | None = None,
    ) -> list[LedgerEntry]:
        """List recent ledger entries ordered newest-first."""
        with self._connect() as conn:
            if status_filter in {"RESOLVED", "UNRESOLVED"}:
                rows = conn.execute(
                    "SELECT * FROM evidence_ledger WHERE resolution_status = ? "
                    "ORDER BY timestamp DESC LIMIT ?",
                    (status_filter, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM evidence_ledger ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def get_statistics(self) -> LedgerStats:
        """Compute summary statistics across all recorded verifications."""
        with self._connect() as conn:
            summary = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN resolution_status = 'RESOLVED' THEN 1 ELSE 0 END) AS resolved,
                    SUM(CASE WHEN resolution_status = 'UNRESOLVED' THEN 1 ELSE 0 END) AS unresolved,
                    SUM(CASE WHEN conflicts_detected = 1 THEN 1 ELSE 0 END) AS conflicts,
                    SUM(CASE WHEN staleness_detected = 1 THEN 1 ELSE 0 END) AS staleness,
                    SUM(CASE WHEN unsupported_claims_detected = 1 THEN 1 ELSE 0 END) AS unsupported
                FROM evidence_ledger
                """
            ).fetchone()
            code_rows = conn.execute(
                """
                SELECT reason_code, COUNT(*) AS cnt
                FROM ledger_source_decisions
                GROUP BY reason_code
                """
            ).fetchall()

        reason_counts = {row["reason_code"]: int(row["cnt"]) for row in code_rows}
        return LedgerStats(
            total_queries=int(summary["total"] or 0),
            resolved_count=int(summary["resolved"] or 0),
            unresolved_count=int(summary["unresolved"] or 0),
            conflicts_detected_count=int(summary["conflicts"] or 0),
            staleness_detected_count=int(summary["staleness"] or 0),
            unsupported_claims_count=int(summary["unsupported"] or 0),
            reason_code_counts=reason_counts,
        )

    def delete_entry(self, ledger_id: str) -> bool:
        """Delete a single ledger entry."""
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM evidence_ledger WHERE ledger_id = ?", (ledger_id,)
            )
            return cursor.rowcount > 0

    def clear_all(self) -> None:
        """Remove all ledger entries (primarily for tests/reset)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM evidence_ledger")
