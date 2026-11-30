"""Deterministic temporal and version comparison utilities."""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.retrieval.retriever import RetrievedEvidence

_VERSION_PARTS_RE = re.compile(r"\d+")


class TemporalAssessment(BaseModel):
    """Chronological and version ranking metadata for a retrieved document."""

    doc_id: str
    doc_name: str
    effective_or_pub_date: str | None = None
    version_tuple: tuple[int, ...] = ()
    is_older_version_present: bool = False
    newer_counterpart_names: list[str] = []


def parse_version_tuple(version: str | None) -> tuple[int, ...]:
    """Convert a version string like 'v2.1' into a comparable integer tuple (2, 1)."""
    if not version:
        return ()
    parts = [int(p) for p in _VERSION_PARTS_RE.findall(version)]
    return tuple(parts)


def get_primary_date(evidence: RetrievedEvidence) -> str | None:
    """Return effective_date if available, otherwise publication_date."""
    return evidence.effective_date or evidence.publication_date


def compare_dates(date_a: str | None, date_b: str | None) -> int:
    """Compare two ISO YYYY-MM-DD date strings (-1 if a<b, 0 if equal/unknown, 1 if a>b)."""
    if not date_a or not date_b:
        return 0
    if date_a < date_b:
        return -1
    if date_a > date_b:
        return 1
    return 0


def analyze_temporal_signals(
    evidence: list[RetrievedEvidence],
) -> list[TemporalAssessment]:
    """Identify documents that have newer dates or versions in the retrieved set.

    Note: Being older is a staleness signal only; newer documents do NOT
    automatically override older authoritative policies without authority/supersession checks.
    """
    unique_docs: dict[str, RetrievedEvidence] = {}
    for item in evidence:
        if item.doc_id not in unique_docs:
            unique_docs[item.doc_id] = item

    assessments: list[TemporalAssessment] = []
    docs = list(unique_docs.values())

    for doc in docs:
        doc_date = get_primary_date(doc)
        doc_ver = parse_version_tuple(doc.version)
        newer_names: list[str] = []

        for other in docs:
            if other.doc_id == doc.doc_id:
                continue
            other_date = get_primary_date(other)
            other_ver = parse_version_tuple(other.version)

            date_is_newer = compare_dates(doc_date, other_date) < 0
            ver_is_newer = bool(doc_ver and other_ver and other_ver > doc_ver)
            if date_is_newer or ver_is_newer:
                newer_names.append(other.doc_name)

        assessments.append(
            TemporalAssessment(
                doc_id=doc.doc_id,
                doc_name=doc.doc_name,
                effective_or_pub_date=doc_date,
                version_tuple=doc_ver,
                is_older_version_present=bool(newer_names),
                newer_counterpart_names=newer_names,
            )
        )

    return assessments
