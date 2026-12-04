"""Deterministic explicit-supersession matching across retrieved documents."""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.retrieval.retriever import RetrievedEvidence
from src.verification.temporal_checker import parse_version_tuple

_DOC_ID_LINE_RE = re.compile(
    r"(?:document|doc|policy)\s*(?:id|code|number|no\.?)\s*[:#-]\s*([^\n]+)",
    re.IGNORECASE,
)
_TITLE_LINE_RE = re.compile(
    r"(?:title|policy\s*name|subject)\s*[:#-]\s*([^\n]+)",
    re.IGNORECASE,
)
_TARGET_VERSION_RE = re.compile(
    r"\b(?:version|ver|rev(?:ision)?|v)\s*[:#-]?\s*(\d+(?:\.\d+)*)\b|\b(v\d+(?:\.\d+)*)\b",
    re.IGNORECASE,
)
_STOPWORDS = frozenset({"the", "of", "and", "or", "for", "to", "in", "a", "an", "version", "ver", "rev", "revision"})


class SupersessionLink(BaseModel):
    """Represents an explicit supersession relationship between two documents."""

    superseding_doc_id: str
    superseding_doc_name: str
    superseded_doc_id: str
    superseded_doc_name: str
    matched_phrase: str


def _normalize_label(text: str) -> str:
    """Normalize document names and supersession strings for fuzzy matching."""
    cleaned = re.sub(r"\.[a-z0-9]+$", "", text.lower())
    cleaned = re.sub(r"[^a-z0-9]+", " ", cleaned).strip()
    return cleaned


def _extract_target_versions(target: str) -> list[tuple[int, ...]]:
    """Extract numeric version tuples referenced inside a supersession string."""
    versions: list[tuple[int, ...]] = []
    for match in _TARGET_VERSION_RE.finditer(target):
        raw = match.group(1) or match.group(2)
        parsed = parse_version_tuple(raw)
        if parsed and parsed not in versions:
            versions.append(parsed)
    return versions


def _candidate_labels(candidate: RetrievedEvidence) -> tuple[list[str], list[str]]:
    """Extract normalized exact document IDs and descriptive title/filename labels."""
    code_labels: list[str] = []
    title_labels: list[str] = []

    norm_name = _normalize_label(candidate.doc_name)
    if norm_name:
        title_labels.append(norm_name)

    header_text = candidate.text[:1000]
    for match in _DOC_ID_LINE_RE.finditer(header_text):
        norm_id = _normalize_label(match.group(1))
        if norm_id and norm_id not in code_labels:
            code_labels.append(norm_id)

    for match in _TITLE_LINE_RE.finditer(header_text):
        norm_title = _normalize_label(match.group(1))
        if norm_title and norm_title not in title_labels:
            title_labels.append(norm_title)

    return code_labels, title_labels


def _target_matches_doc(target: str, candidate: RetrievedEvidence) -> bool:
    """Check whether a supersession phrase refers to `candidate` via name, doc ID, title, and version."""
    norm_target = _normalize_label(target)
    if not norm_target:
        return False

    # Enforce numeric version compatibility whenever both target and candidate state a version
    # (so "Version 1" matches "V1" / "Version 1", never "V2" / "Revision 2").
    target_versions = _extract_target_versions(target)
    cand_ver = parse_version_tuple(candidate.version)
    if target_versions and cand_ver and cand_ver not in target_versions:
        return False

    code_labels, title_labels = _candidate_labels(candidate)

    # 1. Exact Document ID / Code containment (e.g. "HR-POL-001" in "HR-POL-001 - Version 1")
    for code in code_labels:
        if code in norm_target or norm_target in code:
            return True

    # 2. Filename or Title containment / meaningful token overlap
    target_tokens = {t for t in norm_target.split() if t not in _STOPWORDS}
    version_ok = bool(target_versions and cand_ver and cand_ver in target_versions)

    for label in title_labels:
        if label in norm_target or norm_target in label:
            # If the target doesn't cite a version or candidate version matches, accept containment
            if not target_versions or not cand_ver or version_ok:
                return True

        label_tokens = {t for t in label.split() if t not in _STOPWORDS}
        if not label_tokens:
            continue
        overlap = target_tokens & label_tokens
        min_overlap = 2 if len(label_tokens) >= 2 else 1
        if len(overlap) >= min_overlap and (version_ok or not target_versions):
            return True

    return False


def find_supersession_links(
    evidence: list[RetrievedEvidence],
) -> list[SupersessionLink]:
    """Find explicit supersession links declared in document metadata or text."""
    unique_docs: dict[str, RetrievedEvidence] = {}
    for item in evidence:
        if item.doc_id not in unique_docs:
            unique_docs[item.doc_id] = item

    docs = list(unique_docs.values())
    links: list[SupersessionLink] = []
    seen: set[tuple[str, str]] = set()

    for superseder in docs:
        if not superseder.supersedes:
            continue
        for phrase in superseder.supersedes:
            for candidate in docs:
                if candidate.doc_id == superseder.doc_id:
                    continue
                if _target_matches_doc(phrase, candidate):
                    pair = (superseder.doc_id, candidate.doc_id)
                    if pair in seen:
                        continue
                    seen.add(pair)
                    links.append(
                        SupersessionLink(
                            superseding_doc_id=superseder.doc_id,
                            superseding_doc_name=superseder.doc_name,
                            superseded_doc_id=candidate.doc_id,
                            superseded_doc_name=candidate.doc_name,
                            matched_phrase=phrase,
                        )
                    )
    return links
