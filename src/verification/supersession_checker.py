"""Deterministic explicit-supersession matching across retrieved documents."""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.retrieval.retriever import RetrievedEvidence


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


def _target_matches_doc(target: str, candidate: RetrievedEvidence) -> bool:
    """Check whether a supersession phrase like 'HR Policy v1' refers to `candidate`."""
    norm_target = _normalize_label(target)
    norm_name = _normalize_label(candidate.doc_name)
    if not norm_target or not norm_name:
        return False

    # Direct containment either way (e.g. "hr policy v1" in "hr policy v1 dated january 2025")
    if norm_name in norm_target or norm_target in norm_name:
        return True

    # Token overlap + version match check (e.g. "policy v1" -> "hr policy v1")
    target_tokens = set(norm_target.split())
    name_tokens = set(norm_name.split())
    if candidate.version:
        ver_norm = _normalize_label(candidate.version)
        if ver_norm not in target_tokens:
            return False

    overlap = target_tokens & name_tokens
    return len(overlap) >= min(2, len(name_tokens))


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
