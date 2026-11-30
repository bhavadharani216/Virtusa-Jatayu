"""Deterministic contradiction detection helpers (numeric and cross-document checks)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

from src.retrieval.retriever import RetrievedEvidence

ConflictType = Literal[
    "numerical",
    "semantic",
    "version",
    "applicability",
    "instruction",
    "opposite",
]


class DetectedConflict(BaseModel):
    """Structured representation of a conflict between two retrieved passages."""

    conflict_id: str
    conflict_type: ConflictType
    description: str
    doc_a_id: str
    doc_a_name: str
    statement_a: str
    doc_b_id: str
    doc_b_name: str
    statement_b: str
    severity: Literal["high", "medium", "low"] = "high"


# Matches currency amounts like "$60 per day", "$45" or quantity+unit like "10 leave days", "12 days"
_CURRENCY_RE = re.compile(r"\$\s*(\d+(?:\.\d+)?)\s*(?:per\s+([a-z]+))?", re.IGNORECASE)
_QTY_UNIT_RE = re.compile(
    r"(?<!\$)\b(\d+(?:\.\d+)?)\s+(?!per\b)(?:[a-z]+\s+){0,3}(days?|hours?|weeks?|months?|years?|percent|%)\b",
    re.IGNORECASE,
)


def _normalize_unit(raw_unit: str) -> str:
    u = raw_unit.lower().strip()
    if u in {"day", "days"}:
        return "days"
    if u in {"hour", "hours"}:
        return "hours"
    if u in {"week", "weeks"}:
        return "weeks"
    if u in {"month", "months"}:
        return "months"
    if u in {"year", "years"}:
        return "years"
    if u in {"%", "percent"}:
        return "percent"
    return u


def _sentence_around(text: str, pos: int) -> str:
    """Return the sentence containing character offset `pos`."""
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    running = 0
    for sentence in sentences:
        idx = text.find(sentence, running)
        if idx == -1:
            continue
        if idx <= pos <= idx + len(sentence):
            return sentence.strip()
        running = idx + len(sentence)
    return text.strip()[:200]


def _extract_numeric_facts(evidence: RetrievedEvidence) -> list[dict[str, str]]:
    """Extract normalized (category, unit, value, sentence) tuples from a passage."""
    facts: list[dict[str, str]] = []
    text = evidence.text

    for match in _CURRENCY_RE.finditer(text):
        sentence = _sentence_around(text, match.start())
        # Skip threshold lines like "exceeding $45" if a cap/allowance sentence exists? Keep all with unit
        unit = f"usd_per_{match.group(2).lower()}" if match.group(2) else "usd"
        facts.append(
            {
                "unit": unit,
                "value": match.group(1),
                "sentence": sentence,
            }
        )

    for match in _QTY_UNIT_RE.finditer(text):
        sentence = _sentence_around(text, match.start())
        lower_sent = sentence.lower()
        # Ignore pure date mentions like "14 days of trip completion" vs leave days when comparing
        context_tag = "general"
        if "leave" in lower_sent or "carry forward" in lower_sent:
            context_tag = "leave"
        elif "meal" in lower_sent or "travel" in lower_sent or "reimburs" in lower_sent:
            context_tag = "travel"
        elif "receipt" in lower_sent or "submit" in lower_sent:
            context_tag = "submission_window"

        unit = f"{context_tag}:{_normalize_unit(match.group(2))}"
        facts.append(
            {
                "unit": unit,
                "value": match.group(1),
                "sentence": sentence,
            }
        )

    return facts


def detect_numerical_contradictions(
    evidence: list[RetrievedEvidence],
) -> list[DetectedConflict]:
    """Deterministically detect numerical disagreements across different documents."""
    facts_by_doc: list[tuple[RetrievedEvidence, list[dict[str, str]]]] = [
        (item, _extract_numeric_facts(item)) for item in evidence
    ]

    conflicts: list[DetectedConflict] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    conflict_counter = 1

    for i in range(len(facts_by_doc)):
        ev_a, facts_a = facts_by_doc[i]
        for j in range(i + 1, len(facts_by_doc)):
            ev_b, facts_b = facts_by_doc[j]
            if ev_a.doc_id == ev_b.doc_id:
                continue

            for fa in facts_a:
                for fb in facts_b:
                    if fa["unit"] != fb["unit"]:
                        continue
                    if float(fa["value"]) == float(fb["value"]):
                        continue

                    pair_key = tuple(sorted([ev_a.doc_id, ev_b.doc_id])) + (fa["unit"],)
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)

                    conflicts.append(
                        DetectedConflict(
                            conflict_id=f"num_conflict_{conflict_counter}",
                            conflict_type="numerical",
                            description=(
                                f"Numerical disagreement ({fa['unit']}): "
                                f"{ev_a.doc_name} states {fa['value']} while "
                                f"{ev_b.doc_name} states {fb['value']}."
                            ),
                            doc_a_id=ev_a.doc_id,
                            doc_a_name=ev_a.doc_name,
                            statement_a=fa["sentence"],
                            doc_b_id=ev_b.doc_id,
                            doc_b_name=ev_b.doc_name,
                            statement_b=fb["sentence"],
                            severity="high",
                        )
                    )
                    conflict_counter += 1

    return conflicts
