"""Agent 2: Synthesizer Agent for generating preliminary answers and claims."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from src.agents.prompts import SYNTHESIZER_SYSTEM_PROMPT, build_synthesizer_user_prompt
from src.llm.llama_client import LlamaCppClient
from src.retrieval.retriever import RetrievedEvidence
from src.utils.logging_config import get_logger
from src.verification.models import SynthesizedClaim, SynthesizerOutput

logger = get_logger(__name__)

_ANSWER_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NUMBER_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_GENERIC_WORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "under",
        "can", "are", "was", "were", "will", "per", "max", "maximum", "policy",
        "employees", "employee", "year", "calendar", "next", "annual", "days",
    }
)


class _LLMSynthesizerSchema(BaseModel):
    """Internal schema sent to llama.cpp for structured generation."""

    candidate_answer: str
    claims: list[SynthesizedClaim] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    insufficient_evidence: bool = False
    notes: str = ""


class SynthesizerAgent:
    """Agent 2: Generates a preliminary answer and claim-to-evidence mapping."""

    def __init__(self, llm_client: LlamaCppClient | None = None) -> None:
        self.llm_client = llm_client or LlamaCppClient()

    @staticmethod
    def _match_grounded_evidence(
        claim_text: str,
        evidence_quote: str,
        evidence: list[RetrievedEvidence],
    ) -> tuple[list[str], list[str]]:
        """Match a claim or quote against retrieved evidence using verifiable text/numeric overlap."""
        probe = f"{claim_text} {evidence_quote}".lower().strip()
        if "insufficient evidence" in probe or "do not know" in probe:
            return [], []

        norm_quote = " ".join(evidence_quote.lower().split())
        probe_numbers = set(_NUMBER_TOKEN_RE.findall(probe))
        probe_words = {
            t
            for t in _ANSWER_TOKEN_RE.findall(probe)
            if len(t) >= 3 and t not in _GENERIC_WORDS and not t.isdigit()
        }

        matched_chunks: list[str] = []
        matched_docs: list[str] = []
        for item in evidence:
            norm_chunk = " ".join(item.text.lower().split())
            quote_hit = len(norm_quote) >= 12 and norm_quote in norm_chunk
            chunk_numbers = set(_NUMBER_TOKEN_RE.findall(norm_chunk))
            chunk_words = {
                t
                for t in _ANSWER_TOKEN_RE.findall(norm_chunk)
                if len(t) >= 3 and t not in _GENERIC_WORDS and not t.isdigit()
            }
            shared_nums = probe_numbers & chunk_numbers
            shared_words = probe_words & chunk_words

            if quote_hit or shared_nums or len(shared_words) >= 3:
                matched_chunks.append(item.chunk_id)
                if item.doc_name not in matched_docs:
                    matched_docs.append(item.doc_name)
        return matched_chunks, matched_docs

    @classmethod
    def _sanitize_claims(
        cls,
        claims: list[SynthesizedClaim],
        evidence: list[RetrievedEvidence],
    ) -> list[SynthesizedClaim]:
        """Normalize valid citations, strip fabricated ones, and ground unattributed factual claims."""
        valid_chunk_ids = {item.chunk_id for item in evidence}
        valid_doc_names = {item.doc_name for item in evidence}
        chunk_to_doc = {item.chunk_id: item.doc_name for item in evidence}
        alias_to_doc: dict[str, str] = {}
        for item in evidence:
            alias_to_doc[item.doc_name.lower()] = item.doc_name
            alias_to_doc[item.doc_name.rsplit(".", 1)[0].lower()] = item.doc_name
            alias_to_doc[item.doc_id.lower()] = item.doc_name

        sanitized: list[SynthesizedClaim] = []
        for idx, claim in enumerate(claims, start=1):
            kept_chunks = [cid for cid in claim.evidence_chunk_ids if cid in valid_chunk_ids]
            kept_docs: list[str] = []
            for raw_name in claim.source_doc_names:
                resolved = (
                    raw_name
                    if raw_name in valid_doc_names
                    else alias_to_doc.get(raw_name.strip().lower())
                )
                if resolved and resolved not in kept_docs:
                    kept_docs.append(resolved)

            # Backfill doc name from verified chunk IDs if the model omitted doc_name
            for cid in kept_chunks:
                doc_name = chunk_to_doc[cid]
                if doc_name not in kept_docs:
                    kept_docs.append(doc_name)

            # If model left citations blank for a factually grounded claim, verify against evidence text
            if not kept_chunks and not kept_docs:
                matched_chunks, matched_docs = cls._match_grounded_evidence(
                    claim.claim, claim.evidence_quote, evidence
                )
                kept_chunks = matched_chunks
                kept_docs = matched_docs

            claim_id = claim.claim_id.strip() if claim.claim_id.strip() else f"claim_{idx}"
            sanitized.append(
                SynthesizedClaim(
                    claim_id=claim_id,
                    claim=claim.claim.strip(),
                    source_doc_names=kept_docs,
                    evidence_chunk_ids=kept_chunks,
                    evidence_quote=claim.evidence_quote.strip(),
                )
            )
        return sanitized

    @classmethod
    def _fallback_claim_from_answer(
        cls,
        candidate_answer: str,
        evidence: list[RetrievedEvidence],
    ) -> list[SynthesizedClaim]:
        """Build one grounded fallback claim only when the candidate answer demonstrably matches evidence."""
        matched_chunks, matched_docs = cls._match_grounded_evidence(
            candidate_answer, "", evidence
        )
        if not matched_chunks:
            return []

        first_chunk = next((item for item in evidence if item.chunk_id == matched_chunks[0]), None)
        best_quote = " ".join(first_chunk.text.split())[:180] if first_chunk else ""
        return [
            SynthesizedClaim(
                claim_id="claim_1",
                claim=candidate_answer,
                source_doc_names=matched_docs,
                evidence_chunk_ids=matched_chunks,
                evidence_quote=best_quote,
            )
        ]

    def synthesize(
        self,
        question: str,
        evidence: list[RetrievedEvidence],
    ) -> SynthesizerOutput:
        """Generate a preliminary answer and extracted claims from retrieved passages."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question cannot be empty.")

        if not evidence:
            logger.info("Synthesizer skipped LLM call because no evidence was retrieved.")
            return SynthesizerOutput(
                question=cleaned_question,
                candidate_answer="Insufficient evidence found in the indexed documents to answer this question.",
                claims=[],
                missing_information=["No relevant document passages were retrieved for this question."],
                insufficient_evidence=True,
                notes="No evidence available; answer withheld.",
            )

        user_prompt = build_synthesizer_user_prompt(cleaned_question, evidence)
        llm_result = self.llm_client.generate_structured(
            system_prompt=SYNTHESIZER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            schema=_LLMSynthesizerSchema,
        )

        cleaned_claims = self._sanitize_claims(llm_result.claims, evidence)
        if (
            not cleaned_claims
            and not llm_result.insufficient_evidence
            and llm_result.candidate_answer.strip()
        ):
            cleaned_claims = self._fallback_claim_from_answer(
                llm_result.candidate_answer.strip(), evidence
            )

        logger.info(
            "Synthesizer generated candidate answer with %d claim(s).",
            len(cleaned_claims),
        )

        return SynthesizerOutput(
            question=cleaned_question,
            candidate_answer=llm_result.candidate_answer.strip(),
            claims=cleaned_claims,
            missing_information=[m.strip() for m in llm_result.missing_information if m.strip()],
            insufficient_evidence=llm_result.insufficient_evidence,
            notes=llm_result.notes.strip(),
        )
