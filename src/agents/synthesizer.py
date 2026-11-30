"""Agent 2: Synthesizer Agent for generating preliminary answers and claims."""

from __future__ import annotations

from pydantic import BaseModel, Field

from src.agents.prompts import SYNTHESIZER_SYSTEM_PROMPT, build_synthesizer_user_prompt
from src.llm.llama_client import LlamaCppClient
from src.retrieval.retriever import RetrievedEvidence
from src.utils.logging_config import get_logger
from src.verification.models import SynthesizedClaim, SynthesizerOutput

logger = get_logger(__name__)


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
    def _sanitize_claims(
        claims: list[SynthesizedClaim],
        evidence: list[RetrievedEvidence],
    ) -> list[SynthesizedClaim]:
        """Strip any fabricated chunk IDs or document names not present in retrieved evidence."""
        valid_chunk_ids = {item.chunk_id for item in evidence}
        valid_doc_names = {item.doc_name for item in evidence}
        chunk_to_doc = {item.chunk_id: item.doc_name for item in evidence}

        sanitized: list[SynthesizedClaim] = []
        for idx, claim in enumerate(claims, start=1):
            kept_chunks = [cid for cid in claim.evidence_chunk_ids if cid in valid_chunk_ids]
            kept_docs = [name for name in claim.source_doc_names if name in valid_doc_names]

            # Backfill doc name from verified chunk IDs if the model omitted doc_name
            for cid in kept_chunks:
                doc_name = chunk_to_doc[cid]
                if doc_name not in kept_docs:
                    kept_docs.append(doc_name)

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
