"""Page 3: Ask TruthGuard (Interactive Multi-Agent Q&A and Verification)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.answer import TruthGuardResponse, TruthGuardService
from src.llm import LLMError


def _render_response(resp: TruthGuardResponse) -> None:
    """Render the full multi-agent trace for a TruthGuardResponse."""
    res = resp.resolution

    st.divider()
    if res.status == "RESOLVED":
        st.success(f"### Verified Answer (RESOLVED)\n\n{res.final_answer}")
        meta_cols = st.columns(4)
        meta_cols[0].metric("Primary Source", res.primary_source_doc_name or "-")
        meta_cols[1].metric("Version", res.primary_source_version or "-")
        meta_cols[2].metric("Effective / Pub Date", res.primary_source_date or "-")
        meta_cols[3].metric("Latency", f"{resp.latency_ms:.0f} ms")
    else:
        st.error(f"### Conflict / Uncertainty Detected (UNRESOLVED)\n\n{res.final_answer}")
        st.warning(f"**Recommended Action:** {res.recommended_action}")

    st.info(f"**Resolution Explanation:** {res.explanation}")
    if res.reason_codes_summary:
        st.caption(f"Reason Codes: `{', '.join(res.reason_codes_summary)}` | Ledger ID: `{resp.ledger_entry.ledger_id}`")

    # Stage 2 & 3: Candidate Answer & Critic Audit
    col_synth, col_critic = st.columns(2)
    with col_synth:
        st.subheader("Synthesizer Agent (Preliminary)")
        st.write(resp.synthesizer_output.candidate_answer)
        if resp.synthesizer_output.missing_information:
            st.caption("Missing information flagged by Synthesizer:")
            for item in resp.synthesizer_output.missing_information:
                st.markdown(f"- {item}")

    with col_critic:
        st.subheader("Critic / Adversary Agent Audit")
        st.write(
            resp.verification_report.adversarial_critique
            or "No additional adversarial notes."
        )
        flags = []
        if resp.verification_report.conflicts_detected:
            flags.append("Conflicts Detected")
        if resp.verification_report.staleness_detected:
            flags.append("Staleness / Supersession Detected")
        if resp.verification_report.unsupported_claims_detected:
            flags.append("Unsupported / Uncertain Claims")
        if flags:
            st.warning(" | ".join(flags))

    # Claim-by-claim verification table
    st.subheader("Claim-Level Verification")
    if not resp.verification_report.claim_verifications:
        st.caption("No individual claims were extracted.")
    else:
        claim_rows = [
            {
                "Claim": c.claim,
                "Status": c.status,
                "Supporting Sources": ", ".join(c.supporting_doc_names) or "-",
                "Contradicting Sources": ", ".join(c.contradicting_doc_names) or "-",
                "Reasoning": c.reasoning,
            }
            for c in resp.verification_report.claim_verifications
        ]
        st.dataframe(pd.DataFrame(claim_rows), width="stretch", hide_index=True)

    # Stage 1: Retrieved Passages
    with st.expander(f"Retrieved Passages ({len(resp.evidence)})", expanded=False):
        if not resp.evidence:
            st.caption("No passages retrieved from the corpus.")
        for idx, ev in enumerate(resp.evidence, start=1):
            st.markdown(
                f"**{idx}. {ev.doc_name}** "
                f"(`{ev.doc_type}` | version: `{ev.version or '-'}` | "
                f"pub: `{ev.publication_date or '-'}` | eff: `{ev.effective_date or '-'}` | "
                f"authority: `{ev.authority_level}` | score: `{ev.combined_score:.3f}` via `{ev.retrieval_method}`)"
            )
            st.code(ev.text, language=None)


def render_ask_page(service: TruthGuardService) -> None:
    """Render the Ask TruthGuard Q&A interface."""
    st.header("Ask TruthGuard")
    st.caption(
        "Submit a natural-language question. TruthGuard retrieves passages, generates a "
        "candidate answer, challenges it adversarially, and applies deterministic resolution rules."
    )

    docs = service.repository.list_documents()
    if not docs:
        st.warning(
            "No documents are currently indexed. Upload documents on **Document Management** "
            "or click **Load Demo HR Dataset** in the sidebar."
        )

    doc_label_to_id = {
        f"{d.doc_name} ({d.version or d.doc_type}) [{d.doc_id}]": d.doc_id for d in docs
    }
    doc_labels = list(doc_label_to_id.keys())
    selected_doc_ids: list[str] | None = None
    if docs:
        selected_labels = st.multiselect(
            "Document Scope (Optional Isolation Filter)",
            options=doc_labels,
            default=doc_labels,
            help="Search across all indexed documents or limit retrieval to specific files (e.g. TC02 only).",
        )
        # Preserve full-corpus behavior in headless test doubles where multiselect returns None
        if selected_labels is not None:
            selected_doc_ids = [doc_label_to_id[lbl] for lbl in selected_labels]
            if not selected_doc_ids:
                st.warning("Select at least one document in Document Scope to verify answers.")

    st.markdown("**Quick Demo Questions:**")
    q_col1, q_col2 = st.columns(2)
    if q_col1.button("Demo 1 (Resolved): Leave Carry-Forward", width="stretch"):
        st.session_state["ask_question_input"] = "How many leave days can I carry forward?"
    if q_col2.button("Demo 2 (Unresolved): Domestic Travel Meal Cap", width="stretch"):
        st.session_state["ask_question_input"] = (
            "What is the domestic business travel meal allowance?"
        )

    question = st.text_input(
        "Enter your question",
        key="ask_question_input",
        placeholder="e.g., How many leave days can I carry forward?",
    )
    user_applicability = st.text_input(
        "Optional Applicability Context (e.g., Full-time employees, Part-time employees)",
        placeholder="Leave blank unless testing role-specific applicability",
    )

    no_scope_selected = bool(docs) and selected_doc_ids is not None and len(selected_doc_ids) == 0
    if st.button("Verify & Answer", type="primary", disabled=not question.strip() or no_scope_selected):
        try:
            with st.spinner("Running Retriever -> Synthesizer -> Critic -> Resolution Engine..."):
                response = service.ask(
                    question=question,
                    user_applicability=user_applicability.strip() or None,
                    doc_ids=selected_doc_ids,
                )
            st.session_state["latest_response"] = response
        except LLMError as exc:
            st.error(f"LLM Runtime Error: {exc}")
            st.info(
                "Ensure the local `llama.cpp` server (`llama-server.exe`) is running at "
                f"`{service.settings.llm.base_url}` with a compatible GGUF model loaded."
            )
        except Exception as exc:
            st.error(f"Verification pipeline failed: {exc}")

    latest: TruthGuardResponse | None = st.session_state.get("latest_response")
    if latest is not None:
        _render_response(latest)
