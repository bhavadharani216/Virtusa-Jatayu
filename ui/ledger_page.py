"""Page 6: Conflict-Aware Evidence Ledger (Full Audit History)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.answer import TruthGuardService
from src.ledger import LedgerEntry


def render_evidence_ledger_page(service: TruthGuardService) -> None:
    """Render the Conflict-Aware Evidence Ledger audit trail and JSON export."""
    st.header("Conflict-Aware Evidence Ledger")
    st.caption(
        "Complete, traceable SQLite audit record of every question, claim status, "
        "accepted/rejected evidence, resolution decision, and reason code."
    )

    f1, f2 = st.columns([2, 1])
    status_filter = f1.selectbox(
        "Filter by Resolution Decision",
        ["ALL", "RESOLVED", "UNRESOLVED"],
    )
    limit = f2.number_input("Max Records", min_value=5, max_value=200, value=50, step=5)

    entries = service.ledger.list_entries(
        limit=int(limit),
        status_filter=None if status_filter == "ALL" else status_filter,
    )

    if not entries:
        st.info("No ledger entries match the current filter.")
        return

    summary_rows = [
        {
            "Ledger ID": e.ledger_id,
            "Timestamp": e.timestamp[:19].replace("T", " "),
            "Question": e.user_question,
            "Resolution": e.resolution_status,
            "Primary Source": e.primary_source_doc_name or "-",
            "Reason Codes": ", ".join(e.reason_codes),
            "Latency (ms)": round(e.latency_ms, 1),
        }
        for e in entries
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Inspect Ledger Record")
    record_map = {
        f"{e.ledger_id} | [{e.resolution_status}] {e.user_question}": e for e in entries
    }
    selected_key = st.selectbox("Choose Ledger Record", list(record_map.keys()))
    entry: LedgerEntry = record_map[selected_key]

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Candidate Answer (Synthesizer):**")
        st.info(entry.candidate_answer)
    with col_b:
        st.markdown(f"**Final Answer ({entry.resolution_status}):**")
        if entry.resolution_status == "RESOLVED":
            st.success(entry.final_answer)
        else:
            st.error(entry.final_answer)

    st.markdown(f"**Explanation:** {entry.explanation}")
    if entry.adversarial_critique:
        st.markdown(f"**Critic Audit Notes:** {entry.adversarial_critique}")

    st.markdown("**Claim-Level Statuses:**")
    if entry.claims:
        claim_rows = [
            {
                "Claim ID": c.claim_id,
                "Claim": c.claim,
                "Status": c.status,
                "Supporting Docs": ", ".join(c.supporting_doc_names) or "-",
                "Contradicting Docs": ", ".join(c.contradicting_doc_names) or "-",
                "Reasoning": c.reasoning,
            }
            for c in entry.claims
        ]
        st.dataframe(pd.DataFrame(claim_rows), use_container_width=True, hide_index=True)
    else:
        st.caption("No claims recorded for this entry.")

    st.markdown("**Evidence Decisions & Reason Codes:**")
    decision_items = entry.supporting_evidence + entry.contradicting_or_rejected_evidence
    if decision_items:
        dec_rows = [
            {
                "Document": d.doc_name,
                "Version": d.version or "-",
                "Pub Date": d.publication_date or "-",
                "Effective Date": d.effective_date or "-",
                "Decision": d.decision,
                "Reason Code": d.reason_code,
                "Explanation": d.reason,
            }
            for d in decision_items
        ]
        st.dataframe(pd.DataFrame(dec_rows), use_container_width=True, hide_index=True)

    col_dl, col_del = st.columns([3, 1])
    with col_dl:
        st.download_button(
            label="Download Ledger Record (JSON)",
            data=entry.model_dump_json(indent=2),
            file_name=f"{entry.ledger_id}.json",
            mime="application/json",
        )
    with col_del:
        if st.button("Delete Record", key=f"del_{entry.ledger_id}"):
            service.ledger.delete_entry(entry.ledger_id)
            st.warning(f"Deleted ledger entry `{entry.ledger_id}`.")
            st.rerun()
