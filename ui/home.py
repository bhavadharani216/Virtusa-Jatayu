"""Page 1: TruthGuard Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.answer import TruthGuardService


def render_dashboard_page(service: TruthGuardService) -> None:
    """Render project overview, workflow, corpus metrics, and conflict analytics."""
    st.header("TruthGuard – Adversarial Verification for Multi-Agent Document Q&A")
    st.markdown(
        "TruthGuard verifies evidence *before* presenting an answer. When corporate policies, "
        "FAQs, and revisions disagree, specialized AI agents and deterministic rules detect "
        "contradictions, catch outdated documents, and either prove which source wins or flag "
        "the question as **UNRESOLVED**."
    )

    docs = service.repository.list_documents()
    processed_docs = [d for d in docs if d.processing_status == "PROCESSED"]
    stats = service.ledger.get_statistics()
    recent_entries = service.ledger.list_entries(limit=10)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Uploaded Docs", len(docs))
    c2.metric("Processed Docs", len(processed_docs))
    c3.metric("Total Verifications", stats.total_queries)
    c4.metric("Resolved", stats.resolved_count)
    c5.metric("Unresolved / Conflicts", f"{stats.unresolved_count} / {stats.conflicts_detected_count}")

    st.divider()
    st.subheader("Multi-Agent Verification Workflow")
    w1, w2, w3, w4, w5 = st.columns(5)
    with w1:
        st.info("**1. Retriever Agent**\n\nHybrid ChromaDB semantic + BM25 keyword search with metadata.")
    with w2:
        st.info("**2. Synthesizer Agent**\n\nGenerates preliminary answer and extracts atomic claims.")
    with w3:
        st.warning("**3. Critic / Adversary**\n\nHunts for contradictions, staleness, and unsupported claims.")
    with w4:
        st.success("**4. Resolution Engine**\n\nDeterministic rules evaluate authority, dates, and supersession.")
    with w5:
        st.info("**5. Evidence Ledger**\n\nLogs claims, decisions, and reason codes in SQLite.")

    st.divider()
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Conflict & Resolution Analytics")
        if stats.total_queries == 0:
            st.info("No questions verified yet. Ask a question on **Ask TruthGuard** to populate analytics.")
        else:
            outcome_df = pd.DataFrame(
                [
                    {"Outcome": "RESOLVED", "Count": stats.resolved_count},
                    {"Outcome": "UNRESOLVED", "Count": stats.unresolved_count},
                ]
            )
            fig = px.pie(
                outcome_df,
                names="Outcome",
                values="Count",
                title="Resolution Outcomes",
                color="Outcome",
                color_discrete_map={"RESOLVED": "#2e7d32", "UNRESOLVED": "#d32f2f"},
            )
            fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.subheader("Evidence Reason Codes")
        if not stats.reason_code_counts:
            st.info("Reason code breakdown will appear after running verifications.")
        else:
            rc_df = pd.DataFrame(
                [
                    {"Reason Code": code, "Count": count}
                    for code, count in stats.reason_code_counts.items()
                ]
            )
            fig_rc = px.bar(
                rc_df,
                x="Reason Code",
                y="Count",
                title="Document Decision Reason Codes",
                color="Reason Code",
            )
            fig_rc.update_layout(height=320, showlegend=False, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_rc, use_container_width=True)

    st.divider()
    st.subheader("Recent Questions")
    if not recent_entries:
        st.caption("No recent questions recorded.")
    else:
        rows = [
            {
                "Timestamp": entry.timestamp[:19].replace("T", " "),
                "Question": entry.user_question,
                "Status": entry.resolution_status,
                "Primary Source": entry.primary_source_doc_name or "None (Unresolved)",
                "Conflicts": "Yes" if entry.conflicts_detected else "No",
                "Reason Codes": ", ".join(entry.reason_codes),
            }
            for entry in recent_entries
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
