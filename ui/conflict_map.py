"""Page 5: Conflict Visualization (Conflicting Claims, Supersessions & Comparisons)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.answer import TruthGuardService
from src.ledger import LedgerEntry


def render_conflict_visualization_page(service: TruthGuardService) -> None:
    """Visualize conflicting claims, superseded sources, and unresolved conflicts."""
    st.header("Conflict Visualization")
    st.caption(
        "Compare disagreeing source documents side by side, inspect superseded policies, "
        "and review unresolved conflicts."
    )

    entries = service.ledger.list_entries(limit=50)
    if not entries:
        st.info("No verification runs recorded yet. Ask a question on **Ask TruthGuard** first.")
        return

    options = {
        f"[{e.resolution_status}] {e.user_question} ({e.ledger_id})": e for e in entries
    }
    selected_label = st.selectbox("Select Verification Run", list(options.keys()))
    entry: LedgerEntry = options[selected_label]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Resolution Status", entry.resolution_status)
    c2.metric("Detected Conflicts", len(entry.conflicts))
    superseded_items = [
        d for d in entry.contradicting_or_rejected_evidence if d.reason_code == "SUPERSEDED"
    ]
    c3.metric("Superseded Sources", len(superseded_items))
    unresolved_items = [
        d for d in entry.contradicting_or_rejected_evidence if d.reason_code == "UNRESOLVED"
    ]
    c4.metric("Unresolved Sources", len(unresolved_items))

    st.divider()
    st.subheader("Side-by-Side Document Conflicts")
    if not entry.conflicts:
        st.success("No direct document-to-document conflicts were flagged in this run.")
    else:
        for cf in entry.conflicts:
            with st.container(border=True):
                st.markdown(
                    f"**Conflict `{cf.conflict_id}`** — Type: `{cf.conflict_type.upper()}` | "
                    f"Severity: `{cf.severity.upper()}`"
                )
                st.caption(cf.description)
                left, right = st.columns(2)
                with left:
                    st.info(f"**Source A: {cf.doc_a_name}**\n\n{cf.statement_a or '(See document excerpt)'}")
                with right:
                    st.warning(f"**Source B: {cf.doc_b_name}**\n\n{cf.statement_b or '(See document excerpt)'}")

    st.divider()
    st.subheader("Source Authority & Precedence Comparison")
    all_sources = entry.supporting_evidence + entry.contradicting_or_rejected_evidence
    if all_sources:
        comp_rows = [
            {
                "Document": s.doc_name,
                "Type": s.doc_type,
                "Version": s.version or "-",
                "Pub Date": s.publication_date or "-",
                "Effective Date": s.effective_date or "-",
                "Authority": s.authority_level,
                "Decision": s.decision,
                "Reason Code": s.reason_code,
            }
            for s in all_sources
        ]
        comp_df = pd.DataFrame(comp_rows)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        # Visual summary chart of decisions by reason code
        counts_df = (
            comp_df.groupby(["Reason Code", "Document"]).size().reset_index(name="Count")
        )
        fig = px.bar(
            counts_df,
            x="Document",
            y="Count",
            color="Reason Code",
            title="Source Disposition Map",
            color_discrete_map={
                "SUPPORTED": "#2e7d32",
                "SUPERSEDED": "#ed6c02",
                "CONTRADICTED": "#d32f2f",
                "UNSUPPORTED": "#757575",
                "UNRESOLVED": "#9c27b0",
            },
        )
        fig.update_layout(height=320, yaxis=dict(dtick=1), margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.divider()
    col_sup, col_unres = st.columns(2)
    with col_sup:
        st.subheader("Superseded Sources")
        if not superseded_items:
            st.caption("None in this run.")
        for item in superseded_items:
            st.warning(f"**{item.doc_name}** (`{item.version or '-'}`): {item.reason}")

    with col_unres:
        st.subheader("Unresolved Conflicts")
        if not unresolved_items:
            st.caption("No unresolved conflicts in this run.")
        for item in unresolved_items:
            st.error(f"**{item.doc_name}** (`{item.version or '-'}`): {item.reason}")
