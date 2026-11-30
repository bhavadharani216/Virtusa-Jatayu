"""Page 4: Evidence Viewer (Supporting vs Contradicting/Rejected Sources)."""

from __future__ import annotations

import streamlit as st

from src.answer import TruthGuardService
from src.ledger import LedgerEntry


def _render_evidence_card(item, is_supporting: bool) -> None:
    title = (
        f"{item.doc_name} — [{item.reason_code}]"
    )
    with st.container(border=True):
        if is_supporting:
            st.success(f"**{title}**")
        elif item.reason_code == "SUPERSEDED":
            st.warning(f"**{title}**")
        else:
            st.error(f"**{title}**")

        c1, c2, c3, c4 = st.columns(4)
        c1.caption(f"**Type:** {item.doc_type}")
        c2.caption(f"**Version:** {item.version or '-'}")
        c3.caption(f"**Pub Date:** {item.publication_date or '-'}")
        c4.caption(f"**Effective Date:** {item.effective_date or '-'}")

        st.caption(
            f"**Authority:** `{item.authority_level}` | "
            f"**Applicability:** `{item.applicability or 'Unspecified'}` | "
            f"**Decision:** `{item.decision}`"
        )
        st.markdown(f"**Decision Explanation:** {item.reason}")
        if item.excerpt:
            st.markdown(f"> {item.excerpt}")


def render_evidence_viewer_page(service: TruthGuardService) -> None:
    """Render supporting and contradicting evidence inspection for any ledger run."""
    st.header("Evidence Viewer")
    st.caption(
        "Inspect why each document source was accepted, superseded, or flagged as conflicting."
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

    st.markdown(f"**Question:** {entry.user_question}")
    st.markdown(f"**Final Verdict (`{entry.resolution_status}`):** {entry.final_answer}")
    st.info(f"**Resolution Explanation:** {entry.explanation}")
    st.divider()

    col_sup, col_rej = st.columns(2)

    with col_sup:
        st.subheader(f"Supporting / Accepted Sources ({len(entry.supporting_evidence)})")
        if not entry.supporting_evidence:
            st.caption("No source was accepted as authoritative for this run.")
        for item in entry.supporting_evidence:
            _render_evidence_card(item, is_supporting=True)

    with col_rej:
        st.subheader(
            f"Contradicting / Superseded / Rejected Sources ({len(entry.contradicting_or_rejected_evidence)})"
        )
        if not entry.contradicting_or_rejected_evidence:
            st.caption("No contradicting or rejected sources recorded.")
        for item in entry.contradicting_or_rejected_evidence:
            _render_evidence_card(item, is_supporting=False)
