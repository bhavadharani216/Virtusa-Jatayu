"""TruthGuard Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from ui.chat_page import render_ask_page
from ui.conflict_map import render_conflict_visualization_page
from ui.evidence_page import render_evidence_viewer_page
from ui.home import render_dashboard_page
from ui.ledger_page import render_evidence_ledger_page
from ui.state import check_llm_status, get_truthguard_service
from ui.upload_page import render_document_management_page

PAGES = {
    "1. Dashboard": render_dashboard_page,
    "2. Document Management": render_document_management_page,
    "3. Ask TruthGuard": render_ask_page,
    "4. Evidence Viewer": render_evidence_viewer_page,
    "5. Conflict Visualization": render_conflict_visualization_page,
    "6. Evidence Ledger": render_evidence_ledger_page,
}


def main() -> None:
    st.set_page_config(
        page_title="TruthGuard – Adversarial Verification for Multi-Agent Document Q&A",
        page_icon="🛡️",
        layout="wide",
    )

    service = get_truthguard_service()

    with st.sidebar:
        st.title("TruthGuard")
        st.caption("Adversarial Verification for Multi-Agent Document Q&A")
        st.divider()

        selected_page = st.radio("Navigation", list(PAGES.keys()))
        st.divider()

        docs = service.repository.list_documents()
        stats = service.ledger.get_statistics()
        col1, col2 = st.columns(2)
        col1.metric("Documents", len(docs))
        col2.metric("Ledger Runs", stats.total_queries)

        if st.button("Load Demo HR Dataset", use_container_width=True):
            with st.spinner("Ingesting & indexing sample HR dataset..."):
                loaded = service.load_sample_dataset()
            st.success(f"Loaded {len(loaded)} sample documents.")
            st.rerun()

        st.divider()
        st.subheader("LLM Runtime Status (llama.cpp)")
        status = check_llm_status(service)
        st.caption(f"Configured Model: `{status['configured_model']}`")
        loaded = status.get("installed_models") or []
        if status.get("reachable") and status.get("model_available"):
            if status.get("exact_model_match"):
                st.success("llama.cpp Online & Target Model Ready")
            else:
                st.success(f"llama.cpp Online (Loaded: `{', '.join(loaded)}`)")
        elif status.get("reachable"):
            st.warning("llama.cpp Online, but no model is loaded yet.")
        else:
            st.error("llama.cpp Server Offline")
            if status.get("error"):
                st.caption(status["error"])

    PAGES[selected_page](service)


if __name__ == "__main__":
    main()
