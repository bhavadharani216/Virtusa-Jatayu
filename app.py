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

        if st.button("Load Demo HR Dataset", width="stretch"):
            with st.spinner("Ingesting & indexing sample HR dataset..."):
                loaded = service.load_sample_dataset()
            st.success(f"Loaded {len(loaded)} sample documents.")
            st.rerun()

        st.divider()
        st.subheader("LLM Runtime Status (llama.cpp)")
        status = check_llm_status(service)
        primary_target = status.get("primary_model") or service.settings.llm.primary_model
        active_profile = status.get("profile") or service.settings.llm.profile
        endpoint_url = status.get("base_url") or service.settings.llm.base_url
        st.caption(
            f"Primary Target: `{primary_target}`  \n"
            f"Active Config (`{active_profile}`): `{status['configured_model']}`  \n"
            f"Endpoint: `{endpoint_url}`"
        )
        loaded = status.get("installed_models") or []
        if status.get("reachable") and status.get("model_available"):
            if status.get("exact_model_match") and status.get("is_primary_configured", True):
                st.success("llama.cpp Online & Primary Target (GPT-OSS 20B) Ready")
            else:
                st.info(
                    f"llama.cpp Online (Temporary/Test Model Loaded: `{', '.join(loaded)}`). "
                    f"Primary target remains `{primary_target}`."
                )
        elif status.get("reachable"):
            st.warning("llama.cpp Online, but no model is loaded yet.")
        else:
            st.error("llama.cpp Server Offline")
            if status.get("error"):
                st.caption(status["error"])

    PAGES[selected_page](service)


if __name__ == "__main__":
    main()
