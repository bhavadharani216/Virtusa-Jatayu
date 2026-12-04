"""Page 2: Document Management (Upload, Metadata, Extracted Text & Versions)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.answer import TruthGuardService
from src.ingestion import ExtractionError
from src.utils import FileValidationError


def render_document_management_page(service: TruthGuardService) -> None:
    """Render document upload, metadata inspection, extracted text viewer, and editor."""
    st.header("Document Management")
    st.caption(
        "Upload PDF or TXT policies, inspect extracted text, and manage version, "
        "effective date, authority level, and supersession metadata."
    )

    with st.expander("Upload New Document(s)", expanded=True):
        uploaded_files = st.file_uploader(
            "Select PDF or TXT files (max 20 MB each)",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )

        col1, col2, col3 = st.columns(3)
        override_type = col1.selectbox(
            "Optional Doc Type Override",
            ["(Auto-detect)", "policy", "policy_revision", "faq", "memo", "guideline", "other"],
        )
        override_auth = col2.selectbox(
            "Optional Authority Override",
            [
                "(Auto-detect)",
                "authoritative_policy",
                "memo_guidance",
                "informational_faq",
                "draft",
                "unknown",
            ],
        )
        override_version = col3.text_input("Optional Version Override (e.g. v2)")

        col4, col5, col6 = st.columns(3)
        override_pub_date = col4.text_input("Optional Publication Date (YYYY-MM-DD)")
        override_eff_date = col5.text_input("Optional Effective Date (YYYY-MM-DD)")
        override_applicability = col6.text_input("Optional Applicability (e.g. All employees)")

        if st.button("Ingest & Index Uploaded Files", type="primary", disabled=not uploaded_files):
            overrides = {}
            if override_type != "(Auto-detect)":
                overrides["doc_type"] = override_type
            if override_auth != "(Auto-detect)":
                overrides["authority_level"] = override_auth
            if override_version.strip():
                overrides["version"] = override_version.strip()
            if override_pub_date.strip():
                overrides["publication_date"] = override_pub_date.strip()
            if override_eff_date.strip():
                overrides["effective_date"] = override_eff_date.strip()
            if override_applicability.strip():
                overrides["applicability"] = override_applicability.strip()

            for file_obj in uploaded_files or []:
                try:
                    with st.spinner(f"Processing {file_obj.name}..."):
                        res = service.ingest_and_index_bytes(
                            filename=file_obj.name,
                            content_bytes=file_obj.getvalue(),
                            metadata_overrides=overrides or None,
                        )
                    st.success(
                        f"Processed **{res.metadata.doc_name}** "
                        f"({res.metadata.chunk_count} chunk(s), status: {res.metadata.processing_status})."
                    )
                except (FileValidationError, ExtractionError) as exc:
                    st.error(f"Failed to process `{file_obj.name}`: {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error processing `{file_obj.name}`: {exc}")

    st.divider()
    st.subheader("Indexed Document Corpus")
    docs = service.repository.list_documents()

    if not docs:
        st.info("No documents uploaded yet. Upload files above or click **Load Demo HR Dataset** in the sidebar.")
        return

    table_rows = [
        {
            "Doc ID": d.doc_id,
            "Document Name": d.doc_name,
            "Type": d.doc_type,
            "Version": d.version or "-",
            "Pub Date": d.publication_date or "-",
            "Effective Date": d.effective_date or "-",
            "Authority": d.authority_level,
            "Applicability": d.applicability or "-",
            "Supersedes": ", ".join(d.supersedes) if d.supersedes else "-",
            "Status": d.processing_status,
            "Chunks": d.chunk_count,
        }
        for d in docs
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    with st.expander("Danger Zone: Reset Indexed Corpus", expanded=False):
        st.caption(
            "Use this only when isolating a new test suite (e.g. clearing TC01 files before uploading TC02). "
            "Evidence Ledger audit history is preserved."
        )
        confirm_clear = st.checkbox(
            "I confirm deleting all indexed documents and vectors from the corpus.",
            key="confirm_clear_corpus",
        )
        if st.button(
            "Clear All Indexed Documents",
            disabled=not confirm_clear,
            key="clear_corpus_btn",
        ):
            cleared = service.clear_all_documents()
            st.warning(f"Cleared {cleared} document(s) from corpus and retrieval indexes.")
            st.rerun()

    st.divider()
    st.subheader("Inspect Extracted Text & Edit Version / Metadata")
    doc_options = {f"{d.doc_name} ({d.doc_id})": d for d in docs}
    selected_label = st.selectbox("Select Document", list(doc_options.keys()))
    selected_doc = doc_options[selected_label]

    tab_text, tab_meta = st.tabs(["Extracted Text", "Manage Version & Metadata"])

    with tab_text:
        extracted = service.repository.get_extracted_text(selected_doc.doc_id) or ""
        st.text_area(
            "Cleaned Extracted Text",
            value=extracted,
            height=260,
            disabled=True,
        )

    with tab_meta:
        with st.form(key=f"edit_meta_{selected_doc.doc_id}"):
            m1, m2, m3 = st.columns(3)
            new_type = m1.selectbox(
                "Document Type",
                ["policy", "policy_revision", "faq", "memo", "guideline", "other"],
                index=["policy", "policy_revision", "faq", "memo", "guideline", "other"].index(
                    selected_doc.doc_type
                ),
            )
            new_auth = m2.selectbox(
                "Authority Level",
                ["authoritative_policy", "memo_guidance", "informational_faq", "draft", "unknown"],
                index=[
                    "authoritative_policy",
                    "memo_guidance",
                    "informational_faq",
                    "draft",
                    "unknown",
                ].index(selected_doc.authority_level),
            )
            new_version = m3.text_input("Version", value=selected_doc.version or "")

            m4, m5, m6 = st.columns(3)
            new_pub = m4.text_input("Publication Date", value=selected_doc.publication_date or "")
            new_eff = m5.text_input("Effective Date", value=selected_doc.effective_date or "")
            new_app = m6.text_input("Applicability", value=selected_doc.applicability or "")

            new_supersedes = st.text_input(
                "Supersedes (comma-separated document names/versions)",
                value=", ".join(selected_doc.supersedes),
            )

            col_save, col_del = st.columns([3, 1])
            save_clicked = col_save.form_submit_button("Save Metadata Changes", type="primary")
            delete_clicked = col_del.form_submit_button("Delete Document")

            if save_clicked:
                sup_list = [s.strip() for s in new_supersedes.split(",") if s.strip()]
                service.update_document_metadata(
                    selected_doc.doc_id,
                    {
                        "doc_type": new_type,
                        "authority_level": new_auth,
                        "version": new_version.strip() or None,
                        "publication_date": new_pub.strip() or None,
                        "effective_date": new_eff.strip() or None,
                        "applicability": new_app.strip() or None,
                        "supersedes": sup_list,
                    },
                )
                st.success(f"Updated metadata for `{selected_doc.doc_name}`.")
                st.rerun()

            if delete_clicked:
                service.delete_document(selected_doc.doc_id)
                st.warning(f"Deleted `{selected_doc.doc_name}` from corpus and indexes.")
                st.rerun()
