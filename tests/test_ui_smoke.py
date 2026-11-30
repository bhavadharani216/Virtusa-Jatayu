"""Smoke tests verifying app.py and all 6 Streamlit UI page renderers."""

from __future__ import annotations

import json
import math
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

import app as root_app
from config.settings import AppSettings
from src.answer import TruthGuardService
from src.llm import LLMConfig, LlamaCppClient
from ui.chat_page import _render_response, render_ask_page
from ui.conflict_map import render_conflict_visualization_page
from ui.evidence_page import render_evidence_viewer_page
from ui.home import render_dashboard_page
from ui.ledger_page import render_evidence_ledger_page
from ui.state import check_llm_status, reason_code_badge
from ui.upload_page import render_document_management_page


class OfflineUIEmbedder:
    """Fast offline embedder for UI smoke tests."""

    _TOPICS = (
        ("leave", "carry", "forward", "annual"),
        ("travel", "meal", "allowance", "reimbursed", "domestic"),
    )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            raw = [
                float(sum(1 for kw in group if kw in lower)) + 0.05
                for group in self._TOPICS
            ]
            norm = math.sqrt(sum(v * v for v in raw)) or 1.0
            vectors.append([v / norm for v in raw])
        return vectors

    def embed_query(self, query: str) -> list[float]:
        return self.embed_texts([query])[0]


class _DummyColumn:
    """Minimal Streamlit column/container stub for headless page smoke tests."""

    def __enter__(self) -> _DummyColumn:
        return self

    def __exit__(self, *args) -> None:
        return None

    def __getattr__(self, name: str):
        def _noop(*args, **kwargs):
            if name == "selectbox" and len(args) >= 2 and args[1]:
                return args[1][0]
            if name == "number_input":
                return kwargs.get("value", 50)
            if name in {"button", "form_submit_button"}:
                return False
            if name == "text_input":
                return kwargs.get("value", "")
            return None

        return _noop


class _DummyStreamlit:
    """Minimal Streamlit module double allowing all 6 pages to execute end-to-end."""

    def __init__(self) -> None:
        self.session_state: dict = {}
        self.rendered_headers: list[str] = []

    def header(self, text: str, *args, **kwargs) -> None:
        self.rendered_headers.append(text)

    def columns(self, spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_DummyColumn() for _ in range(count)]

    def tabs(self, labels):
        return [_DummyColumn() for _ in labels]

    @contextmanager
    def expander(self, *args, **kwargs):
        yield _DummyColumn()

    @contextmanager
    def container(self, *args, **kwargs):
        yield _DummyColumn()

    @contextmanager
    def form(self, *args, **kwargs):
        yield _DummyColumn()

    @contextmanager
    def spinner(self, *args, **kwargs):
        yield None

    def selectbox(self, label, options, index=0, **kwargs):
        return options[index] if options else None

    def number_input(self, label, **kwargs):
        return kwargs.get("value", 50)

    def text_input(self, label, **kwargs):
        return kwargs.get("value", "")

    def file_uploader(self, *args, **kwargs):
        return None

    def button(self, *args, **kwargs):
        return False

    def __getattr__(self, name: str):
        return lambda *args, **kwargs: None


def test_all_six_ui_pages_render_with_populated_service(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = AppSettings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        sample_docs_dir=tmp_path / "data" / "sample_documents",
        processed_dir=tmp_path / "data" / "processed",
        evaluation_dir=tmp_path / "data" / "evaluation",
        chroma_dir=tmp_path / "data" / "chroma_db",
        db_path=tmp_path / "data" / "truthguard.db",
        logs_dir=tmp_path / "logs",
    )
    llm_config = LLMConfig(model_name="openai/gpt-oss-20b")
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.get.side_effect = [
        httpx.Response(
            status_code=200,
            json={"status": "ok"},
            request=httpx.Request("GET", "http://127.0.0.1:8080/health"),
        ),
        httpx.Response(
            status_code=200,
            json={"data": []},
            request=httpx.Request("GET", "http://127.0.0.1:8080/v1/models"),
        ),
    ]
    mock_http.post.side_effect = [
        httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "candidate_answer": "Employees can carry forward 12 leave days.",
                                    "claims": [
                                        {
                                            "claim_id": "c1",
                                            "claim": "Employees can carry forward 12 leave days.",
                                            "source_doc_names": ["HR_Policy_Revision_v2.txt"],
                                            "evidence_chunk_ids": [],
                                            "evidence_quote": "12 leave days",
                                        }
                                    ],
                                    "missing_information": [],
                                    "insufficient_evidence": False,
                                    "notes": "",
                                }
                            )
                        }
                    }
                ]
            },
            request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
        ),
        httpx.Response(
            status_code=200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "claim_verifications": [
                                        {
                                            "claim_id": "c1",
                                            "claim": "Employees can carry forward 12 leave days.",
                                            "status": "SUPPORTED",
                                            "supporting_doc_names": ["HR_Policy_Revision_v2.txt"],
                                            "contradicting_doc_names": ["HR_Policy_v1.txt", "HR_FAQ.txt"],
                                            "supporting_chunk_ids": [],
                                            "contradicting_chunk_ids": [],
                                            "reasoning": "Revision v2 supersedes Policy v1.",
                                        }
                                    ],
                                    "conflicts": [],
                                    "staleness_findings": [],
                                    "recommended_unresolved": False,
                                    "missing_evidence": [],
                                    "adversarial_critique": "v1 superseded; FAQ is non-authoritative.",
                                }
                            )
                        }
                    }
                ]
            },
            request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
        ),
    ]
    llm_client = LlamaCppClient(config=llm_config, http_client=mock_http)

    service = TruthGuardService(
        settings=settings,
        llm_client=llm_client,
        embedder=OfflineUIEmbedder(),
    )
    service.load_sample_dataset()
    resp = service.ask("How many leave days can I carry forward?")

    dummy_st = _DummyStreamlit()
    dummy_st.session_state["latest_response"] = resp

    import ui.chat_page as chat_page
    import ui.conflict_map as conflict_map
    import ui.evidence_page as evidence_page
    import ui.home as home
    import ui.ledger_page as ledger_page
    import ui.upload_page as upload_page

    for mod in (home, upload_page, chat_page, evidence_page, conflict_map, ledger_page):
        monkeypatch.setattr(mod, "st", dummy_st)

    assert len(root_app.PAGES) == 6
    assert reason_code_badge("SUPPORTED") == "SUPPORTED"
    assert check_llm_status(service)["configured_model"] == "openai/gpt-oss-20b"

    render_dashboard_page(service)
    render_document_management_page(service)
    render_ask_page(service)
    _render_response(resp)
    render_evidence_viewer_page(service)
    render_conflict_visualization_page(service)
    render_evidence_ledger_page(service)

    assert len(dummy_st.rendered_headers) == 6
