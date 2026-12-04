"""Shared Streamlit session helpers and badge formatting for TruthGuard UI."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from src.answer import TruthGuardService
from src.llm import LLMError
from src.utils import setup_logging


@st.cache_resource
def get_truthguard_service() -> TruthGuardService:
    """Create and cache the TruthGuardService across Streamlit reruns."""
    settings = get_settings()
    settings.ensure_directories()
    setup_logging(log_dir=settings.logs_dir, level=settings.log_level)
    return TruthGuardService(settings=settings)


def check_llm_status(service: TruthGuardService) -> dict:
    """Safely check local llama.cpp server connectivity without crashing the UI if offline."""
    try:
        return service.llm_client.check_connection()
    except LLMError as exc:
        return {
            "reachable": False,
            "base_url": service.settings.llm.base_url,
            "profile": service.settings.llm.profile,
            "primary_model": service.settings.llm.primary_model,
            "configured_model": service.settings.llm.model_name,
            "is_primary_configured": service.settings.llm.is_primary_configured,
            "model_available": False,
            "installed_models": [],
            "error": str(exc),
        }


def reason_code_badge(code: str) -> str:
    """Return a readable status label with icon for standard TruthGuard reason codes."""
    mapping = {
        "SUPPORTED": "SUPPORTED",
        "SUPERSEDED": "SUPERSEDED",
        "CONTRADICTED": "CONTRADICTED",
        "UNSUPPORTED": "UNSUPPORTED",
        "UNRESOLVED": "UNRESOLVED",
        "UNCERTAIN": "UNCERTAIN",
    }
    return mapping.get(code, code)
