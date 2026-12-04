"""Centralized LLM configuration and switching profiles for TruthGuard (llama.cpp server).

All agents and components must read the active model name and runtime options
from this module instead of hardcoding model identifiers or endpoints.

Primary configured target remains `openai/gpt-oss-20b` for compatible (>=24-32 GB RAM
or >=16 GB VRAM) hosts or remote/lab `llama-server` instances. A `local_test` profile
explicitly selects `qwen2.5-1.5b-instruct-q4_k_m` for temporary low-RAM laptop testing
without misrepresenting Qwen as GPT-OSS 20B.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-20b"
DEFAULT_LOCAL_TEST_MODEL = "qwen2.5-1.5b-instruct-q4_k_m"
DEFAULT_LLAMA_SERVER_URL = "http://127.0.0.1:8080"

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "primary": {
        "model_name": DEFAULT_PRIMARY_MODEL,
        "base_url": DEFAULT_LLAMA_SERVER_URL,
        "is_temporary_test": False,
        "description": "Primary target (GPT-OSS 20B on compatible local/remote/lab >=16-32 GB host)",
    },
    "local_test": {
        "model_name": DEFAULT_LOCAL_TEST_MODEL,
        "base_url": DEFAULT_LLAMA_SERVER_URL,
        "is_temporary_test": True,
        "description": "Temporary local laptop testing model (Qwen 2.5 1.5B Instruct Q4_K_M)",
    },
}


def _env_profile_default() -> str:
    raw = os.getenv("TRUTHGUARD_LLM_PROFILE", "primary").strip().lower()
    return raw if raw in MODEL_PROFILES else "primary"


class LLMConfig(BaseModel):
    """Configuration for the OpenAI-compatible llama.cpp inference server."""

    profile: str = Field(default_factory=_env_profile_default)
    primary_model: str = DEFAULT_PRIMARY_MODEL
    model_name: str = Field(
        default_factory=lambda: os.getenv("TRUTHGUARD_LLM_MODEL", ""),
    )
    base_url: str = Field(
        default_factory=lambda: os.getenv("LLAMA_SERVER_URL", ""),
        validate_default=True,
    )
    timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("TRUTHGUARD_LLM_TIMEOUT", "180")),
        gt=0,
    )
    temperature: float = Field(
        default_factory=lambda: float(os.getenv("TRUTHGUARD_LLM_TEMPERATURE", "0.1")),
        ge=0.0,
        le=2.0,
    )
    num_ctx: int = Field(
        default_factory=lambda: int(os.getenv("TRUTHGUARD_LLM_NUM_CTX", "4096")),
        ge=512,
    )
    max_tokens: int = Field(
        default_factory=lambda: int(os.getenv("TRUTHGUARD_LLM_MAX_TOKENS", "1024")),
        ge=64,
    )
    max_retries: int = Field(
        default_factory=lambda: int(os.getenv("TRUTHGUARD_LLM_MAX_RETRIES", "2")),
        ge=0,
        le=5,
    )

    @model_validator(mode="before")
    @classmethod
    def _apply_profile_defaults(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        profile_key = str(data.get("profile") or _env_profile_default()).strip().lower()
        if profile_key not in MODEL_PROFILES:
            profile_key = "primary"
        profile_spec = MODEL_PROFILES[profile_key]
        updated = dict(data)
        updated["profile"] = profile_key
        if not str(updated.get("model_name") or "").strip():
            updated["model_name"] = os.getenv("TRUTHGUARD_LLM_MODEL") or profile_spec["model_name"]
        if not str(updated.get("base_url") or "").strip():
            updated["base_url"] = os.getenv("LLAMA_SERVER_URL") or profile_spec["base_url"]
        return updated

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        """Strip trailing slashes and optional /v1 suffix for consistent endpoint paths."""
        cleaned = value.strip().rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3]
        return cleaned

    @property
    def is_primary_configured(self) -> bool:
        """Return True only when the active model targets GPT-OSS 20B."""
        return self.model_name.strip().lower() == DEFAULT_PRIMARY_MODEL.lower()


@lru_cache(maxsize=1)
def get_llm_config() -> LLMConfig:
    """Return a cached LLMConfig loaded from profile and environment variables."""
    return LLMConfig()
