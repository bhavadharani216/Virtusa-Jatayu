"""Centralized LLM configuration for TruthGuard (llama.cpp local server).

All agents and components must read the active model name and runtime options
from this module instead of hardcoding model identifiers or endpoints.
"""

from __future__ import annotations

import os
from functools import lru_cache

from pydantic import BaseModel, Field, field_validator

DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-20b"
DEFAULT_LLAMA_SERVER_URL = "http://127.0.0.1:8080"


class LLMConfig(BaseModel):
    """Configuration for the local llama.cpp OpenAI-compatible inference server."""

    model_name: str = Field(
        default_factory=lambda: os.getenv("TRUTHGUARD_LLM_MODEL", DEFAULT_PRIMARY_MODEL),
        min_length=1,
    )
    base_url: str = Field(
        default_factory=lambda: os.getenv("LLAMA_SERVER_URL", DEFAULT_LLAMA_SERVER_URL),
        min_length=1,
        validate_default=True,
    )
    timeout_seconds: float = Field(
        default_factory=lambda: float(os.getenv("TRUTHGUARD_LLM_TIMEOUT", "120")),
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

    @field_validator("base_url")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        """Strip trailing slashes and optional /v1 suffix for consistent endpoint paths."""
        cleaned = value.strip().rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3]
        return cleaned


@lru_cache(maxsize=1)
def get_llm_config() -> LLMConfig:
    """Return a cached LLMConfig loaded from environment variables."""
    return LLMConfig()
