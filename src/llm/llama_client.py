"""Local llama.cpp OpenAI-compatible HTTP client wrapper for TruthGuard."""

from __future__ import annotations

import logging
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel

from src.llm.model_config import LLMConfig, get_llm_config
from src.llm.output_parser import StructuredOutputError, parse_structured_response

T = TypeVar("T", bound=BaseModel)

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base exception for LLM client failures."""


class LLMConnectionError(LLMError):
    """Raised when the local llama.cpp server cannot be reached or is still loading."""


class LLMTimeoutError(LLMError):
    """Raised when a llama.cpp request exceeds the configured timeout."""


class LLMModelNotFoundError(LLMError):
    """Raised when no matching model is loaded on the llama.cpp server."""


class LLMResponseError(LLMError):
    """Raised when the LLM fails to produce a valid response after retries."""


def _extract_chat_content(data: dict[str, Any]) -> str:
    """Extract assistant message text from an OpenAI-compatible /v1/chat/completions payload."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise LLMResponseError("llama.cpp server returned no completion choices.")
    first = choices[0]
    if not isinstance(first, dict):
        raise LLMResponseError("Unexpected choice format returned by llama.cpp server.")
    message = first.get("message")
    if not isinstance(message, dict):
        raise LLMResponseError("Missing message object in llama.cpp completion response.")
    content = message.get("content")
    if content is None:
        raise LLMResponseError("Empty message content returned by llama.cpp server.")
    return str(content)


def _extract_model_ids(models_payload: dict[str, Any]) -> list[str]:
    """Extract loaded model IDs from /v1/models response."""
    items = models_payload.get("data", [])
    if not isinstance(items, list):
        return []
    ids: list[str] = []
    for item in items:
        if isinstance(item, dict) and item.get("id"):
            ids.append(str(item["id"]))
    return ids


class LlamaCppClient:
    """Modular HTTP client for a local llama.cpp llama-server OpenAI-compatible endpoint."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config or get_llm_config()
        self._http = http_client or httpx.Client(
            base_url=self.config.base_url,
            timeout=self.config.timeout_seconds,
        )

    def check_connection(self) -> dict[str, Any]:
        """Check whether llama-server is reachable and inspect loaded model(s)."""
        try:
            health_resp = self._http.get("/health")
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"Timed out connecting to llama.cpp server at {self.config.base_url}."
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError, OSError) as exc:
            raise LLMConnectionError(
                f"Cannot connect to llama.cpp server at {self.config.base_url}. "
                "Ensure llama-server.exe is running."
            ) from exc
        except Exception as exc:
            raise LLMConnectionError(
                f"Failed to query llama.cpp server: {exc}"
            ) from exc

        if health_resp.status_code == 503:
            raise LLMConnectionError(
                f"llama.cpp server at {self.config.base_url} is still loading the model (HTTP 503)."
            )
        if health_resp.status_code >= 400:
            raise LLMConnectionError(
                f"llama.cpp health check failed (HTTP {health_resp.status_code})."
            )

        loaded_models: list[str] = []
        try:
            models_resp = self._http.get("/v1/models")
            if models_resp.status_code == 200:
                loaded_models = _extract_model_ids(models_resp.json())
        except Exception:
            loaded_models = []

        exact_match = self.config.model_name in loaded_models
        return {
            "reachable": True,
            "base_url": self.config.base_url,
            "profile": self.config.profile,
            "primary_model": self.config.primary_model,
            "configured_model": self.config.model_name,
            "is_primary_configured": self.config.is_primary_configured,
            "model_available": exact_match or bool(loaded_models),
            "exact_model_match": exact_match,
            "installed_models": loaded_models,
        }

    def _chat(
        self,
        messages: list[dict[str, str]],
        response_format: dict[str, Any] | None = None,
    ) -> str:
        """Execute a single POST /v1/chat/completions call against llama-server."""
        payload: dict[str, Any] = {
            "model": self.config.model_name,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        if response_format is not None:
            payload["response_format"] = response_format

        try:
            response = self._http.post("/v1/chat/completions", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeoutError(
                f"llama.cpp request timed out after {self.config.timeout_seconds}s "
                f"for model '{self.config.model_name}'."
            ) from exc
        except (httpx.ConnectError, httpx.NetworkError, OSError) as exc:
            raise LLMConnectionError(
                f"Lost connection to llama.cpp server at {self.config.base_url}."
            ) from exc

        if response.status_code == 404:
            raise LLMModelNotFoundError(
                f"Model '{self.config.model_name}' was not found on llama.cpp server at "
                f"{self.config.base_url}."
            )
        if response.status_code == 503:
            raise LLMConnectionError(
                "llama.cpp server is busy or still loading the model (HTTP 503)."
            )
        if response.status_code >= 400:
            detail = response.text[:300]
            raise LLMResponseError(
                f"llama.cpp server returned HTTP {response.status_code}: {detail}"
            )

        try:
            data = response.json()
        except Exception as exc:
            raise LLMResponseError(
                f"llama.cpp server returned non-JSON HTTP body: {exc}"
            ) from exc

        return _extract_chat_content(data)

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a plain-text response from the local llama.cpp server."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self._chat(messages=messages)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        """Generate and validate a Pydantic-structured JSON response with retries."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        json_schema_format: dict[str, Any] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": schema.model_json_schema(),
            },
        }
        fallback_json_format: dict[str, Any] = {"type": "json_object"}

        last_error: Exception | None = None
        attempts = self.config.max_retries + 1
        active_format: dict[str, Any] = json_schema_format

        for attempt in range(1, attempts + 1):
            try:
                raw_content = self._chat(messages=messages, response_format=active_format)
            except LLMResponseError as exc:
                # Some model/server combinations reject strict json_schema grammars with HTTP 400/422;
                # fall back cleanly to json_object mode before failing.
                if (
                    active_format is json_schema_format
                    and "HTTP 4" in str(exc)
                    and "exceed_context_size_error" not in str(exc)
                ):
                    logger.warning(
                        "llama.cpp rejected json_schema format for %s; falling back to json_object.",
                        schema.__name__,
                    )
                    active_format = fallback_json_format
                    raw_content = self._chat(messages=messages, response_format=active_format)
                else:
                    raise

            try:
                return parse_structured_response(raw_content, schema)
            except StructuredOutputError as exc:
                last_error = exc
                logger.warning(
                    "Structured output validation failed on attempt %d/%d for schema %s: %s",
                    attempt,
                    attempts,
                    schema.__name__,
                    str(exc),
                )
                if attempt < attempts:
                    # Trim failed output preview and keep only the initial prompt pair + latest error hint
                    # so repeated retries cannot overflow the model's context window (num_ctx).
                    preview = raw_content[:250] + ("..." if len(raw_content) > 250 else "")
                    retry_messages = [
                        messages[0],
                        messages[1],
                        {"role": "assistant", "content": preview},
                        {
                            "role": "user",
                            "content": (
                                f"Your previous output failed JSON schema validation: {exc}. "
                                "Respond ONLY with concise, complete valid JSON matching the requested schema."
                            ),
                        },
                    ]
                    messages = retry_messages

        raise LLMResponseError(
            f"Failed to obtain valid structured output for {schema.__name__} "
            f"after {attempts} attempt(s): {last_error}"
        )
