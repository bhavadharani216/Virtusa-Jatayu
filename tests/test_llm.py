"""Unit tests for centralized LLM config, structured parser, and LlamaCppClient."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
import pytest
from pydantic import BaseModel

from src.llm.llama_client import (
    LLMConnectionError,
    LLMModelNotFoundError,
    LLMResponseError,
    LLMTimeoutError,
    LlamaCppClient,
)
from src.llm.model_config import (
    DEFAULT_LLAMA_SERVER_URL,
    DEFAULT_PRIMARY_MODEL,
    LLMConfig,
    get_llm_config,
)
from src.llm.output_parser import StructuredOutputError, parse_structured_response


class SampleClaimOutput(BaseModel):
    answer: str
    confidence: float
    conflicts_detected: bool


def _mock_http_response(status_code: int, payload: dict) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        json=payload,
        request=httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions"),
    )


def test_default_primary_model_is_gpt_oss_20b(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRUTHGUARD_LLM_PROFILE", raising=False)
    monkeypatch.delenv("TRUTHGUARD_LLM_MODEL", raising=False)
    monkeypatch.delenv("LLAMA_SERVER_URL", raising=False)
    get_llm_config.cache_clear()
    cfg = get_llm_config()
    assert DEFAULT_PRIMARY_MODEL == "openai/gpt-oss-20b"
    assert DEFAULT_LLAMA_SERVER_URL == "http://127.0.0.1:8080"
    assert cfg.profile == "primary"
    assert cfg.primary_model == "openai/gpt-oss-20b"
    assert cfg.model_name == "openai/gpt-oss-20b"
    assert cfg.is_primary_configured is True
    assert cfg.base_url == "http://127.0.0.1:8080"


def test_local_test_profile_selects_qwen_without_overwriting_primary_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRUTHGUARD_LLM_PROFILE", "local_test")
    monkeypatch.delenv("TRUTHGUARD_LLM_MODEL", raising=False)
    monkeypatch.setenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080")
    get_llm_config.cache_clear()
    cfg = get_llm_config()
    assert cfg.profile == "local_test"
    assert cfg.primary_model == "openai/gpt-oss-20b"
    assert cfg.model_name == "qwen2.5-1.5b-instruct-q4_k_m"
    assert cfg.is_primary_configured is False
    get_llm_config.cache_clear()


def test_model_config_normalizes_v1_suffix_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TRUTHGUARD_LLM_PROFILE", raising=False)
    monkeypatch.setenv("TRUTHGUARD_LLM_MODEL", "custom-gguf")
    monkeypatch.setenv("LLAMA_SERVER_URL", "http://127.0.0.1:9090/v1/")
    monkeypatch.setenv("TRUTHGUARD_LLM_TIMEOUT", "45")
    get_llm_config.cache_clear()
    cfg = get_llm_config()
    assert cfg.model_name == "custom-gguf"
    assert cfg.base_url == "http://127.0.0.1:9090"
    assert cfg.timeout_seconds == 45.0
    get_llm_config.cache_clear()


def test_parse_structured_response_handles_markdown_fences() -> None:
    raw = """Here is the JSON result:
```json
{"answer": "12 days", "confidence": 0.95, "conflicts_detected": true}
```"""
    parsed = parse_structured_response(raw, SampleClaimOutput)
    assert parsed.answer == "12 days"
    assert parsed.confidence == 0.95
    assert parsed.conflicts_detected is True


def test_parse_structured_response_rejects_invalid_schema() -> None:
    raw = '{"answer": "12 days"}'
    with pytest.raises(StructuredOutputError):
        parse_structured_response(raw, SampleClaimOutput)


def test_llama_client_retries_on_bad_json_and_succeeds() -> None:
    cfg = LLMConfig(model_name="openai/gpt-oss-20b", max_retries=1)
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.side_effect = [
        _mock_http_response(200, {"choices": [{"message": {"content": "not valid json"}}]}),
        _mock_http_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer": "12 days",
                                    "confidence": 0.9,
                                    "conflicts_detected": True,
                                }
                            )
                        }
                    }
                ]
            },
        ),
    ]
    client = LlamaCppClient(config=cfg, http_client=mock_http)

    result = client.generate_structured("sys", "usr", SampleClaimOutput)
    assert result.answer == "12 days"
    assert mock_http.post.call_count == 2
    retry_messages = mock_http.post.call_args_list[1].kwargs["json"]["messages"]
    assert len(retry_messages) == 4


def test_llama_client_caps_retry_history_for_long_invalid_output() -> None:
    cfg = LLMConfig(model_name="openai/gpt-oss-20b", max_retries=2)
    mock_http = MagicMock(spec=httpx.Client)
    giant_invalid = '{"answer": "' + ("x" * 2000)
    mock_http.post.side_effect = [
        _mock_http_response(200, {"choices": [{"message": {"content": giant_invalid}}]}),
        _mock_http_response(200, {"choices": [{"message": {"content": giant_invalid}}]}),
        _mock_http_response(
            200,
            {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "answer": "12 days",
                                    "confidence": 0.9,
                                    "conflicts_detected": False,
                                }
                            )
                        }
                    }
                ]
            },
        ),
    ]
    client = LlamaCppClient(config=cfg, http_client=mock_http)

    result = client.generate_structured("sys", "usr", SampleClaimOutput)
    assert result.answer == "12 days"
    third_call_messages = mock_http.post.call_args_list[2].kwargs["json"]["messages"]
    assert len(third_call_messages) == 4
    assert len(third_call_messages[2]["content"]) <= 260


def test_llama_client_raises_on_exhausted_retries() -> None:
    cfg = LLMConfig(model_name="openai/gpt-oss-20b", max_retries=1)
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = _mock_http_response(
        200, {"choices": [{"message": {"content": "still invalid"}}]}
    )
    client = LlamaCppClient(config=cfg, http_client=mock_http)

    with pytest.raises(LLMResponseError):
        client.generate_structured("sys", "usr", SampleClaimOutput)


def test_llama_client_handles_timeout() -> None:
    cfg = LLMConfig(model_name="openai/gpt-oss-20b", timeout_seconds=5)
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.side_effect = httpx.ReadTimeout("timed out")
    client = LlamaCppClient(config=cfg, http_client=mock_http)

    with pytest.raises(LLMTimeoutError):
        client.generate_text("sys", "usr")


def test_llama_client_handles_connection_error() -> None:
    cfg = LLMConfig(model_name="openai/gpt-oss-20b")
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.get.side_effect = httpx.ConnectError("connection refused")
    client = LlamaCppClient(config=cfg, http_client=mock_http)

    with pytest.raises(LLMConnectionError):
        client.check_connection()


def test_llama_client_handles_missing_model() -> None:
    cfg = LLMConfig(model_name="openai/gpt-oss-20b")
    mock_http = MagicMock(spec=httpx.Client)
    mock_http.post.return_value = _mock_http_response(404, {"error": {"message": "not found"}})
    client = LlamaCppClient(config=cfg, http_client=mock_http)

    with pytest.raises(LLMModelNotFoundError):
        client.generate_text("sys", "usr")
