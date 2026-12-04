"""Verification script: checks local llama.cpp server connectivity and structured JSON output."""

from __future__ import annotations

import sys
from pathlib import Path

from pydantic import BaseModel

# Ensure project root is on sys.path when run as `python scripts/check_llm.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings
from src.llm import LLMConnectionError, LLMError, LlamaCppClient


class HealthCheckReply(BaseModel):
    status: str
    model_acknowledged: str
    ready: bool


def main() -> int:
    settings = get_settings()
    print(f"Primary target model     : {settings.llm.primary_model}")
    print(f"Active profile           : {settings.llm.profile}")
    print(f"Configured active model  : {settings.llm.model_name}")
    print(f"Configured llama.cpp URL : {settings.llm.base_url}")
    print(f"Timeout (seconds)        : {settings.llm.timeout_seconds}")

    client = LlamaCppClient(config=settings.llm)

    try:
        info = client.check_connection()
    except LLMConnectionError as exc:
        print(f"\n[OFFLINE] {exc}")
        print(
            "Next step: Start llama-server.exe locally (Qwen test) or forward port 8080 "
            "from a compatible GPT-OSS 20B host (see docs/model_switching.md)."
        )
        return 1
    except LLMError as exc:
        print(f"\n[ERROR] {exc}")
        return 1

    print(f"llama.cpp reachable      : {info['reachable']}")
    print(f"Loaded server model(s)   : {info['installed_models']}")
    print(f"Model ready              : {info['model_available']}")
    print(f"Exact model name match   : {info.get('exact_model_match', False)}")
    if not info.get("is_primary_configured", True) or not info.get("exact_model_match", False):
        print(
            f"[INFO] Server reports {info['installed_models']} while primary project target "
            f"is '{settings.llm.primary_model}' (temporary local testing mode active)."
        )

    if not info["model_available"]:
        print("\n[MISSING MODEL] No model is currently loaded in llama-server.")
        return 2

    print("\nTesting structured JSON output with Pydantic validation...")
    try:
        reply = client.generate_structured(
            system_prompt=(
                "You are a system health-check responder. "
                "Reply strictly in JSON matching the requested schema."
            ),
            user_prompt=(
                "Return status='OK', model_acknowledged='<your model name>', and ready=true."
            ),
            schema=HealthCheckReply,
        )
        print("Structured reply validated:", reply.model_dump_json(indent=2))
        return 0
    except LLMError as exc:
        print(f"\n[LLM ERROR] {exc}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
