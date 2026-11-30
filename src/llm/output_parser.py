"""Structured JSON parsing and Pydantic validation utilities for LLM outputs."""

from __future__ import annotations

import json
import re
from typing import TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


class StructuredOutputError(Exception):
    """Raised when an LLM response cannot be parsed or validated against a schema."""

    def __init__(self, message: str, raw_preview: str = "") -> None:
        super().__init__(message)
        self.raw_preview = raw_preview


def _extract_json_candidate(raw_text: str) -> str:
    """Extract a JSON string from raw LLM output, stripping fences or surrounding prose."""
    cleaned = raw_text.strip()
    if not cleaned:
        raise StructuredOutputError("LLM returned an empty response.")

    fence_match = _CODE_FENCE_PATTERN.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    # If the text already starts with '{' or '[', try it directly first.
    if cleaned.startswith("{") or cleaned.startswith("["):
        return cleaned

    # Otherwise, look for the outermost JSON object or array in the text.
    obj_start = cleaned.find("{")
    obj_end = cleaned.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        return cleaned[obj_start : obj_end + 1]

    arr_start = cleaned.find("[")
    arr_end = cleaned.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        return cleaned[arr_start : arr_end + 1]

    raise StructuredOutputError(
        "No JSON object or array found in LLM response.",
        raw_preview=cleaned[:200],
    )


def parse_structured_response(raw_text: str, schema: type[T]) -> T:
    """Parse raw LLM text into a validated Pydantic model instance."""
    json_candidate = _extract_json_candidate(raw_text)

    try:
        parsed_data = json.loads(json_candidate)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(
            f"Invalid JSON returned by LLM: {exc.msg} at line {exc.lineno}, col {exc.colno}.",
            raw_preview=json_candidate[:200],
        ) from exc

    try:
        return schema.model_validate(parsed_data)
    except ValidationError as exc:
        raise StructuredOutputError(
            f"JSON does not match expected schema {schema.__name__}: {exc.error_count()} validation error(s).",
            raw_preview=json_candidate[:200],
        ) from exc
