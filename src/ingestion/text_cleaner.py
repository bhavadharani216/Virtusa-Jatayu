"""Text normalization and cleaning utilities for extracted document text."""

from __future__ import annotations

import re
import unicodedata

# Matches control chars except \n, \r, \t
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Fixes line-wrapped hyphenated words like "employ-\nees" -> "employees"
_HYPHEN_WRAP_RE = re.compile(r"([A-Za-z])-\n([A-Za-z])")
# Collapses horizontal spaces/tabs
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t]+")
# Collapses 3+ consecutive newlines into 2
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_text(raw_text: str) -> str:
    """Normalize unicode, whitespace, and line breaks while preserving numbers and structure."""
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFKC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS_RE.sub("", text)
    text = _HYPHEN_WRAP_RE.sub(r"\1\2", text)

    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _EXCESS_NEWLINES_RE.sub("\n\n", cleaned)
    return cleaned.strip()
