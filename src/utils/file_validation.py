"""File validation and safe filename handling for uploaded documents."""

from __future__ import annotations

import re
from pathlib import Path


class FileValidationError(Exception):
    """Raised when an uploaded or input document fails security/format validation."""


_SAFE_CHARS_PATTERN = re.compile(r"[^A-Za-z0-9._-]+")
_PDF_MAGIC_BYTES = b"%PDF-"


def sanitize_filename(filename: str) -> str:
    """Strip directory paths and unsafe characters to prevent path traversal."""
    if not filename or not filename.strip():
        raise FileValidationError("Filename cannot be empty.")

    # Path.name removes any directory components (e.g. ../../secret.txt -> secret.txt).
    base_name = Path(filename.replace("\\", "/")).name.strip()
    if not base_name or base_name in {".", ".."}:
        raise FileValidationError("Invalid filename provided.")

    cleaned = _SAFE_CHARS_PATTERN.sub("_", base_name).strip("._")
    if not cleaned:
        raise FileValidationError("Filename contains no valid characters.")

    # Preserve extension even if base became short.
    ext = Path(base_name).suffix.lower()
    if ext and not cleaned.lower().endswith(ext):
        cleaned = f"{cleaned}{ext}"
    return cleaned


def validate_upload(
    filename: str,
    content_bytes: bytes,
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt"),
    max_upload_mb: int = 20,
) -> tuple[str, str]:
    """Validate filename, extension, size limit, and basic file signature.

    Returns:
        Tuple of (sanitized_filename, normalized_extension).
    """
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()

    normalized_allowed = {e.lower() for e in allowed_extensions}
    if ext not in normalized_allowed:
        raise FileValidationError(
            f"Unsupported file type '{ext or 'none'}'. Allowed types: {sorted(normalized_allowed)}."
        )

    if not content_bytes:
        raise FileValidationError(f"File '{safe_name}' is empty (0 bytes).")

    max_bytes = max_upload_mb * 1024 * 1024
    if len(content_bytes) > max_bytes:
        size_mb = len(content_bytes) / (1024 * 1024)
        raise FileValidationError(
            f"File '{safe_name}' ({size_mb:.2f} MB) exceeds the {max_upload_mb} MB upload limit."
        )

    if ext == ".pdf" and not content_bytes.lstrip().startswith(_PDF_MAGIC_BYTES):
        raise FileValidationError(
            f"File '{safe_name}' has a .pdf extension but does not appear to be a valid PDF."
        )

    if ext == ".txt":
        # Reject binary payloads disguised as .txt (null bytes are invalid in plain text).
        if b"\x00" in content_bytes:
            raise FileValidationError(
                f"File '{safe_name}' contains binary null bytes and is not valid plain text."
            )

    return safe_name, ext
