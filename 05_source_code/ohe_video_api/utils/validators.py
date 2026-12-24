"""Validation helpers for filenames, upload sizes, IDs, and video containers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Tuple

from config import settings

SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def sanitize_filename(filename: str) -> str:
    """Strips directory components and unsafe characters while preserving extension."""
    base = Path(filename or "").name
    stem = Path(base).stem
    ext = Path(base).suffix.lower()
    safe_stem = re.sub(r"[^a-zA-Z0-9._-]", "_", stem).strip("._") or "video"
    safe_ext = re.sub(r"[^a-z0-9.]", "", ext)
    return f"{safe_stem[:120]}{safe_ext}"


def validate_upload_params(filename: str, total_size_bytes: int) -> Tuple[bool, str]:
    safe_name = sanitize_filename(filename)
    ext = Path(safe_name).suffix.lower()
    if not ext or ext not in settings.supported_extensions:
        return False, f"Unsupported video extension '{ext}'. Supported: {', '.join(settings.supported_extensions)}"
    if total_size_bytes <= 0:
        return False, "Upload file size must be > 0 bytes."
    if total_size_bytes > settings.max_upload_bytes:
        max_gb = settings.max_upload_bytes / (1024 ** 3)
        return False, f"File size {total_size_bytes} bytes exceeds {max_gb:.1f} GB limit."
    return True, ""


def validate_identifier(value: str, label: str = "id") -> str:
    if not value or not SAFE_ID_RE.match(value):
        raise ValueError(f"Invalid {label}: must match [a-zA-Z0-9_-]{{8,64}}")
    return value


def safe_resolve_child(parent_dir: Path, child_path: Path) -> Path:
    """Prevents path traversal outside parent_dir."""
    resolved_parent = parent_dir.resolve()
    resolved_child = child_path.resolve()
    if resolved_parent not in resolved_child.parents and resolved_child != resolved_parent:
        raise PermissionError("Path traversal blocked.")
    return resolved_child
