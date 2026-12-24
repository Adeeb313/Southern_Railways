"""
utils/file_handler.py
======================
Safe handling of user-uploaded files: never trust the original filename,
validate type and size before touching disk, write under a unique session
directory, and provide cleanup helpers.
"""

from __future__ import annotations

import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass
from typing import Optional

import config
from utils.logging_utils import get_logger

log = get_logger("file_handler")


@dataclass
class UploadValidationResult:
    ok: bool
    reason: str = ""
    extension: str = ""


def _safe_extension(filename: str) -> str:
    """Extract a lowercase extension with no path traversal / no dots games."""
    base = os.path.basename(filename or "")
    ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
    # keep only alphanumerics -- defends against something like "mp4/../../x"
    return re.sub(r"[^a-z0-9]", "", ext)


def validate_upload(filename: str, size_bytes: int) -> UploadValidationResult:
    ext = _safe_extension(filename)
    if not ext:
        return UploadValidationResult(False, "The file has no recognisable extension.")
    if ext not in config.SUPPORTED_VIDEO_FORMATS:
        supported = ", ".join(s.upper() for s in config.SUPPORTED_VIDEO_FORMATS)
        return UploadValidationResult(
            False, f"Unsupported format '.{ext}'. Supported: {supported}.", ext)
    max_bytes = config.MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if size_bytes <= 0:
        return UploadValidationResult(False, "The uploaded file is empty.", ext)
    if size_bytes > max_bytes:
        return UploadValidationResult(
            False,
            f"File is {size_bytes / (1024*1024):.1f} MB, which exceeds the "
            f"1 GB ({config.MAX_UPLOAD_SIZE_MB} MB) limit.",
            ext,
        )
    return UploadValidationResult(True, "", ext)


def new_session_id() -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    return f"{config.SESSION_ID_PREFIX}-{stamp}-{uuid.uuid4().hex[:8]}"


def session_paths(session_id: str) -> dict:
    upload_dir = os.path.join(config.UPLOAD_DIR, session_id)
    output_dir = os.path.join(config.OUTPUT_DIR, session_id)
    os.makedirs(upload_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    return {"upload_dir": upload_dir, "output_dir": output_dir}


def save_uploaded_file(uploaded_file, session_id: str) -> str:
    """
    uploaded_file: a Streamlit UploadedFile (has .name and .getbuffer()).
    Returns the saved path. The ORIGINAL filename is never used to build a
    path -- only its validated extension is kept.
    """
    ext = _safe_extension(uploaded_file.name)
    paths = session_paths(session_id)
    dest = os.path.join(paths["upload_dir"], f"source.{ext}")
    with open(dest, "wb") as fh:
        fh.write(uploaded_file.getbuffer())
    log.info("Saved upload for session %s -> %s (%d bytes)",
             session_id, dest, os.path.getsize(dest))
    return dest


def human_size(num_bytes: Optional[float]) -> str:
    if num_bytes is None:
        return "--"
    n = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024.0:
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} {unit}"
        n /= 1024.0
    return f"{n:.1f} PB"


def cleanup_temporary_source(session_id: str) -> None:
    """Remove the uploaded temporary source video for a session to save disk space."""
    upload_dir = os.path.join(config.UPLOAD_DIR, session_id)
    try:
        if os.path.isdir(upload_dir):
            shutil.rmtree(upload_dir)
            log.info("Cleaned up temporary upload source for session %s", session_id)
    except OSError:
        log.exception("Failed to clean up temporary upload source for session %s", session_id)


def save_session_metadata(session_id: str, metadata: dict) -> str:
    """Save session summary metadata to a json file in the session output directory."""
    paths = session_paths(session_id)
    meta_path = os.path.join(paths["output_dir"], "session_metadata.json")
    try:
        import json
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, default=str)
        log.info("Saved session metadata for %s -> %s", session_id, meta_path)
    except Exception:
        log.exception("Failed to save session metadata for %s", session_id)
    return meta_path


def cleanup_session(session_id: str) -> None:
    """Remove all uploaded and generated files for one session."""
    for root in (config.UPLOAD_DIR, config.OUTPUT_DIR):
        session_dir = os.path.join(root, session_id)
        try:
            if os.path.isdir(session_dir):
                shutil.rmtree(session_dir)
        except OSError:
            log.exception("Failed to clean up session directory %s", session_dir)
