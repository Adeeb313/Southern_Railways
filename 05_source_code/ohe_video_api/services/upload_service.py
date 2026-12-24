"""Persistent chunked upload service supporting videos up to 2 GB."""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from config import settings
from utils.validators import safe_resolve_child, sanitize_filename, validate_identifier, validate_upload_params


class UploadService:
    def __init__(self, tmp_dir: Path = settings.uploads_tmp_dir) -> None:
        self.tmp_dir = tmp_dir
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

    def _session_dir(self, upload_id: str) -> Path:
        validate_identifier(upload_id, "upload_id")
        return safe_resolve_child(self.tmp_dir, self.tmp_dir / upload_id)

    def _meta_path(self, upload_id: str) -> Path:
        return self._session_dir(upload_id) / "upload_meta.json"

    def _load_meta(self, upload_id: str) -> Dict[str, Any]:
        mp = self._meta_path(upload_id)
        if not mp.is_file():
            raise FileNotFoundError(f"Upload session not found: {upload_id}")
        return json.loads(mp.read_text(encoding="utf-8"))

    def _save_meta(self, upload_id: str, meta: Dict[str, Any]) -> None:
        mp = self._meta_path(upload_id)
        mp.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    def init_upload(self, filename: str, total_size_bytes: int, total_chunks: int) -> Dict[str, Any]:
        ok, err = validate_upload_params(filename, total_size_bytes)
        if not ok:
            raise ValueError(err)

        upload_id = f"upl_{uuid.uuid4().hex[:16]}"
        sdir = self._session_dir(upload_id)
        chunks_dir = sdir / "chunks"
        chunks_dir.mkdir(parents=True, exist_ok=True)

        safe_name = sanitize_filename(filename)
        meta = {
            "upload_id": upload_id,
            "original_filename": Path(filename).name,
            "sanitized_filename": safe_name,
            "total_size_bytes": total_size_bytes,
            "total_chunks": total_chunks,
            "chunk_size_bytes": settings.chunk_size_bytes,
            "uploaded_chunks": [],
            "status": "UPLOADING",
            "assembled_path": None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._save_meta(upload_id, meta)
        return meta

    def save_chunk(self, upload_id: str, chunk_index: int, data: bytes) -> Dict[str, Any]:
        meta = self._load_meta(upload_id)
        if chunk_index < 0 or chunk_index >= meta["total_chunks"]:
            raise ValueError(f"Invalid chunk_index {chunk_index}; expected 0..{meta['total_chunks'] - 1}")
        if not data:
            raise ValueError("Empty chunk payload.")

        sdir = self._session_dir(upload_id)
        chunk_path = sdir / "chunks" / f"chunk_{chunk_index:06d}.part"
        chunk_path.write_bytes(data)

        uploaded = set(meta.get("uploaded_chunks", []))
        uploaded.add(chunk_index)
        meta["uploaded_chunks"] = sorted(uploaded)
        self._save_meta(upload_id, meta)

        return {
            "upload_id": upload_id,
            "chunk_index": chunk_index,
            "received_bytes": len(data),
            "uploaded_chunks": len(meta["uploaded_chunks"]),
            "total_chunks": meta["total_chunks"],
            "status": meta["status"],
        }

    def complete_upload(self, upload_id: str, expected_size_bytes: int | None = None) -> Dict[str, Any]:
        meta = self._load_meta(upload_id)
        if meta.get("status") == "UPLOADED" and meta.get("assembled_path") and Path(meta["assembled_path"]).is_file():
            # Idempotent duplicate complete handling
            return meta

        expected_total = expected_size_bytes or meta["total_size_bytes"]
        missing = [i for i in range(meta["total_chunks"]) if i not in set(meta["uploaded_chunks"])]
        if missing:
            raise ValueError(f"Incomplete upload: missing chunks {missing[:10]}")

        sdir = self._session_dir(upload_id)
        assembled_path = sdir / meta["sanitized_filename"]
        with open(assembled_path, "wb") as out_f:
            for i in range(meta["total_chunks"]):
                cpath = sdir / "chunks" / f"chunk_{i:06d}.part"
                with open(cpath, "rb") as cf:
                    shutil.copyfileobj(cf, out_f, length=1024 * 1024)

        actual_size = assembled_path.stat().st_size
        if actual_size != expected_total:
            assembled_path.unlink(missing_ok=True)
            raise ValueError(f"Assembled size {actual_size} != expected {expected_total} bytes")

        shutil.rmtree(sdir / "chunks", ignore_errors=True)
        meta["status"] = "UPLOADED"
        meta["assembled_path"] = str(assembled_path)
        meta["assembled_size_bytes"] = actual_size
        self._save_meta(upload_id, meta)
        return meta

    def get_upload_meta(self, upload_id: str) -> Dict[str, Any]:
        return self._load_meta(upload_id)
