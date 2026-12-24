"""HTTP client connecting the existing Streamlit UI to the FastAPI video backend."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import requests

import config


def is_backend_healthy(timeout_s: float = 2.0) -> Optional[Dict[str, Any]]:
    try:
        r = requests.get(f"{config.API_BASE_URL}/health", timeout=timeout_s)
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


def upload_video_chunked(
    video_path: str,
    video_name: str,
    progress_cb: Optional[Callable[[int, str], None]] = None,
) -> Dict[str, Any]:
    path = Path(video_path)
    total_size = path.stat().st_size
    chunk_size = int(getattr(config, "API_CHUNK_SIZE_BYTES", 8 * 1024 * 1024))
    total_chunks = max(1, math.ceil(total_size / chunk_size))

    init_resp = requests.post(
        f"{config.API_BASE_URL}/uploads/init",
        json={"filename": video_name, "total_size_bytes": total_size, "total_chunks": total_chunks},
        timeout=30,
    )
    init_resp.raise_for_status()
    upload_id = init_resp.json()["upload_id"]

    with open(path, "rb") as fh:
        for idx in range(total_chunks):
            chunk = fh.read(chunk_size)
            resp = requests.put(
                f"{config.API_BASE_URL}/uploads/{upload_id}/chunks/{idx}",
                files={"file": (f"chunk_{idx}", chunk, "application/octet-stream")},
                timeout=120,
            )
            resp.raise_for_status()
            if progress_cb:
                pct = int(((idx + 1) / total_chunks) * 100)
                progress_cb(pct, f"Uploading chunk {idx + 1}/{total_chunks} to FastAPI")

    comp_resp = requests.post(
        f"{config.API_BASE_URL}/uploads/{upload_id}/complete",
        json={"expected_size_bytes": total_size},
        timeout=60,
    )
    comp_resp.raise_for_status()
    return comp_resp.json()


def create_job(
    upload_id: str,
    model_mode: str,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    stride: int = 1,
    runtime: Optional[str] = None,
    model_variant: Optional[str] = None,
    resolution: str = "480x640",
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "upload_id": upload_id,
        "model_mode": model_mode,
        "start_frame": start_frame,
        "end_frame": end_frame,
        "stride": stride,
        "resolution": resolution,
    }
    if runtime is not None:
        payload["runtime"] = runtime
    if model_variant is not None:
        payload["model_variant"] = model_variant
    r = requests.post(
        f"{config.API_BASE_URL}/jobs",
        json=payload,
        timeout=30,
    )
    r.raise_for_status()
    return r.json()


def get_job_progress(job_id: str) -> Dict[str, Any]:
    r = requests.get(f"{config.API_BASE_URL}/jobs/{job_id}/progress", timeout=15)
    r.raise_for_status()
    return r.json()


def get_job_results(job_id: str) -> Dict[str, Any]:
    r = requests.get(f"{config.API_BASE_URL}/jobs/{job_id}/results", timeout=30)
    r.raise_for_status()
    return r.json()


def download_artifact_to_dir(job_id: str, artifact_key: str, dest_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    with requests.get(f"{config.API_BASE_URL}/jobs/{job_id}/download/{artifact_key}", stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dest_path, "wb") as out_f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    out_f.write(chunk)
    return dest_path
