"""Pydantic response schemas for the OHE Video Processing FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    api_version: str
    cpu_threads: int
    suppress_pantograph_body: bool
    baseline_checkpoint_exists: bool
    full_checkpoint_exists: bool
    default_runtime: str = "pytorch"
    openvino_verified: bool = False
    openvino_error: Optional[str] = None
    startup_rss_mb: Optional[float] = None
    model_loaded_rss_mb: Optional[float] = None


class UploadInitResponse(BaseModel):
    upload_id: str
    status: str
    sanitized_filename: str
    total_size_bytes: int
    total_chunks: int
    chunk_size_bytes: int


class ChunkUploadResponse(BaseModel):
    upload_id: str
    chunk_index: int
    received_bytes: int
    uploaded_chunks: int
    total_chunks: int
    status: str


class UploadCompleteResponse(BaseModel):
    upload_id: str
    status: str
    filename: str
    assembled_size_bytes: int
    video_metadata: Dict[str, Any]


class JobResponse(BaseModel):
    job_id: str
    upload_id: str
    status: str
    model_mode: str
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error: Optional[str] = None
    runtime: Optional[str] = None
    model_variant: Optional[str] = None
    resolution: Optional[str] = None


class JobProgressResponse(BaseModel):
    job_id: str
    status: str
    stage: str
    progress_pct: float
    processed_frames: int
    total_frames: Optional[int] = None
    eta_seconds: Optional[float] = None
    error: Optional[str] = None
    runtime: Optional[str] = None
    model_variant: Optional[str] = None
    resolution: Optional[str] = None
    processing_fps: Optional[float] = None
    elapsed_seconds: Optional[float] = None


class JobResultsResponse(BaseModel):
    job_id: str
    status: str
    model_mode: str
    video_metadata: Dict[str, Any]
    processing_metadata: Dict[str, Any]
    detection_summary: Dict[str, Any]
    tracking_summary: Dict[str, Any]
    available_downloads: List[str]
    frame_preview_rows: List[Dict[str, Any]]
    runtime: Optional[str] = None
    model_variant: Optional[str] = None
    resolution: Optional[str] = None
