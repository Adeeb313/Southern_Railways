"""Results metadata and validated artifact download endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from api.schemas.responses import JobResultsResponse
from config import settings
from utils.validators import safe_resolve_child
from workers.video_worker import job_manager

router = APIRouter(prefix="/jobs", tags=["results"])

_ARTIFACT_MEDIA = {
    "video": ("video/mp4", "annotated_output.mp4"),
    "report": ("text/plain", "summary_report.txt"),
    "csv": ("text/csv", "detection_tracking.csv"),
    "metadata": ("application/json", "video_metadata.json"),
    "summary_json": ("application/json", "processing_summary.json"),
    "all": ("application/zip", "artifacts.zip"),
}


@router.get("/{job_id}/results", response_model=JobResultsResponse)
def get_job_results(job_id: str) -> JobResultsResponse:
    try:
        job = job_manager.get_job(job_id)
        if job["status"] != "COMPLETED" or not job.get("results"):
            raise HTTPException(status_code=409, detail=f"Job {job_id} is not completed (status={job['status']})")
        return JobResultsResponse(**job["results"])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/{job_id}/download/{artifact_key}")
def download_artifact(job_id: str, artifact_key: str) -> FileResponse:
    if artifact_key not in _ARTIFACT_MEDIA:
        raise HTTPException(status_code=400, detail=f"Invalid artifact key: {artifact_key}")
    try:
        job = job_manager.get_job(job_id)
        if job["status"] != "COMPLETED":
            raise HTTPException(status_code=409, detail=f"Job {job_id} is not completed")
        raw_path = (job.get("artifacts") or {}).get(artifact_key)
        if not raw_path:
            raise HTTPException(status_code=404, detail=f"Artifact '{artifact_key}' not found for job {job_id}")
        resolved = safe_resolve_child(settings.outputs_dir, Path(raw_path))
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail=f"Artifact file missing on disk: {artifact_key}")
        media_type, dl_name = _ARTIFACT_MEDIA[artifact_key]
        return FileResponse(path=str(resolved), media_type=media_type, filename=f"{job_id}_{dl_name}")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (ValueError, PermissionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
