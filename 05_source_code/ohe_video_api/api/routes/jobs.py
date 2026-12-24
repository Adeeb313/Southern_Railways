"""Job creation, status, and progress endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api.routes.upload import upload_service
from api.schemas.requests import CreateJobRequest
from api.schemas.responses import JobProgressResponse, JobResponse
from workers.video_worker import job_manager

router = APIRouter(prefix="/jobs", tags=["jobs"])


@router.post("", response_model=JobResponse)
def create_job(req: CreateJobRequest) -> JobResponse:
    try:
        umeta = upload_service.get_upload_meta(req.upload_id)
        job = job_manager.create_and_submit_job(
            upload_meta=umeta,
            model_mode=req.model_mode,
            start_frame=req.start_frame,
            end_frame=req.end_frame,
            stride=req.stride,
            runtime=req.runtime,
            model_variant=req.model_variant,
            resolution=req.resolution,
        )
        return JobResponse(
            job_id=job["job_id"],
            upload_id=job["upload_id"],
            status=job["status"],
            model_mode=job["model_mode"],
            created_at=job["created_at"],
            started_at=job["started_at"],
            completed_at=job["completed_at"],
            error=job["error"],
            runtime=job.get("runtime"),
            model_variant=job.get("model_variant"),
            resolution=job.get("resolution"),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/{job_id}", response_model=JobResponse)
def get_job_status(job_id: str) -> JobResponse:
    try:
        job = job_manager.get_job(job_id)
        return JobResponse(
            job_id=job["job_id"],
            upload_id=job["upload_id"],
            status=job["status"],
            model_mode=job["model_mode"],
            created_at=job["created_at"],
            started_at=job["started_at"],
            completed_at=job["completed_at"],
            error=job["error"],
            runtime=job.get("runtime"),
            model_variant=job.get("model_variant"),
            resolution=job.get("resolution"),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/{job_id}/progress", response_model=JobProgressResponse)
def get_job_progress(job_id: str) -> JobProgressResponse:
    try:
        job = job_manager.get_job(job_id)
        return JobProgressResponse(
            job_id=job["job_id"],
            status=job["status"],
            stage=job["stage"],
            progress_pct=job["progress_pct"],
            processed_frames=job["processed_frames"],
            total_frames=job["total_frames"],
            eta_seconds=job["eta_seconds"],
            error=job["error"],
            runtime=job.get("runtime"),
            model_variant=job.get("model_variant"),
            resolution=job.get("resolution"),
            processing_fps=job.get("processing_fps"),
            elapsed_seconds=job.get("elapsed_seconds"),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
