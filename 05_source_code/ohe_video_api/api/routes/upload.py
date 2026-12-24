"""Chunked large-video upload endpoints (up to 2 GB)."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.schemas.requests import UploadCompleteRequest, UploadInitRequest
from api.schemas.responses import ChunkUploadResponse, UploadCompleteResponse, UploadInitResponse
from config import settings
from services.upload_service import UploadService
from utils.video_decoder import probe_and_validate_video

router = APIRouter(prefix="/uploads", tags=["uploads"])
upload_service = UploadService()


@router.post("/init", response_model=UploadInitResponse)
def init_upload(req: UploadInitRequest) -> UploadInitResponse:
    try:
        meta = upload_service.init_upload(req.filename, req.total_size_bytes, req.total_chunks)
        return UploadInitResponse(
            upload_id=meta["upload_id"],
            status=meta["status"],
            sanitized_filename=meta["sanitized_filename"],
            total_size_bytes=meta["total_size_bytes"],
            total_chunks=meta["total_chunks"],
            chunk_size_bytes=meta["chunk_size_bytes"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.put("/{upload_id}/chunks/{chunk_index}", response_model=ChunkUploadResponse)
async def upload_chunk(
    upload_id: str,
    chunk_index: int,
    file: UploadFile = File(...),
) -> ChunkUploadResponse:
    try:
        data = await file.read()
        res = upload_service.save_chunk(upload_id, chunk_index, data)
        return ChunkUploadResponse(**res)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post("/{upload_id}/complete", response_model=UploadCompleteResponse)
def complete_upload(upload_id: str, req: UploadCompleteRequest = UploadCompleteRequest()) -> UploadCompleteResponse:
    try:
        meta = upload_service.complete_upload(upload_id, req.expected_size_bytes)
        vmeta = probe_and_validate_video(Path(meta["assembled_path"]))
        return UploadCompleteResponse(
            upload_id=meta["upload_id"],
            status=meta["status"],
            filename=meta["sanitized_filename"],
            assembled_size_bytes=meta["assembled_size_bytes"],
            video_metadata=vmeta,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
