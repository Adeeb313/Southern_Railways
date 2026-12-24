"""Pydantic request schemas for the OHE Video Processing FastAPI backend."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class UploadInitRequest(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    total_size_bytes: int = Field(..., gt=0)
    total_chunks: int = Field(..., ge=1)


class UploadCompleteRequest(BaseModel):
    expected_size_bytes: Optional[int] = Field(default=None, gt=0)


class CreateJobRequest(BaseModel):
    upload_id: str = Field(..., min_length=8, max_length=64)
    model_mode: Literal["baseline", "full_multitask", "both"] = "full_multitask"
    start_frame: int = Field(default=0, ge=0)
    end_frame: Optional[int] = Field(default=None, ge=0)
    stride: int = Field(default=1, ge=1)
    runtime: Optional[Literal["openvino", "pytorch"]] = None
    model_variant: Optional[
        Literal["baseline_head_ac", "full_multitask_head_ac", "full_multitask_all_heads"]
    ] = None
    resolution: Literal["480x640", "384x512"] = "480x640"
