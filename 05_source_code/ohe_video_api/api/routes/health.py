"""Health check endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from api.schemas.responses import HealthResponse
from config import settings
from models.model_loader import model_registry

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    return HealthResponse(
        status="ok",
        api_version=settings.api_version,
        cpu_threads=settings.cpu_threads,
        suppress_pantograph_body=settings.suppress_pantograph_body,
        baseline_checkpoint_exists=settings.baseline_checkpoint.is_file(),
        full_checkpoint_exists=settings.full_checkpoint.is_file(),
        default_runtime=model_registry.default_runtime,
        openvino_verified=model_registry.openvino_verified,
        openvino_error=model_registry.openvino_error,
        startup_rss_mb=model_registry.startup_rss.get("rss_mb"),
        model_loaded_rss_mb=model_registry.model_loaded_rss.get("rss_mb"),
    )
