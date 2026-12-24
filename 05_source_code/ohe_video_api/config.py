"""Central configuration for the OHE Structural Video Processing FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ApiSettings:
    project_root: Path = PROJECT_ROOT
    api_title: str = "Southern Railway OHE-MRI Video Detection & Tracking API"
    api_version: str = "1.0.0"

    # Storage paths (isolated under 08_outputs/ohe_structural/video_api)
    storage_root: Path = field(default_factory=lambda: PROJECT_ROOT / "08_outputs" / "ohe_structural" / "video_api")
    uploads_tmp_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "08_outputs" / "ohe_structural" / "video_api" / "uploads_tmp")
    jobs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "08_outputs" / "ohe_structural" / "video_api" / "jobs")
    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "08_outputs" / "ohe_structural" / "video_api" / "outputs")

    # Large upload limits (2 GB)
    max_upload_bytes: int = 2 * 1024 * 1024 * 1024
    chunk_size_bytes: int = 8 * 1024 * 1024
    supported_extensions: Tuple[str, ...] = (
        ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg", ".ts"
    )

    # Model & config references (unchanged checkpoints)
    baseline_config: Path = field(default_factory=lambda: PROJECT_ROOT / "configs" / "ohe_structural_baseline.yaml")
    full_config: Path = field(default_factory=lambda: PROJECT_ROOT / "configs" / "ohe_structural_full.yaml")
    baseline_checkpoint: Path = field(default_factory=lambda: PROJECT_ROOT / "06_models" / "ohe_structural" / "baseline" / "best_checkpoint.pth")
    full_checkpoint: Path = field(default_factory=lambda: PROJECT_ROOT / "06_models" / "ohe_structural" / "full_multitask" / "best_checkpoint.pth")
    openvino_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "06_models" / "ohe_structural" / "openvino")
    openvino_manifest_path: Path = field(default_factory=lambda: PROJECT_ROOT / "06_models" / "ohe_structural" / "openvino" / "manifest.json")
    class_mapping_path: Path = field(default_factory=lambda: PROJECT_ROOT / "model_class_mapping.json")

    # Temporary pantograph_body suppression (configurable, does not alter checkpoints/datasets)
    suppress_pantograph_body: bool = True
    bridge_class_id: int = 1
    cantilever_class_id: int = 2
    pantograph_class_id: int = 16
    carbon_strip_class_id: int = 3
    contact_wire_class_id: int = 6
    insulator_class_id: int = 10
    mast_class_id: int = 11
    portal_gantry_class_id: int = 12

    # Exact evaluation pipeline contact-point thresholds
    cp_confidence_threshold: float = 0.30
    cp_min_dist_px: int = 10

    # Strict contact-point hard-lock, bridge-hold, and mast-hold parameters
    lock_max_jump_px: float = float(os.getenv("OHE_LOCK_MAX_JUMP_PX", "8.0"))
    lock_recovery_frames: int = int(os.getenv("OHE_LOCK_RECOVERY_FRAMES", "3"))
    lock_max_hold_frames: int = int(os.getenv("OHE_LOCK_MAX_HOLD_FRAMES", "15"))
    lock_candidate_consistency_px: float = 8.0
    bridge_enter_debounce_frames: int = 2
    bridge_exit_clear_frames: int = 6
    bridge_max_hold_frames: int = 45
    bridge_sky_region_frac: float = 0.30
    bridge_dark_threshold: int = 110
    bridge_min_dark_frac: float = 0.35
    bridge_seg_min_frac: float = 0.08
    mast_hold_frames: int = 4

    # Display-only confidence-adaptive One Euro filter (never modifies accepted_cp/stagger)
    display_filter_enabled: bool = os.getenv("OHE_DISPLAY_FILTER_ENABLED", "true").lower() == "true"
    display_filter_min_cutoff: float = float(os.getenv("OHE_DISPLAY_MIN_CUTOFF", "1.2"))
    display_filter_beta: float = float(os.getenv("OHE_DISPLAY_BETA", "0.08"))
    display_filter_d_cutoff: float = float(os.getenv("OHE_DISPLAY_D_CUTOFF", "1.0"))
    display_filter_conf_threshold: float = float(os.getenv("OHE_DISPLAY_CONF_THRESHOLD", "0.45"))
    display_filter_max_disp_px: float = float(os.getenv("OHE_DISPLAY_MAX_DISP_PX", "12.0"))

    # Carbon-strip geometry continuity safeguard (prevents single-edge clipping spikes)
    strip_continuity_max_width_diff_frac: float = float(os.getenv("OHE_STRIP_MAX_WIDTH_DIFF_FRAC", "0.20"))
    strip_continuity_anchor_tol_px: float = float(os.getenv("OHE_STRIP_ANCHOR_TOL_PX", "5.0"))
    strip_continuity_max_hold_frames: int = int(os.getenv("OHE_STRIP_MAX_HOLD_FRAMES", "5"))

    # Preserved stagger & relative-height calibration constants
    carbon_strip_length_mm: float = 1000.0
    calibration_min_mm_per_px: float = 0.5
    calibration_max_mm_per_px: float = 12.0
    calibration_scale_smoothing_alpha: float = 0.30
    stagger_center_deadband_mm: float = 3.0
    stagger_default_mast_side: str = "LEFT"
    stagger_normal_limit_mm: float = 200.0
    stagger_near_abnormal_limit_mm: float = 300.0
    stagger_half_range_mm: float = 500.0
    height_reference_mm: float = 5500.0
    height_reference_learn_frames: int = 10
    height_smoothing_alpha: float = 0.60

    # Legacy Kalman parameters (kept for ContactPointTracker backward compatibility)
    tracker_max_missed_frames: int = 5
    tracker_max_jump_px: float = 80.0
    tracker_process_noise: float = 1e-2
    tracker_measurement_noise: float = 1e-1

    # Hardware & video encoding
    cpu_threads: int = int(os.getenv("OHE_CPU_THREADS", "4"))
    openvino_device: str = os.getenv("OHE_OPENVINO_DEVICE", "CPU")
    openvino_num_streams: int = int(os.getenv("OHE_OPENVINO_STREAMS", "1"))
    openvino_performance_hint: str = os.getenv("OHE_OPENVINO_HINT", "LATENCY")
    default_resolution: str = "480x640"
    inference_batch_size: int = int(os.getenv("OHE_BATCH_SIZE", "1"))
    worker_concurrency: int = 1
    output_video_codec: str = "mp4v"
    job_retention_hours: int = 72

    def ensure_dirs(self) -> None:
        for d in (self.storage_root, self.uploads_tmp_dir, self.jobs_dir, self.outputs_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = ApiSettings()
settings.ensure_dirs()
