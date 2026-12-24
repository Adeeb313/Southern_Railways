"""Persistent single-worker background job manager for OHE video processing."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
import uuid

logger = logging.getLogger("ohe_video_api.worker")
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import settings
from models.model_loader import RESOLUTION_SPECS, model_registry
from services.display_filter import CarbonStripDisplayFilter, ConfidenceAdaptiveOneEuroFilter
from services.inference_service import resolve_variant, run_batch_model_frames
from services.report_service import generate_job_reports
from services.tracking_service import StrictContactPointLockTracker
from services.visualization_service import draw_tracking_and_cp, render_side_by_side, verify_output_video
from utils.memory import get_process_rss_mb
from utils.validators import safe_resolve_child, validate_identifier
from utils.video_decoder import probe_and_validate_video, stream_video_frames


class VideoJobManager:
    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=settings.worker_concurrency)
        self._state_lock = threading.RLock()
        self._job_cache: Dict[str, Dict[str, Any]] = {}
        self.jobs_dir = settings.jobs_dir
        self.outputs_dir = settings.outputs_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def _job_file(self, job_id: str) -> Path:
        validate_identifier(job_id, "job_id")
        return safe_resolve_child(self.jobs_dir, self.jobs_dir / f"{job_id}.json")

    def _save_job(self, job: Dict[str, Any]) -> None:
        with self._state_lock:
            target = self._job_file(job["job_id"])
            tmp = target.with_suffix(".json.tmp")
            payload = json.dumps(job, indent=2)
            tmp.write_text(payload, encoding="utf-8")
            os.replace(str(tmp), str(target))
            self._job_cache[job["job_id"]] = json.loads(payload)

    def get_job(self, job_id: str) -> Dict[str, Any]:
        validate_identifier(job_id, "job_id")
        with self._state_lock:
            if job_id in self._job_cache:
                return dict(self._job_cache[job_id])
            jf = self._job_file(job_id)
            if not jf.is_file():
                raise FileNotFoundError(f"Job not found: {job_id}")
            data = json.loads(jf.read_text(encoding="utf-8"))
            self._job_cache[job_id] = data
            return dict(data)

    def create_and_submit_job(
        self,
        upload_meta: Dict[str, Any],
        model_mode: str,
        start_frame: int = 0,
        end_frame: Optional[int] = None,
        stride: int = 1,
        runtime: Optional[str] = None,
        model_variant: Optional[str] = None,
        resolution: str = "480x640",
    ) -> Dict[str, Any]:
        if upload_meta.get("status") != "UPLOADED" or not upload_meta.get("assembled_path"):
            raise ValueError("Upload is not completed yet.")
        if resolution not in RESOLUTION_SPECS:
            raise ValueError(f"Unsupported resolution '{resolution}'. Allowed: {list(RESOLUTION_SPECS)}")
        selected_runtime = runtime or model_registry.default_runtime
        if selected_runtime not in ("openvino", "pytorch"):
            raise ValueError(f"Unsupported runtime '{selected_runtime}'. Must be 'openvino' or 'pytorch'.")

        if model_mode == "baseline":
            resolved_variant = "baseline_head_ac"
        else:
            resolved_variant = resolve_variant("full_multitask", model_variant)

        video_path = Path(upload_meta["assembled_path"])
        job_id = f"job_{uuid.uuid4().hex[:16]}"
        out_dir = self.outputs_dir / job_id
        out_dir.mkdir(parents=True, exist_ok=True)

        job = {
            "job_id": job_id,
            "upload_id": upload_meta["upload_id"],
            "video_path": str(video_path),
            "upload_timestamp": upload_meta.get("created_at"),
            "model_mode": model_mode,
            "runtime": selected_runtime,
            "model_variant": resolved_variant,
            "resolution": resolution,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "stride": stride,
            "status": "QUEUED",
            "stage": "Queued for worker",
            "progress_pct": 0.0,
            "processed_frames": 0,
            "total_frames": None,
            "eta_seconds": None,
            "processing_fps": 0.0,
            "elapsed_seconds": 0.0,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "started_at": None,
            "completed_at": None,
            "output_dir": str(out_dir),
            "artifacts": {},
            "results": None,
            "error": None,
        }
        self._save_job(job)
        self._executor.submit(self._run_job, job_id)
        return job

    def _run_job(self, job_id: str) -> None:
        job = self.get_job(job_id)
        t_job_start = time.perf_counter()
        job["started_at"] = datetime.now(timezone.utc).isoformat()
        job["status"] = "VALIDATING"
        job["stage"] = "Validating video container and codec"
        self._save_job(job)

        writer = None
        try:
            video_path = Path(job["video_path"])
            vmeta = probe_and_validate_video(video_path)
            vmeta["upload_timestamp"] = job.get("upload_timestamp")

            total_video_frames = vmeta["total_frames"]
            start_f = int(job["start_frame"])
            end_f = job["end_frame"]
            stride = int(job["stride"])
            if total_video_frames is not None:
                eff_end = min(end_f, total_video_frames - 1) if end_f is not None else (total_video_frames - 1)
                expected_frames = max(1, ((eff_end - start_f) // stride) + 1) if eff_end >= start_f else 0
            else:
                expected_frames = None

            job["total_frames"] = expected_frames
            job["status"] = "PROCESSING"
            job["stage"] = "Running OHE structural detection & contact-point tracking"
            self._save_job(job)

            out_dir = Path(job["output_dir"])
            out_video_path = out_dir / "annotated_output.mp4"
            out_fps = float(vmeta["fps"]) / stride if stride > 1 else float(vmeta["fps"])
            fourcc = cv2.VideoWriter_fourcc(*settings.output_video_codec)

            mode = job["model_mode"]
            run_base = mode in ("baseline", "both")
            run_full = mode in ("full_multitask", "both")

            out_w = vmeta["width"] * 2 if mode == "both" else vmeta["width"]
            out_h = vmeta["height"] + 26 if mode == "both" else vmeta["height"]
            writer = cv2.VideoWriter(str(out_video_path), fourcc, out_fps, (out_w, out_h))

            base_tracker = StrictContactPointLockTracker(
                max_jump_px=settings.lock_max_jump_px,
                recovery_frames=settings.lock_recovery_frames,
                max_hold_frames=settings.lock_max_hold_frames,
                bridge_max_hold_frames=settings.bridge_max_hold_frames,
                candidate_consistency_px=settings.lock_candidate_consistency_px,
                mast_side=settings.stagger_default_mast_side,
            ) if run_base else None
            full_tracker = StrictContactPointLockTracker(
                max_jump_px=settings.lock_max_jump_px,
                recovery_frames=settings.lock_recovery_frames,
                max_hold_frames=settings.lock_max_hold_frames,
                bridge_max_hold_frames=settings.bridge_max_hold_frames,
                candidate_consistency_px=settings.lock_candidate_consistency_px,
                mast_side=settings.stagger_default_mast_side,
            ) if run_full else None
            base_disp_filter = ConfidenceAdaptiveOneEuroFilter(
                enabled=settings.display_filter_enabled,
                min_cutoff=settings.display_filter_min_cutoff,
                beta=settings.display_filter_beta,
                d_cutoff=settings.display_filter_d_cutoff,
                conf_threshold=settings.display_filter_conf_threshold,
                max_disp_px=settings.display_filter_max_disp_px,
            ) if run_base else None
            full_disp_filter = ConfidenceAdaptiveOneEuroFilter(
                enabled=settings.display_filter_enabled,
                min_cutoff=settings.display_filter_min_cutoff,
                beta=settings.display_filter_beta,
                d_cutoff=settings.display_filter_d_cutoff,
                conf_threshold=settings.display_filter_conf_threshold,
                max_disp_px=settings.display_filter_max_disp_px,
            ) if run_full else None
            base_strip_disp_filter = CarbonStripDisplayFilter(
                enabled=settings.display_filter_enabled,
                min_cutoff=settings.display_filter_min_cutoff,
                beta=settings.display_filter_beta,
                d_cutoff=settings.display_filter_d_cutoff,
                conf_threshold=settings.display_filter_conf_threshold,
                max_center_disp_px=settings.display_filter_max_disp_px,
            ) if run_base else None
            full_strip_disp_filter = CarbonStripDisplayFilter(
                enabled=settings.display_filter_enabled,
                min_cutoff=settings.display_filter_min_cutoff,
                beta=settings.display_filter_beta,
                d_cutoff=settings.display_filter_d_cutoff,
                conf_threshold=settings.display_filter_conf_threshold,
                max_center_disp_px=settings.display_filter_max_disp_px,
            ) if run_full else None

            import torch

            frame_rows: List[Dict[str, Any]] = []
            inf_times: List[float] = []
            diagnostic_counts: Dict[str, int] = {}
            t_proc_start = time.perf_counter()
            selected_runtime = job.get("runtime") or model_registry.default_runtime
            selected_variant = job.get("model_variant") or "full_multitask_head_ac"
            resolution = job.get("resolution") or settings.default_resolution
            target_hw, batch_size, _ = RESOLUTION_SPECS[resolution]
            peak_inf_rss_mb = get_process_rss_mb().get("peak_rss_mb", 0.0)
            batch_buf = []
            count = 0

            def _flush_batch(items) -> None:
                nonlocal count, peak_inf_rss_mb
                if not items:
                    return
                tensors = torch.cat([it[3] for it in items], dim=0)
                tfms = [it[4] for it in items]
                b_dets = (
                    run_batch_model_frames(
                        "baseline",
                        tensors,
                        tfms,
                        runtime=selected_runtime,
                        model_variant="baseline_head_ac",
                        resolution=resolution,
                    )
                    if run_base
                    else None
                )
                f_dets = (
                    run_batch_model_frames(
                        "full_multitask",
                        tensors,
                        tfms,
                        runtime=selected_runtime,
                        model_variant=selected_variant,
                        resolution=resolution,
                    )
                    if run_full
                    else None
                )
                rss_now = get_process_rss_mb().get("peak_rss_mb", 0.0)
                if rss_now > peak_inf_rss_mb:
                    peak_inf_rss_mb = rss_now

                for idx_in_b, (frame_idx, ts, bgr_frame, _, _) in enumerate(items):
                    count += 1
                    row: Dict[str, Any] = {"frame_idx": frame_idx, "timestamp_s": ts}
                    base_vis = full_vis = None

                    if run_base and base_tracker is not None and b_dets is not None:
                        b_det = b_dets[idx_in_b]
                        b_trk = base_tracker.update(
                            b_det["detected"],
                            b_det["raw_x"],
                            b_det["raw_y"],
                            b_det["confidence"],
                            strip_geom=b_det.get("carbon_strip_geometry"),
                            bgr_frame=bgr_frame,
                            bridge_seg_frac=b_det.get("bridge_seg_frac", 0.0),
                            mast_detected=b_det.get("mast_detected", False),
                            mast_side=b_det.get("mast_side"),
                            contact_wire_near_cp=b_det.get("contact_wire_near_cp", True),
                            wire_candidate_count=b_det.get("wire_candidate_count", 1),
                            selected_wire_id=b_det.get("selected_wire_id"),
                            phase1_det=b_det,
                        )
                        b_dx, b_dy = base_disp_filter.update(
                            b_trk["tracked_x"], b_trk["tracked_y"],
                            b_det["confidence"], ts,
                            b_trk.get("measurement_status") or b_trk.get("tracking_status") or "UNAVAILABLE",
                        )
                        b_trk["display_x"], b_trk["display_y"] = b_dx, b_dy
                        if base_strip_disp_filter is not None:
                            b_trk["display_ruler_geometry"] = base_strip_disp_filter.update(
                                b_trk.get("last_accepted_carbon_strip"),
                                b_det["confidence"],
                                ts,
                                b_trk.get("measurement_status") or b_trk.get("tracking_status") or "UNAVAILABLE",
                                detection_source=b_trk.get("detection_source"),
                                track_id=b_trk.get("track_id"),
                            )
                        inf_times.append(b_det["inference_time_ms"])
                        row.update({
                            "baseline_display_x": b_dx,
                            "baseline_display_y": b_dy,
                            "baseline_detected": b_det["detected"],
                            "baseline_cp_source": b_det.get("cp_source"),
                            "baseline_head_c_x": b_det.get("head_c_x"),
                            "baseline_head_c_y": b_det.get("head_c_y"),
                            "baseline_head_c_conf": b_det.get("head_c_conf"),
                            "baseline_raw_x": b_det["raw_x"],
                            "baseline_raw_y": b_det["raw_y"],
                            "baseline_confidence": b_det["confidence"],
                            "baseline_has_carbon_strip": b_det["has_carbon_strip"],
                            "baseline_carbon_strip_px": b_det.get("carbon_strip_px"),
                            "baseline_contact_wire_px": b_det.get("contact_wire_px"),
                            "baseline_scene": b_trk.get("scene_classification"),
                            "baseline_detected_mast_side": b_det.get("mast_side"),
                            "baseline_track_id": b_trk["track_id"],
                            "baseline_tracked_x": b_trk["tracked_x"],
                            "baseline_tracked_y": b_trk["tracked_y"],
                            "baseline_tracking_status": b_trk["tracking_status"],
                            "baseline_measurement_status": b_trk["measurement_status"],
                            "baseline_contact_point_locked": b_trk["contact_point_locked"],
                            "baseline_bridge_hold_active": b_trk["bridge_hold_active"],
                            "baseline_mast_stability_active": b_trk["mast_stability_active"],
                            "baseline_displacement_px": b_trk["displacement_px"],
                            "baseline_pending_candidate_count": b_trk["pending_candidate_count"],
                            "baseline_stagger_mm": b_trk["stagger_mm"],
                            "baseline_stagger_zone": b_trk["stagger_zone"],
                            "baseline_height_mm": b_trk["height_mm"],
                            "baseline_height_relative_change_mm": b_trk["height_relative_change_mm"],
                            "baseline_missed_frames": b_trk["missed_frames"],
                            "baseline_track_reset": b_trk["track_reset"],
                            "baseline_inference_ms": b_det["inference_time_ms"],
                        })
                        base_vis = draw_tracking_and_cp(bgr_frame, b_det, b_trk, (0, 0, 255), "BASELINE", frame_idx, ts)

                    if run_full and full_tracker is not None and f_dets is not None:
                        f_det = f_dets[idx_in_b]
                        f_trk = full_tracker.update(
                            f_det["detected"],
                            f_det["raw_x"],
                            f_det["raw_y"],
                            f_det["confidence"],
                            strip_geom=f_det.get("carbon_strip_geometry"),
                            bgr_frame=bgr_frame,
                            bridge_seg_frac=f_det.get("bridge_seg_frac", 0.0),
                            mast_detected=f_det.get("mast_detected", False),
                            mast_side=f_det.get("mast_side"),
                            contact_wire_near_cp=f_det.get("contact_wire_near_cp", True),
                            wire_candidate_count=f_det.get("wire_candidate_count", 1),
                            selected_wire_id=f_det.get("selected_wire_id"),
                            strip_candidate=f_det.get("carbon_strip_candidate"),
                            mast_mask_orig=f_det.get("mast_mask_orig"),
                            bridge_mask_orig=f_det.get("bridge_mask_orig"),
                            cp_source=f_det.get("cp_source"),
                            cp_candidate=f_det.get("contact_point_candidate"),
                            phase1_det=f_det,
                        )
                        f_dx, f_dy = full_disp_filter.update(
                            f_trk["tracked_x"], f_trk["tracked_y"],
                            f_det["confidence"], ts,
                            f_trk.get("measurement_status") or f_trk.get("tracking_status") or "UNAVAILABLE",
                        )
                        f_trk["display_x"], f_trk["display_y"] = f_dx, f_dy
                        f_disp_ruler = (
                            full_strip_disp_filter.update(
                                f_trk.get("last_accepted_carbon_strip"),
                                f_det["confidence"],
                                ts,
                                f_trk.get("measurement_status") or f_trk.get("tracking_status") or "UNAVAILABLE",
                                detection_source=f_trk.get("detection_source"),
                                track_id=f_trk.get("track_id"),
                            )
                            if full_strip_disp_filter is not None
                            else None
                        )
                        f_trk["display_ruler_geometry"] = f_disp_ruler
                        inf_times.append(f_det["inference_time_ms"])
                        f_diag_code = (
                            f_det.get("diagnostic_code")
                            if f_det.get("diagnostic_code") != "MODEL_INFERENCE_OK"
                            else f_trk.get("diagnostic_code", "MODEL_INFERENCE_OK")
                        )
                        diagnostic_counts[f_diag_code] = diagnostic_counts.get(f_diag_code, 0) + 1
                        f_strip_geom = f_det.get("carbon_strip_geometry") or {}
                        row.update({
                            "full_multitask_display_strip_width_px": f_disp_ruler.get("width_px") if f_disp_ruler else None,
                            "full_multitask_display_strip_cx": f_disp_ruler.get("center_x") if f_disp_ruler else None,
                            "full_multitask_display_strip_top_y": f_disp_ruler.get("top_y") if f_disp_ruler else None,
                            "full_multitask_carbon_strip_state": f_trk.get("carbon_strip_state"),
                            "full_multitask_detection_source": f_trk.get("detection_source"),
                            "full_multitask_contact_point_state": f_trk.get("contact_point_state"),
                            "full_multitask_contact_point_source": f_trk.get("contact_point_source"),
                            "full_multitask_ruler_region_id": f_trk.get("ruler_region_id"),
                            "full_multitask_obstacle_type": f_trk.get("obstacle_type"),
                            "full_multitask_obstacle_near_strip": f_trk.get("obstacle_near_strip"),
                            "full_multitask_diagnostic_code": f_diag_code,
                            "full_multitask_strip_validation_status": f_det.get("strip_validation_status"),
                            "full_multitask_strip_rejection_reason": f_trk.get("strip_rejection_reason") or f_det.get("strip_rejection_reason"),
                            "full_multitask_strip_geometry_status": f_trk.get("strip_geometry_status"),
                            "full_multitask_extracted_strip_width_px": f_strip_geom.get("width_px"),
                            "full_multitask_display_x": f_dx,
                            "full_multitask_display_y": f_dy,
                            "full_multitask_detected": f_det["detected"],
                            "full_multitask_cp_source": f_det.get("cp_source"),
                            "full_multitask_head_c_x": f_det.get("head_c_x"),
                            "full_multitask_head_c_y": f_det.get("head_c_y"),
                            "full_multitask_head_c_conf": f_det.get("head_c_conf"),
                            "full_multitask_raw_x": f_det["raw_x"],
                            "full_multitask_raw_y": f_det["raw_y"],
                            "full_multitask_confidence": f_det["confidence"],
                            "full_multitask_has_carbon_strip": f_det["has_carbon_strip"],
                            "full_multitask_carbon_strip_px": f_det.get("carbon_strip_px"),
                            "full_multitask_contact_wire_px": f_det.get("contact_wire_px"),
                            "full_multitask_scene": f_trk.get("scene_classification"),
                            "full_multitask_detected_mast_side": f_det.get("mast_side"),
                            "full_multitask_track_id": f_trk["track_id"],
                            "full_multitask_tracked_x": f_trk["tracked_x"],
                            "full_multitask_tracked_y": f_trk["tracked_y"],
                            "full_multitask_tracking_status": f_trk["tracking_status"],
                            "full_multitask_measurement_status": f_trk["measurement_status"],
                            "full_multitask_contact_point_locked": f_trk["contact_point_locked"],
                            "full_multitask_bridge_hold_active": f_trk["bridge_hold_active"],
                            "full_multitask_mast_stability_active": f_trk["mast_stability_active"],
                            "full_multitask_displacement_px": f_trk["displacement_px"],
                            "full_multitask_pending_candidate_count": f_trk["pending_candidate_count"],
                            "full_multitask_stagger_mm": f_trk["stagger_mm"],
                            "full_multitask_stagger_zone": f_trk["stagger_zone"],
                            "full_multitask_height_mm": f_trk["height_mm"],
                            "full_multitask_height_relative_change_mm": f_trk["height_relative_change_mm"],
                            "full_multitask_missed_frames": f_trk["missed_frames"],
                            "full_multitask_track_reset": f_trk["track_reset"],
                            "full_multitask_inference_ms": f_det["inference_time_ms"],
                            "full_multitask_predicted_classes": "|".join(str(c) for c in f_det.get("internal_active_class_ids", [])),
                            "full_multitask_scene": "BRIDGE" if f_trk["bridge_hold_active"] else ("MAST" if f_trk["mast_stability_active"] else "NORMAL"),
                        })
                        full_vis = draw_tracking_and_cp(bgr_frame, f_det, f_trk, (0, 255, 0), "FULL MULTI-TASK", frame_idx, ts)

                    if mode == "both":
                        cp_diff = None
                        if row.get("baseline_tracked_x") is not None and row.get("full_multitask_tracked_x") is not None:
                            cp_diff = round(
                                math.hypot(row["baseline_tracked_x"] - row["full_multitask_tracked_x"],
                                           row["baseline_tracked_y"] - row["full_multitask_tracked_y"]),
                                2,
                            )
                        row["cp_difference_px"] = cp_diff
                        out_frame = render_side_by_side(base_vis, full_vis, frame_idx, ts, cp_diff)
                    elif mode == "baseline":
                        out_frame = base_vis
                    else:
                        out_frame = full_vis

                    writer.write(out_frame)
                    frame_rows.append(row)

                elapsed = time.perf_counter() - t_proc_start
                eta = None
                pct = 0.0
                if expected_frames and expected_frames > 0:
                    pct = min(92.0, round((count / expected_frames) * 92.0, 1))
                    if count >= 3:
                        eta = round((elapsed / count) * max(0, expected_frames - count), 1)
                job["processed_frames"] = count
                job["progress_pct"] = pct
                job["eta_seconds"] = eta
                job["elapsed_seconds"] = round(elapsed, 2)
                job["processing_fps"] = round(count / elapsed, 2) if elapsed > 0 and count > 0 else 0.0
                self._save_job(job)

            for item in stream_video_frames(
                video_path,
                start_frame=start_f,
                end_frame=end_f,
                stride=stride,
                target_size=target_hw,
            ):
                batch_buf.append(item)
                if len(batch_buf) >= batch_size:
                    _flush_batch(batch_buf)
                    batch_buf.clear()
            if batch_buf:
                _flush_batch(batch_buf)
                batch_buf.clear()

            writer.release()
            writer = None

            job["status"] = "GENERATING_OUTPUT"
            job["stage"] = "Verifying video and generating CSV/JSON/ZIP reports"
            job["progress_pct"] = 95.0
            self._save_job(job)

            verify_output_video(out_video_path, len(frame_rows))

            total_time_s = round(time.perf_counter() - t_job_start, 2)
            proc_elapsed_s = round(time.perf_counter() - t_proc_start, 2)
            actual_fps = round(len(frame_rows) / proc_elapsed_s, 2) if proc_elapsed_s > 0 and frame_rows else 0.0
            mem_end = get_process_rss_mb()
            proc_meta = {
                "job_id": job_id,
                "processing_start_time": job["started_at"],
                "processing_completion_time": datetime.now(timezone.utc).isoformat(),
                "selected_model": mode,
                "runtime": selected_runtime,
                "model_variant": selected_variant,
                "resolution": resolution,
                "batch_size": batch_size,
                "checkpoints": {
                    "baseline": str(settings.baseline_checkpoint) if run_base else None,
                    "full_multitask": str(settings.full_checkpoint) if run_full else None,
                },
                "configurations": {
                    "baseline": str(settings.baseline_config) if run_base else None,
                    "full_multitask": str(settings.full_config) if run_full else None,
                },
                "pantograph_body_suppressed": settings.suppress_pantograph_body,
                "frames_processed": len(frame_rows),
                "processing_errors": 0,
                "diagnostic_counts": diagnostic_counts,
                "detection_health": {
                    "frames_processed": len(frame_rows),
                    "diagnostic_counts": diagnostic_counts,
                    "unavailable_frames": sum(
                        1 for r in frame_rows
                        if r.get("full_multitask_measurement_status") == "UNAVAILABLE"
                        or (mode == "baseline" and r.get("baseline_measurement_status") == "UNAVAILABLE")
                    ),
                },
                "avg_inference_time_ms": round(float(np.mean(inf_times)), 2) if inf_times else 0.0,
                "processing_fps": actual_fps,
                "total_processing_time_s": total_time_s,
                "memory_stats_mb": {
                    "startup_rss_mb": model_registry.startup_rss.get("rss_mb"),
                    "model_loaded_rss_mb": model_registry.model_loaded_rss.get("rss_mb"),
                    "peak_inference_rss_mb": max(peak_inf_rss_mb, mem_end.get("peak_rss_mb", 0.0)),
                    "current_rss_mb": mem_end.get("rss_mb"),
                },
            }

            rep_artifacts = generate_job_reports(out_dir, vmeta, proc_meta, frame_rows, mode)
            job["artifacts"] = {
                "video": str(out_video_path),
                "csv": rep_artifacts["csv"],
                "metadata": rep_artifacts["video_metadata"],
                "summary_json": rep_artifacts["summary_json"],
                "report": rep_artifacts["report"],
                "all": rep_artifacts["zip"],
            }
            job["results"] = {
                "job_id": job_id,
                "status": "COMPLETED",
                "model_mode": mode,
                "runtime": selected_runtime,
                "model_variant": selected_variant,
                "resolution": resolution,
                "video_metadata": vmeta,
                "processing_metadata": proc_meta,
                "detection_summary": rep_artifacts["detection_summary"],
                "tracking_summary": rep_artifacts["tracking_summary"],
                "available_downloads": list(job["artifacts"].keys()),
                "frame_preview_rows": frame_rows[:500],
            }
            job["status"] = "COMPLETED"
            job["stage"] = "Completed"
            job["progress_pct"] = 100.0
            job["processed_frames"] = len(frame_rows)
            job["eta_seconds"] = 0.0
            job["completed_at"] = proc_meta["processing_completion_time"]
            self._save_job(job)
        except Exception as exc:
            if writer is not None:
                writer.release()
            logger.exception("Video job %s failed at stage '%s'", job_id, job.get("stage"))
            job["status"] = "FAILED"
            job["stage"] = "Failed"
            job["error"] = f"{type(exc).__name__}: {exc}"
            job["completed_at"] = datetime.now(timezone.utc).isoformat()
            self._save_job(job)


job_manager = VideoJobManager()
