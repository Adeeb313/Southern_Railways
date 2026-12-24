"""
components/dashboard.py
=======================
Streamlit processing view.

Only the overall frame-processing progress is displayed.
The individual pipeline stages continue to run internally.
"""

from __future__ import annotations

import inspect
import os
import time
from typing import Dict, Optional

import streamlit as st

import config
from pipeline.run_analysis import run_analysis
from utils import api_client
from utils.video_utils import ensure_browser_compatible_video


def _run_via_fastapi(
    video_path: str,
    video_name: str,
    output_dir: str,
    start_frame: int,
    end_frame: Optional[int],
    model_mode: str,
    stride: int,
    progress_bar,
    percent_ph,
    runtime: Optional[str] = None,
    model_variant: Optional[str] = None,
    resolution: str = "480x640",
) -> Dict:
    """Uploads video in chunks to FastAPI, polls job progress, and retrieves outputs."""
    progress_bar.progress(2, text="Uploading video to FastAPI backend...")
    percent_ph.caption("2% complete — Initializing chunked upload...")

    def _upload_cb(pct: int, msg: str) -> None:
        scaled = 2 + int(pct * 0.18)  # 2% -> 20%
        progress_bar.progress(scaled, text=msg)
        percent_ph.caption(f"{scaled}% complete — {msg}")

    up_res = api_client.upload_video_chunked(video_path, video_name, progress_cb=_upload_cb)
    upload_id = up_res["upload_id"]

    job_res = api_client.create_job(
        upload_id=upload_id,
        model_mode=model_mode,
        start_frame=start_frame,
        end_frame=end_frame,
        stride=stride,
        runtime=runtime,
        model_variant=model_variant,
        resolution=resolution,
    )
    job_id = job_res["job_id"]
    eff_runtime = job_res.get("runtime") or runtime or "openvino"
    eff_variant = job_res.get("model_variant") or model_variant or model_mode
    eff_res = job_res.get("resolution") or resolution
    st.caption(
        f"Backend Job ID: `{job_id}` · Runtime: `{eff_runtime}` · "
        f"Variant: `{eff_variant}` · Resolution: `{eff_res}`"
    )
    metrics_ph = st.empty()

    consecutive_errors = 0
    while True:
        try:
            prog = api_client.get_job_progress(job_id)
            consecutive_errors = 0
        except Exception as poll_exc:
            consecutive_errors += 1
            if consecutive_errors >= 5:
                raise RuntimeError(f"Lost connection polling job {job_id}: {poll_exc}") from poll_exc
            time.sleep(1.0)
            continue

        status = prog["status"]
        stage = prog.get("stage", "Processing")
        pct_val = 20 + int(float(prog.get("progress_pct", 0.0)) * 0.72)  # 20% -> 92%
        pct_val = max(20, min(92, pct_val))
        eta_s = prog.get("eta_seconds")
        elapsed_s = prog.get("elapsed_seconds")
        fps_val = prog.get("processing_fps")
        proc_f = prog.get("processed_frames", 0)
        tot_f = prog.get("total_frames") or "?"

        eta_txt = f"{eta_s:.1f}s" if eta_s is not None else "—"
        elapsed_txt = f"{elapsed_s:.1f}s" if elapsed_s is not None else "0.0s"
        fps_txt = f"{fps_val:.2f} FPS" if fps_val is not None else "—"
        frm_txt = f" ({proc_f}/{tot_f} frames)"

        progress_bar.progress(pct_val, text=f"{stage}{frm_txt}")
        percent_ph.caption(
            f"{pct_val}% complete — Status: **{status}** · {stage}{frm_txt} · "
            f"FPS: **{fps_txt}** · Elapsed: **{elapsed_txt}** · ETA: **{eta_txt}**"
        )
        metrics_ph.info(
            f"Runtime: **{prog.get('runtime') or eff_runtime}** · "
            f"Model Variant: **{prog.get('model_variant') or eff_variant}** · "
            f"Resolution: **{prog.get('resolution') or eff_res}** · "
            f"Frames: **{proc_f}/{tot_f}** · FPS: **{fps_txt}** · "
            f"Elapsed: **{elapsed_txt}** · Remaining: **{eta_txt}** · Status: **{status}**"
        )

        if status == "COMPLETED":
            break
        if status in ("FAILED", "CANCELLED"):
            raise RuntimeError(prog.get("error") or f"Backend job {status}")
        time.sleep(0.8)

    res_payload = api_client.get_job_results(job_id)
    os.makedirs(output_dir, exist_ok=True)
    local_outputs: Dict[str, str] = {}
    dl_map = {
        "processed_video": ("video", "annotated.mp4"),
        "csv": ("csv", "measurements.csv"),
        "summary": ("report", "summary_report.txt"),
        "metadata": ("metadata", "video_metadata.json"),
        "summary_json": ("summary_json", "processing_summary.json"),
        "zip": ("all", "artifacts.zip"),
    }
    for out_key, (api_key, fname) in dl_map.items():
        if api_key in res_payload.get("available_downloads", []):
            local_outputs[out_key] = api_client.download_artifact_to_dir(
                job_id, api_key, os.path.join(output_dir, fname)
            )

    vmeta = res_payload.get("video_metadata", {}) or {}
    pmeta = res_payload.get("processing_metadata", {}) or {}
    dsumm = res_payload.get("detection_summary", {}) or {}
    primary_key = "full_multitask" if "full_multitask" in dsumm else next(iter(dsumm.keys()), None)
    p_det = dsumm.get(primary_key, {}) if primary_key else {}

    preview_rows = res_payload.get("frame_preview_rows", []) or []
    metric_rows = preview_rows
    csv_local = local_outputs.get("csv")
    if csv_local and os.path.isfile(csv_local):
        try:
            import pandas as _pd
            metric_rows = _pd.read_csv(csv_local).to_dict(orient="records")
        except Exception:
            metric_rows = preview_rows

    def _valid_floats(col_prefix: str, field: str):
        key = f"{col_prefix}_{field}" if col_prefix else field
        vals = []
        for r in metric_rows:
            v = r.get(key)
            if v is not None and v == v:
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
        return vals

    stag_vals = _valid_floats(primary_key or "full_multitask", "stagger_mm") or _valid_floats("", "stagger_mm")
    height_vals = _valid_floats(primary_key or "full_multitask", "height_mm") or _valid_floats("", "height_mm")

    return {
        "status": "completed",
        "mode": f"FASTAPI ({model_mode})",
        "api_job_id": job_id,
        "video_name": video_name,
        "video_info": {
            "width": vmeta.get("width"),
            "height": vmeta.get("height"),
            "fps": vmeta.get("fps"),
            "frame_count": vmeta.get("total_frames"),
            "duration": f"{vmeta.get('duration_s', 0):.1f}s",
        },
        "processing_duration_s": pmeta.get("total_processing_time_s", 0.0),
        "total_frames": pmeta.get("frames_processed", 0),
        "contact_wire_detections": p_det.get("frames_with_carbon_strip", 0),
        "contact_point_detections": p_det.get("total_valid_detections", 0),
        "mast_detections": 0,
        "metrics": {
            "avg_confidence": p_det.get("mean_confidence"),
            "avg_stagger_mm": (sum(stag_vals) / len(stag_vals)) if stag_vals else None,
            "max_abs_stagger_mm": max(abs(v) for v in stag_vals) if stag_vals else None,
            "latest_stagger_mm": stag_vals[-1] if stag_vals else None,
            "avg_height_mm": (sum(height_vals) / len(height_vals)) if height_vals else None,
            "latest_height_mm": height_vals[-1] if height_vals else None,
        },
        "alerts": [],
        "alert_summary": {"total": 0, "critical": 0, "warning": 0},
        "detection_summary": dsumm,
        "tracking_summary": res_payload.get("tracking_summary", {}),
        "outputs": local_outputs,
        "frame_rows": preview_rows,
    }


def render_processing(
    video_path: str,
    video_name: str,
    output_dir: str,
    frame_limit: Optional[int] = None,
    start_frame: int = 0,
    end_frame: Optional[int] = None,
    model_mode: str = "full_multitask",
    stride: int = 1,
    runtime: Optional[str] = None,
    model_variant: Optional[str] = None,
    resolution: str = "480x640",
) -> Dict:
    """Run analysis via FastAPI backend (with local fallback if backend is offline)."""

    st.subheader("Analysis in Progress")

    progress_bar = st.progress(0, text="Processing frames")
    percent_ph = st.empty()

    def progress_callback(pct: int, stage: str = "Processing frames") -> None:
        pct = max(0, min(100, pct))
        msg = stage or "Processing frames"
        progress_bar.progress(pct, text=msg)
        percent_ph.caption(f"{pct}% complete — {msg}")

    health = api_client.is_backend_healthy()
    try:
        if health is not None:
            result = _run_via_fastapi(
                video_path=video_path,
                video_name=video_name,
                output_dir=output_dir,
                start_frame=start_frame,
                end_frame=end_frame,
                model_mode=model_mode,
                stride=stride,
                progress_bar=progress_bar,
                percent_ph=percent_ph,
                runtime=runtime,
                model_variant=model_variant,
                resolution=resolution,
            )
        else:
            st.warning(
                f"FastAPI backend is not reachable at `{config.API_BASE_URL}`; "
                "falling back to local pipeline."
            )
            sig = inspect.signature(run_analysis)
            kwargs = {}
            if "frame_limit" in sig.parameters:
                kwargs["frame_limit"] = frame_limit
            if "start_frame" in sig.parameters:
                kwargs["start_frame"] = start_frame
            if "end_frame" in sig.parameters:
                kwargs["end_frame"] = end_frame

            result = run_analysis(
                video_path=video_path,
                video_name=video_name,
                output_dir=output_dir,
                progress_callback=progress_callback,
                **kwargs,
            )
    except Exception as exc:
        result = {
            "status": "failed",
            "error": str(exc),
            "mode": "REAL",
            "video_name": video_name,
            "video_info": {},
            "processing_duration_s": 0.0,
            "total_frames": 0,
            "contact_wire_detections": 0,
            "contact_point_detections": 0,
            "mast_detections": 0,
            "metrics": {},
            "alerts": [],
            "alert_summary": {"total": 0, "critical": 0, "warning": 0},
            "outputs": {},
            "frame_rows": [],
        }

    if result.get("status") == "completed":
        # OpenCV output may use mp4v, which browsers may not decode.
        # Convert to H.264/yuv420p for reliable Streamlit playback.
        outputs = result.setdefault("outputs", {})
        processed_path = outputs.get("processed_video")

        if processed_path:
            progress_bar.progress(96, text="Optimizing video for browser playback...")
            percent_ph.caption("96% complete — Encoding video for web streaming...")
            web_path = ensure_browser_compatible_video(processed_path)
            if web_path:
                outputs["processed_video"] = web_path

        progress_bar.progress(100, text="Completed")
        percent_ph.caption("100% complete — Analysis completed")
        st.success("✅ Analysis completed.")
    else:
        st.error("❌ Analysis failed.")
        if result.get("error"):
            with st.expander("Technical details"):
                st.code(result["error"])

    return result
