"""
components/downloads.py
=========================
Downloads section. Displays the requested analysis deliverables:
  1. output video.mp4 (Processed & Annotated Video)
  2. measurements.csv (Frame-Level Measurements CSV)
Primary source of truth is result["outputs"] with directory recovery fallback.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import streamlit as st

import config
from utils.file_handler import human_size

_DELIVERABLES = {
    "processed_video": {
        "title": "Processed Video",
        "description": "Annotated OHE video with contact wire, carbon strip, and safety zones",
        "mime": "video/mp4",
        "download_name": "output video.mp4",
        "icon": "🎞️",
        "fallback_names": ["output video.mp4", "1_web.mp4", "1.mp4", "processed_video.mp4", "annotated.mp4"],
    },
    "csv": {
        "title": "Measurements CSV",
        "description": "Frame-by-frame stagger (mm), safety state, and wire measurements",
        "mime": "text/csv",
        "download_name": "measurements.csv",
        "icon": "📊",
        "fallback_names": ["measurements.csv"],
    },
    "summary": {
        "title": "Summary of Processed Video",
        "description": "Comprehensive run statistics, detection coverage, and stagger distributions",
        "mime": "text/plain",
        "download_name": "summary of the processed video.txt",
        "icon": "📝",
        "fallback_names": [
            "summary of the processed video.txt",
            "summary_of_processed_video.txt",
            "analysis_summary.txt",
            "summary_report.txt",
            "summary.txt",
        ],
    },
    "pdf": {
        "title": "Summary Report (PDF)",
        "description": "Executive PDF inspection report with metrics, alerts, and safety zones",
        "mime": "application/pdf",
        "download_name": "summary_report.pdf",
        "icon": "📄",
        "fallback_names": ["analysis_report.pdf", "summary_report.pdf"],
    },
    "metadata": {
        "title": "Video Metadata (JSON)",
        "description": "Original video container, codec, resolution, FPS, and upload metadata",
        "mime": "application/json",
        "download_name": "video_metadata.json",
        "icon": "🧾",
        "fallback_names": ["video_metadata.json"],
    },
    "summary_json": {
        "title": "Processing Summary (JSON)",
        "description": "Detection and contact-point tracking summary statistics",
        "mime": "application/json",
        "download_name": "processing_summary.json",
        "icon": "📋",
        "fallback_names": ["processing_summary.json"],
    },
    "zip": {
        "title": "All Artifacts Bundle (ZIP)",
        "description": "ZIP archive containing annotated video, CSV, JSON, and summary report",
        "mime": "application/zip",
        "download_name": "artifacts.zip",
        "icon": "🗜️",
        "fallback_names": ["artifacts.zip"],
    },
}

_ORDER = ["processed_video", "csv", "summary", "metadata", "summary_json", "zip", "pdf"]


def _find_output_dir(outputs: Dict[str, str], result: Dict) -> Optional[str]:
    """Identify the session output directory safely across runtime and legacy structures."""
    for path in outputs.values():
        if path and isinstance(path, str):
            d = os.path.dirname(os.path.abspath(path))
            if os.path.exists(d):
                return d

    session_id = result.get("session_id")
    if session_id:
        cands = [
            os.path.join("runtime", "sessions", session_id, "outputs"),
            os.path.join(getattr(config, "SESSIONS_DIR", "runtime/sessions"), session_id, "outputs"),
            os.path.join("outputs", f"session-{session_id}"),
            os.path.join("outputs", session_id),
        ]
        for c in cands:
            if os.path.isdir(c):
                return c

    return "outputs" if os.path.isdir("outputs") else None


def _generate_fallback_summary(result: Dict, path: str) -> None:
    """Generate a clean text summary of the processed video if missing on disk."""
    try:
        vi = result.get("video_info", {}) or {}
        met = result.get("metrics", {}) or {}
        summ = result.get("alert_summary", {}) or {}
        lines = [
            "=" * 74,
            "PANTOGRAPH / OHE STAGGER MEASUREMENT - SUMMARY REPORT",
            "=" * 74,
            f"Source video        : {result.get('video_name', 'N/A')}",
            f"Frames processed    : {result.get('total_frames', 0):,}",
            f"Processing time     : {result.get('processing_duration_s', 0):.1f} s",
            f"Video Resolution    : {vi.get('width', '--')}x{vi.get('height', '--')}",
            f"FPS                 : {vi.get('fps', '--')}",
            "",
            "-" * 74,
            "DETECTION COVERAGE",
            "-" * 74,
            f"Contact wire detections   : {result.get('contact_wire_detections', 0):,}",
            f"Contact point detections  : {result.get('contact_point_detections', 0):,}",
            f"Mast detections           : {result.get('mast_detections', 0):,}",
            "",
            "-" * 74,
            "KEY MEASUREMENTS",
            "-" * 74,
            f"Average Wire Height       : {met.get('avg_height_mm', 'N/A')} mm",
            f"Maximum |Stagger|         : {met.get('max_abs_stagger_mm', 'N/A')} mm",
            f"Average Stagger           : {met.get('avg_stagger_mm', 'N/A')} mm",
            f"Average Detection Conf.   : {met.get('avg_confidence', 'N/A')}",
            "",
            "-" * 74,
            "ALERTS & SAFETY SUMMARY",
            "-" * 74,
            f"Total Alerts              : {summ.get('total', 0)}",
            f"Critical Alerts           : {summ.get('critical', 0)}",
            f"Warnings                  : {summ.get('warning', 0)}",
            "=" * 74,
        ]
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
    except Exception:
        pass


def resolve_downloads(result: Dict) -> Dict[str, str]:
    """Find valid on-disk paths for the requested deliverables."""
    outputs = dict(result.get("outputs", {}) or {})
    output_dir = _find_output_dir(outputs, result)
    resolved: Dict[str, str] = {}

    for key in _ORDER:
        path = outputs.get(key)
        if not path and key == "summary":
            path = outputs.get("summary_txt") or outputs.get("summary_file")

        if path and os.path.isfile(path) and os.path.getsize(path) > 0:
            resolved[key] = path
        elif output_dir:
            spec = _DELIVERABLES.get(key, {})
            for fname in spec.get("fallback_names", []):
                cand = os.path.join(output_dir, fname)
                if os.path.isfile(cand) and os.path.getsize(cand) > 0:
                    resolved[key] = cand
                    outputs[key] = cand
                    break

    # If summary is still not resolved, write the text summary to output_dir
    if "summary" not in resolved and output_dir and os.path.isdir(output_dir):
        cand_path = os.path.join(output_dir, "summary of the processed video.txt")
        _generate_fallback_summary(result, cand_path)
        if os.path.isfile(cand_path) and os.path.getsize(cand_path) > 0:
            resolved["summary"] = cand_path
            outputs["summary"] = cand_path

    if result.get("outputs") is not None:
        result["outputs"].update(resolved)

    return resolved


def render_downloads(result: Dict) -> None:
    st.subheader("Analysis Deliverables & Downloads")
    st.caption("Download the generated processed video and frame-level measurements.")

    resolved_paths = resolve_downloads(result)

    if not resolved_paths:
        st.markdown(
            """
            <div class="empty-state">
                <div class="icon">📦</div>
                <div>No downloadable files found for this run. Please ensure analysis completed successfully.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    session_id = result.get("session_id", "session")

    for key in _ORDER:
        if key not in resolved_paths:
            continue
        path = resolved_paths[key]
        spec = _DELIVERABLES[key]
        title = spec["title"]
        desc = spec["description"]
        mime = spec["mime"]
        dl_name = spec["download_name"]
        icon = spec.get("icon", "📄")
        file_size = human_size(os.path.getsize(path))
        ext = os.path.splitext(path)[1].lstrip(".").upper()

        with st.container(border=True):
            col_info, col_ext, col_size, col_btn = st.columns([3.2, 0.8, 0.9, 1.5])
            with col_info:
                st.markdown(f"**{icon} {title}** (`{dl_name}`)")
                if desc:
                    st.caption(desc)
            with col_ext:
                st.markdown(f"`{ext}`")
            with col_size:
                st.caption(file_size)
            with col_btn:
                try:
                    with open(path, "rb") as fh:
                        st.download_button(
                            label=f"⬇ Download {dl_name}",
                            data=fh.read(),
                            file_name=dl_name,
                            mime=mime,
                            key=f"dl_tab_{key}_{session_id}",
                            type="primary" if key == "processed_video" else "secondary",
                            use_container_width=True,
                        )
                except Exception as exc:
                    st.caption(f"Unavailable ({exc})")
