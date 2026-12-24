"""
components/results.py
=======================
Tabs 1 (Overview), 2 (Processed Video) and 3 (Detection Results).
Tabs 4 (Alerts) and 5 (Downloads) live in their own modules (alerts.py,
downloads.py). Direct download buttons for 'output video.mp4' and 'measurements.csv'
are provided across tabs for maximum convenience.
"""

from __future__ import annotations

import os
from typing import Dict

import pandas as pd
import streamlit as st


# --------------------------------------------------------------------------
def render_overview(result: Dict) -> None:
    st.subheader("Analysis Summary")

    status = result.get("status", "unknown")
    mode = result.get("mode", "REAL")
    if status == "completed":
        st.success(f"**Analysis Status:** Completed"
                   + ("  ·  Demo / Mock data" if mode == "MOCK" else ""))
    else:
        st.error("**Analysis Status:** Failed")
        if result.get("error"):
            st.caption(result["error"])
        return

    summ = result.get("alert_summary", {}) or {}
    total_alerts = summ.get("total", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Frames Processed", f"{result.get('total_frames', 0):,}")
    c2.metric("Processing Duration",
             f"{result.get('processing_duration_s', 0):.1f}s")
    c3.metric("Total Alerts", total_alerts)
    c4.metric("Critical Alerts", summ.get("critical", 0))

    if total_alerts == 0:
        st.info("✅ No abnormal events detected during this analysis.")

    st.markdown("#### Detection Coverage")
    c1, c2, c3 = st.columns(3)
    c1.metric("Contact Wire Detections", f"{result.get('contact_wire_detections', 0):,}")
    c2.metric("Contact Point Detections", f"{result.get('contact_point_detections', 0):,}")
    c3.metric("Mast Detections", f"{result.get('mast_detections', 0):,}")

    metrics = result.get("metrics", {}) or {}
    st.markdown("#### Key Measurements")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Avg. Relative Height",
             _fmt_mm(metrics.get("avg_height_mm")))
    c2.metric("Max |Stagger|",
             _fmt_mm(metrics.get("max_abs_stagger_mm")))
    c3.metric("Avg. Stagger",
             _fmt_mm(metrics.get("avg_stagger_mm"), signed=True))
    c4.metric("Avg. Confidence",
             f"{metrics.get('avg_confidence', 0):.2f}"
             if metrics.get("avg_confidence") is not None else "--")

    # Measurement Validation summary
    rows = result.get("frame_rows", [])
    if rows:
        n_valid = sum(1 for r in rows if r.get("validation_status") == "VALID")
        n_uncertain = sum(1 for r in rows if r.get("validation_status") == "UNCERTAIN")
        n_invalid = sum(1 for r in rows if r.get("validation_status") == "INVALID")
        st.markdown("#### Measurement Integrity & Validation")
        vc1, vc2, vc3 = st.columns(3)
        vc1.metric("Validated (VALID)", f"{n_valid:,}", f"{n_valid/max(1, len(rows))*100:.1f}%")
        vc2.metric("Uncertain / Overlap (UNCERTAIN)", f"{n_uncertain:,}", f"{n_uncertain/max(1, len(rows))*100:.1f}%")
        vc3.metric("Invalid / Blocked (INVALID)", f"{n_invalid:,}", f"{n_invalid/max(1, len(rows))*100:.1f}%")

    vi = result.get("video_info", {}) or {}
    if vi:
        st.markdown("#### Source Video")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Resolution", f"{vi.get('width', '--')}x{vi.get('height', '--')}")
        c2.metric("FPS", f"{vi.get('fps', 0):.1f}" if vi.get("fps") else "--")
        c3.metric("Duration", vi.get("duration", "--"))
        c4.metric("Frame Count", f"{vi.get('frame_count', 0):,}")

    # Direct Downloads section
    from components.downloads import resolve_downloads
    resolved = resolve_downloads(result)
    if resolved:
        st.markdown("---")
        st.markdown("#### ⬇️ Download Outputs")
        sess_id = result.get("session_id", "live")
        keys_to_show = [k for k in ["processed_video", "csv", "summary", "pdf"] if k in resolved]
        if keys_to_show:
            dl_cols = st.columns(len(keys_to_show))
            for col_idx, key in enumerate(keys_to_show):
                with dl_cols[col_idx]:
                    path = resolved[key]
                    try:
                        with open(path, "rb") as fh:
                            data = fh.read()
                        if key == "processed_video":
                            st.download_button(
                                label="⬇ Download output video.mp4",
                                data=data,
                                file_name="output video.mp4",
                                mime="video/mp4",
                                key=f"dl_ov_video_{sess_id}",
                                type="primary",
                                use_container_width=True,
                            )
                        elif key == "csv":
                            st.download_button(
                                label="⬇ Download measurements.csv",
                                data=data,
                                file_name="measurements.csv",
                                mime="text/csv",
                                key=f"dl_ov_csv_{sess_id}",
                                type="secondary",
                                use_container_width=True,
                            )
                        elif key == "summary":
                            st.download_button(
                                label="⬇ Download Summary of Processed Video",
                                data=data,
                                file_name="summary of the processed video.txt",
                                mime="text/plain",
                                key=f"dl_ov_summary_{sess_id}",
                                type="secondary",
                                use_container_width=True,
                            )
                        elif key == "pdf":
                            st.download_button(
                                label="⬇ Download Summary Report (PDF)",
                                data=data,
                                file_name="summary_report.pdf",
                                mime="application/pdf",
                                key=f"dl_ov_pdf_{sess_id}",
                                type="secondary",
                                use_container_width=True,
                            )
                    except Exception:
                        pass


def _fmt_mm(v, signed: bool = False) -> str:
    if v is None:
        return "--"
    return f"{v:+.0f} mm" if signed else f"{v:.0f} mm"


# --------------------------------------------------------------------------
def render_processed_video(result: Dict) -> None:
    st.subheader("Processed / Annotated Video")
    metrics = result.get("metrics", {}) or {}
    stag_val = metrics.get("latest_stagger_mm") if metrics.get("latest_stagger_mm") is not None else metrics.get("avg_stagger_mm")
    height_val = metrics.get("latest_height_mm") if metrics.get("latest_height_mm") is not None else metrics.get("avg_height_mm")
    mc1, mc2 = st.columns(2)
    mc1.metric("STAGGER", _fmt_mm(stag_val, signed=True))
    mc2.metric("HEIGHT (REL)", _fmt_mm(height_val))

    path = (result.get("outputs", {}) or {}).get("processed_video")
    if path and os.path.isfile(path):
        st.video(path, format="video/mp4")
        st.caption(
            "Production video overlay displays ONLY the stabilized carbon-strip -500 mm to +500 mm ruler, "
            "one region-colored contact-point circle, and the compact STAGGER / HEIGHT (REL) panel. "
            "Height values use the established relative-height convention (calibrated pixels scaled around 5500 mm reference)."
        )
        sess_id = result.get("session_id", "live")
        try:
            with open(path, "rb") as fh:
                st.download_button(
                    label="⬇ Download output video.mp4",
                    data=fh.read(),
                    file_name="output video.mp4",
                    mime="video/mp4",
                    key=f"dl_pv_video_{sess_id}",
                    type="primary",
                )
        except Exception:
            pass
    else:
        st.markdown(
            """
            <div class="empty-state">
                <div class="icon">🎞️</div>
                <div>No annotated video is available for this analysis
                (demo mode does not render video, or video output was
                disabled for this run).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------
def render_detection_results(result: Dict) -> None:
    st.subheader("Frame-Level Detection Results")

    rows = result.get("frame_rows") or _load_csv_rows(result)
    if not rows:
        st.info("No frame-level data is available for this analysis.")
        return

    df = pd.DataFrame(rows)
    st.caption(f"{len(df):,} frames  ·  showing the first 500 rows")

    preferred_cols = [
        "frame_number", "timestamp", "validation_status", "validation_reason",
        "wire_track_id", "wire_track_state", "wire_source",
        "contact_x", "contact_y", "mast_side", "mast_detected_current_frame",
        "stagger_mm", "zone_pct", "safety_state", "height_mm",
        "detection_confidence", "alert_level",
    ]
    cols = [c for c in preferred_cols if c in df.columns]

    csv_path = (result.get("outputs", {}) or {}).get("csv")
    if csv_path and os.path.isfile(csv_path):
        sess_id = result.get("session_id", "live")
        try:
            with open(csv_path, "rb") as fh:
                st.download_button(
                    label="⬇ Download measurements.csv",
                    data=fh.read(),
                    file_name="measurements.csv",
                    mime="text/csv",
                    key=f"dl_dr_csv_{sess_id}",
                    type="primary",
                )
        except Exception:
            pass

    st.dataframe(df[cols].head(500) if cols else df.head(500),
                use_container_width=True, height=420)


def _load_csv_rows(result: Dict):
    path = (result.get("outputs", {}) or {}).get("csv")
    if not path or not os.path.isfile(path):
        return []
    try:
        return pd.read_csv(path).to_dict(orient="records")
    except Exception:
        return []
